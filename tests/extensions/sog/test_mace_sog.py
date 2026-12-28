"""End-to-end training & Mode B deployment validation of SOG 2.0 on real MACE.

Exercises real ``ScaleShiftMACE`` with ``e3nn`` equivariant message passing
coupled to SOG 2.0 (``MACESOG`` + ``MACESOGDeployable``) across:

1. Training-side gradient flow (MACE backbone, latent-charge readouts, SOG kernel).
2. Central finite-difference verification of forces and affine virials
   (non-periodic, orthorhombic periodic, triclinic periodic; training & 1F+1B deploy).
3. Non-periodic real-space vs large-box periodic limit & closed-form self-energy.
4. Training eager ``MACESOG`` vs deployed 1F+1B CUDA op ``MACESOGDeployable``
   parity across backends (``midtown``, ``quads``, ``bspline``, ``direct_sum``),
   force modes (``ad``, ``ik``), triclinic cells, and multi-channel charged systems.
5. Variable-cell NPT CUDA Graph capture & replay on full real ``MACESOGDeployable``.
6. ``make_fx`` -> ``torch.export`` -> AOTInductor ``.pt2`` export & reload on real
   ``MACESOGDeployable`` (CPU reference + dynamic-shape CUDA custom op).
"""

from __future__ import annotations

import pathlib
from typing import Dict, Optional, Tuple

import numpy as np
import pytest
import torch
from ase import Atoms, build
from e3nn import o3
from sog import lr_energy
from sog.v2 import (
    COULOMB_CONSTANT,
    RCUT_TO_SIGMA,
    SolverSettings,
    kspace_op,
    vir9_to_3x3,
)
from sog.v2.export import (
    FULL_LR_OUTPUT_KEYS,
    build_metadata,
    check_toolchain,
    compile_artifact,
    export_program,
    install_artifacts,
    load_package,
    output_keys_of,
    read_metadata,
    validate_output_keys,
)

from mace import data, modules, tools
from mace.tools import torch_geometric

CUDA_OP_READY = torch.cuda.is_available() and kspace_op.load_op_library()

Z_TABLE = tools.AtomicNumberTable([11, 17])  # Na, Cl
ATOMIC_ENERGIES = np.array([-1.25, -2.50], dtype=np.float64)
R_MAX = 5.0


def _make_model(
    *,
    seed: int = 123,
    n_channels: int = 1,
    n_gaussian: int = 5,
    mode: str = "direct",
    charge_neutral: bool = True,
    trainable_kernel: bool = True,
    output_scale: float = 1.0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> modules.MACESOG:
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        torch.manual_seed(seed)
        model = modules.MACESOG(
            sog_arguments=dict(
                n_channels=n_channels,
                n_gaussian=n_gaussian,
                mode=mode,
                charge_neutral=charge_neutral,
                constrained_channel=0,
                trainable_kernel=trainable_kernel,
                output_scale=output_scale,
                kspace_tolerance=1e-8,
            ),
            r_max=R_MAX,
            num_bessel=6,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            interaction_cls_first=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            num_interactions=2,
            num_elements=len(Z_TABLE.zs),
            hidden_irreps=o3.Irreps("16x0e + 16x1o"),
            MLP_irreps=o3.Irreps("16x0e"),
            gate=torch.nn.functional.silu,
            atomic_energies=ATOMIC_ENERGIES,
            avg_num_neighbors=18.0,
            atomic_numbers=Z_TABLE.zs,
            correlation=2,
            radial_type="bessel",
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
        )
    finally:
        torch.set_default_dtype(prev)
    return model.to(device=device, dtype=dtype)


def _atoms_to_batch(
    atoms_list: list[Atoms],
    *,
    cutoff: float = R_MAX,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Dict[str, torch.Tensor]:
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        ads = [
            data.AtomicData.from_config(
                data.config_from_atoms(a), z_table=Z_TABLE, cutoff=cutoff
            )
            for a in atoms_list
        ]
        batch = next(
            iter(
                torch_geometric.dataloader.DataLoader(
                    dataset=ads, batch_size=len(ads), shuffle=False
                )
            )
        )
        out = batch.to_dict()
    finally:
        torch.set_default_dtype(prev)
    return {
        k: (
            v.to(device=device, dtype=dtype)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else (v.to(device=device) if isinstance(v, torch.Tensor) else v)
        )
        for k, v in out.items()
    }


def _clone_batch(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: (v.clone() if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def _make_nacl_periodic(
    rep: Tuple[int, int, int] = (2, 1, 1),
    *,
    a: float = 5.64,
    rattle: float = 0.15,
    seed: int = 7,
    triclinic: bool = False,
) -> Atoms:
    atoms = build.bulk("NaCl", "rocksalt", a=a, cubic=True).repeat(rep)
    if triclinic:
        shear = np.array(
            [[1.0, 0.12, 0.05], [0.06, 1.0, -0.09], [0.03, 0.07, 1.0]],
            dtype=np.float64,
        )
        cell_new = atoms.get_cell().array @ shear
        atoms.set_cell(cell_new, scale_atoms=True)
    if rattle > 0.0:
        atoms.rattle(rattle, seed=seed)
    atoms.set_pbc([True, True, True])
    return atoms


def _make_nacl_cluster(*, seed: int = 11) -> Atoms:
    """8-atom non-periodic Na4Cl4 nanocube."""
    rng = np.random.default_rng(seed)
    d = 2.75
    coords = []
    nums = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                z = 11 if (ix + iy + iz) % 2 == 0 else 17
                coords.append([ix * d, iy * d, iz * d])
                nums.append(z)
    coords_arr = np.asarray(coords, dtype=np.float64) + rng.normal(0.0, 0.12, (8, 3))
    return Atoms(numbers=nums, positions=coords_arr, pbc=[False, False, False])


def _central_fd_force_and_virial(
    model: modules.MACESOG,
    batch_base: Dict[str, torch.Tensor],
    *,
    eps_r: float = 1e-5,
    eps_s: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Central finite-difference forces and affine strain virial at fixed graph topology."""
    pos0 = batch_base["positions"].detach().clone()
    cell0 = batch_base["cell"].detach().clone().reshape(3, 3)
    unit_shifts = batch_base["unit_shifts"].detach().clone()
    n_atoms = pos0.shape[0]
    device = pos0.device
    dtype = pos0.dtype

    def eval_energy(pos: torch.Tensor, cell_3x3: torch.Tensor) -> float:
        b = _clone_batch(batch_base)
        b["positions"] = pos.detach().clone()
        b["cell"] = cell_3x3.detach().clone()
        b["shifts"] = unit_shifts @ cell_3x3.detach().clone()
        with torch.no_grad():
            out = model(
                b,
                training=False,
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
            )
        return float(out["energy"].sum().item())

    fd_forces = torch.zeros((n_atoms, 3), dtype=dtype, device=device)
    for i in range(n_atoms):
        for c in range(3):
            dp = torch.zeros_like(pos0)
            dp[i, c] = eps_r
            ep = eval_energy(pos0 + dp, cell0)
            em = eval_energy(pos0 - dp, cell0)
            fd_forces[i, c] = -(ep - em) / (2.0 * eps_r)

    fd_virial = torch.zeros((3, 3), dtype=dtype, device=device)
    for a in range(3):
        for b_idx in range(a, 3):
            strain = torch.zeros((3, 3), dtype=dtype, device=device)
            if a == b_idx:
                strain[a, a] = eps_s
            else:
                strain[a, b_idx] = 0.5 * eps_s
                strain[b_idx, a] = 0.5 * eps_s
            ep = eval_energy(pos0 + pos0 @ strain, cell0 + cell0 @ strain)
            em = eval_energy(pos0 - pos0 @ strain, cell0 - cell0 @ strain)
            val = -(ep - em) / (2.0 * eps_s)
            fd_virial[a, b_idx] = val
            fd_virial[b_idx, a] = val

    return fd_forces, fd_virial


# ── 1. Training architecture, single-hop cutoff, & gradient flow ─────────


def test_single_hop_cutoff_and_lr_energy_helper():
    """Verify single-hop cutoff rule (never r_max * num_interactions) and lr_energy helper."""
    model = _make_model(seed=1, n_gaussian=7)
    expected_sigma0 = R_MAX / RCUT_TO_SIGMA
    actual_sigma0 = float(model.sog.kernel.widths()[0].item())
    assert abs(actual_sigma0 - expected_sigma0) < 1e-12

    # Direct lr_energy helper sanity check on periodic cell
    atoms = _make_nacl_periodic((2, 1, 1), seed=3)
    batch = _atoms_to_batch([atoms])
    q = torch.randn(len(atoms), 1, dtype=torch.float64, requires_grad=True)
    e = lr_energy(
        model.sog,
        positions=batch["positions"].requires_grad_(True),
        cell=batch["cell"].reshape(1, 3, 3),
        latent_charges=q,
        batch=batch["batch"],
    )
    assert e.shape == (1,) and torch.isfinite(e).all()


@pytest.mark.parametrize("kind", ["nonperiodic", "periodic_ortho", "periodic_triclinic", "mixed_batch"])
def test_training_backward_gradient_flow(kind: str):
    """Real training step: verify non-zero gradients flow to MACE backbone, sog_readouts, and SOGKernel."""
    model = _make_model(seed=5, trainable_kernel=True)
    if kind == "nonperiodic":
        atoms_list = [_make_nacl_cluster(seed=11)]
    elif kind == "periodic_ortho":
        atoms_list = [_make_nacl_periodic((2, 1, 1), seed=12)]
    elif kind == "periodic_triclinic":
        atoms_list = [_make_nacl_periodic((2, 1, 1), seed=13, triclinic=True)]
    else:
        atoms_list = [_make_nacl_periodic((2, 1, 1), seed=14), _make_nacl_cluster(seed=15)]

    batch = _atoms_to_batch(atoms_list)
    out = model(
        _clone_batch(batch),
        training=True,
        compute_force=True,
        compute_virials=True,
        compute_stress=True,
    )
    assert out["energy"] is not None and out["forces"] is not None and out["virials"] is not None
    # Verify per-frame charge neutrality
    q_constrained = out["latent_charges"]
    assert q_constrained is not None
    for f in range(len(atoms_list)):
        q_sum = q_constrained[batch["batch"] == f, 0].sum().item()
        assert abs(q_sum) < 1e-12, f"frame {f} not neutral: sum(q)={q_sum}"

    loss = (
        out["energy"].pow(2).mean()
        + out["forces"].pow(2).mean()
        + out["virials"].pow(2).mean()
    )
    loss.backward()

    # Check MACE backbone gradients
    backbone_grads = [
        p.grad.abs().max().item()
        for name, p in model.named_parameters()
        if (name.startswith("interactions.") or name.startswith("products.") or name.startswith("node_embedding."))
        and p.requires_grad
        and p.grad is not None
    ]
    assert backbone_grads and max(backbone_grads) > 0.0

    # Check latent-charge readout gradients
    sog_readout_grads = [
        p.grad.abs().max().item()
        for p in model.sog_readouts.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert sog_readout_grads and max(sog_readout_grads) > 0.0

    # Check SOGKernel parameter gradients (amplitude AND log_width)
    assert model.sog.kernel.amplitude.grad is not None
    assert model.sog.kernel.log_width.grad is not None
    assert model.sog.kernel.amplitude.grad.abs().max().item() > 0.0
    assert model.sog.kernel.log_width.grad.abs().max().item() > 0.0


# ── 2. Central Finite Differences (Energy -> Force & Virial) ─────────────


@pytest.mark.parametrize(
    "system_kind",
    ["nonperiodic", "orthorhombic", "triclinic"],
)
def test_central_finite_differences_training_eager(system_kind: str):
    """Exact conservation check: real MACESOG autograd forces & affine virial vs central FD."""
    model = _make_model(seed=21, n_gaussian=5, output_scale=1.0)
    if system_kind == "nonperiodic":
        atoms = _make_nacl_cluster(seed=21)
    elif system_kind == "orthorhombic":
        atoms = _make_nacl_periodic((2, 1, 1), seed=22, triclinic=False)
    else:
        atoms = _make_nacl_periodic((2, 1, 1), seed=23, triclinic=True)

    batch = _atoms_to_batch([atoms])
    out = model(
        _clone_batch(batch),
        training=False,
        compute_force=True,
        compute_virials=True,
    )
    fd_f, fd_w = _central_fd_force_and_virial(model, batch)

    f_err = (out["forces"] - fd_f).abs().max().item()
    w_err = (out["virials"][0] - fd_w).abs().max().item()
    print(f"\n[FD train {system_kind}] F_max_err={f_err:.3e} eV/A, W_max_err={w_err:.3e} eV")
    assert f_err < 1e-5, f"{system_kind} FD force error {f_err:.3e}"
    assert w_err < 1e-5, f"{system_kind} FD virial error {w_err:.3e}"


@pytest.mark.parametrize("system_kind", ["nonperiodic", "orthorhombic", "triclinic"])
def test_central_finite_differences_deploy_1f1b_reference(system_kind: str):
    """Verify MACESOGDeployable 1F+1B edge-vector force & virial match central FD."""
    model = _make_model(seed=25, n_gaussian=5, output_scale=1.0)
    if system_kind == "nonperiodic":
        atoms = _make_nacl_cluster(seed=25)
        periodic = False
        box_max = None
    elif system_kind == "orthorhombic":
        atoms = _make_nacl_periodic((2, 1, 1), seed=26, triclinic=False)
        periodic = True
        box_max = float(np.linalg.norm(atoms.get_cell().array, axis=-1).max()) * 1.15
    else:
        atoms = _make_nacl_periodic((2, 1, 1), seed=27, triclinic=True)
        periodic = True
        box_max = float(np.linalg.norm(atoms.get_cell().array, axis=-1).max()) * 1.15

    batch = _atoms_to_batch([atoms])
    deploy = modules.MACESOGDeployable.from_macesog(
        model,
        backend="reference",
        box_size_max=box_max,
        periodic=periodic,
        compile_friendly=True,
    )
    out = deploy.forward_atomic_data(batch)
    fd_f, fd_w = _central_fd_force_and_virial(model, batch)

    f_err = (out["force"] - fd_f).abs().max().item()
    w_err = (vir9_to_3x3(out["virial"][0]) - fd_w).abs().max().item()
    print(f"\n[FD deploy-1F1B {system_kind}] F_max_err={f_err:.3e} eV/A, W_max_err={w_err:.3e} eV")
    assert f_err < 1e-5, f"{system_kind} deploy 1F+1B FD force error {f_err:.3e}"
    assert w_err < 1e-5, f"{system_kind} deploy 1F+1B FD virial error {w_err:.3e}"


# ── 3. Non-periodic real-space vs large-box periodic limit & self-energy ─


def test_nonperiodic_realspace_vs_large_box_periodic_limit_and_self_energy():
    """Neutral cluster real-space energy/forces converge to periodic direct k-sum as L -> inf."""
    model = _make_model(seed=31, n_gaussian=7, output_scale=1.0, charge_neutral=True)
    cluster = _make_nacl_cluster(seed=31)
    # Center cluster in the positive octant so coordinates are clean in all boxes
    cluster.positions -= cluster.positions.min(axis=0)
    cluster.positions += 5.0

    batch_np = _atoms_to_batch([cluster])
    out_np = model(_clone_batch(batch_np), training=False, compute_force=True)
    e_lr_np = out_np["lr_energy"].item()
    f_np = out_np["forces"]
    q_np = out_np["latent_charges"]

    # Check closed-form self-energy shift when toggling remove_self_interaction
    model.sog.solver.remove_self_interaction = False
    out_with_self = model(_clone_batch(batch_np), training=False, compute_force=False)
    model.sog.solver.remove_self_interaction = True
    expected_self = 0.5 * COULOMB_CONSTANT * float(model.sog.kernel.contact_value(q_np).item()) * float((q_np * q_np).sum().item())
    observed_shift = out_with_self["lr_energy"].item() - e_lr_np
    self_err = abs(observed_shift - expected_self)
    print(f"\n[Self-energy toggle] shift={observed_shift:.8f}, expected={expected_self:.8f}, err={self_err:.3e}")
    assert self_err < 1e-12

    # Compare against periodic boxes of increasing size L (same SR neighbor graph)
    rel_errors = []
    for L in (25.0, 45.0, 70.0):
        c_p = cluster.copy()
        c_p.set_cell([L, L, L])
        c_p.set_pbc([True, True, True])
        batch_p = _atoms_to_batch([c_p])
        out_p = model(_clone_batch(batch_p), training=False, compute_force=True)
        e_rel = abs(out_p["lr_energy"].item() - e_lr_np) / max(abs(e_lr_np), 1e-8)
        f_rel = (out_p["forces"] - f_np).abs().max().item() / max(f_np.abs().max().item(), 1e-8)
        rel_errors.append((L, e_rel, f_rel))
        print(f"  [Large-box L={L:.0f} A] E_lr_rel={e_rel:.3e}, F_rel={f_rel:.3e}")

    # Monotonic convergence and < 1% at L = 70 A
    assert rel_errors[-1][1] < rel_errors[0][1]
    assert rel_errors[-1][1] < 1e-2
    assert rel_errors[-1][2] < 1e-2


# ── 4. Training Eager vs Deployed 1F+1B CUDA Op Parity ───────────────────


@pytest.mark.skipif(not CUDA_OP_READY, reason="CUDA or libsog_kspace_op.so unavailable")
@pytest.mark.parametrize(
    "mesh_backend,order,force_mode",
    [
        ("midtown", 4, "ad"),
        ("midtown", 6, "ad"),
        ("midtown", 6, "ik"),
        ("quads", 4, "ad"),
        ("quads", 6, "ik"),
        ("bspline", 6, "ad"),
    ],
)
def test_cuda_deploy_1f1b_periodic_orthorhombic_parity(
    mesh_backend: str, order: int, force_mode: str
):
    """Training eager MACESOG vs deployed 1F+1B CUDA op parity on periodic orthorhombic NaCl."""
    model = _make_model(seed=41, n_gaussian=5, output_scale=1.0, device="cuda")
    atoms = _make_nacl_periodic((2, 2, 1), seed=41, triclinic=False)
    batch = _atoms_to_batch([atoms], device="cuda")

    out_train = model(
        _clone_batch(batch),
        training=False,
        compute_force=True,
        compute_virials=True,
    )
    deploy = modules.MACESOGDeployable.from_macesog(
        model,
        settings=SolverSettings(
            mesh_backend=mesh_backend,
            force_mode=force_mode,
            order=order,
            accuracy=1e-4,
            accuracy_metric="force",
            channel=0,
        ),
        backend="op",
        compile_friendly=True,
        device="cuda",
        dtype=torch.float64,
    )
    out_dep = deploy.forward_atomic_data(batch)

    e_lr_scale = max(abs(out_train["lr_energy"].item()), 1e-6)
    e_diff = abs(out_dep["energy"].item() - out_train["energy"].item())
    e_rel_lr = e_diff / e_lr_scale
    f_rel = (out_dep["force"] - out_train["forces"]).abs().max().item() / max(
        out_train["forces"].abs().max().item(), 1e-6
    )
    w_rel = (
        vir9_to_3x3(out_dep["virial"][0]) - out_train["virials"][0]
    ).abs().max().item() / max(out_train["virials"][0].abs().max().item(), 1e-6)
    print(
        f"\n[CUDA ortho {mesh_backend}/p{order}/{force_mode}] "
        f"dE={e_diff:.3e} (rel_LR={e_rel_lr:.3e}), dF_rel={f_rel:.3e}, dW_rel={w_rel:.3e}"
    )
    assert e_rel_lr < 2e-3
    assert f_rel < 5e-3
    assert w_rel < 5e-3


@pytest.mark.skipif(not CUDA_OP_READY, reason="CUDA or libsog_kspace_op.so unavailable")
@pytest.mark.parametrize(
    "mesh_backend,force_mode",
    [("bspline", "ad"), ("midtown", "ad"), ("midtown", "ik")],
)
def test_cuda_deploy_1f1b_periodic_triclinic_parity(mesh_backend: str, force_mode: str):
    """Training eager MACESOG vs deployed 1F+1B CUDA op parity on triclinic NaCl."""
    model = _make_model(seed=45, n_gaussian=5, output_scale=1.0, device="cuda")
    atoms = _make_nacl_periodic((2, 2, 1), seed=45, triclinic=True)
    batch = _atoms_to_batch([atoms], device="cuda")

    out_train = model(
        _clone_batch(batch),
        training=False,
        compute_force=True,
        compute_virials=True,
    )
    deploy = modules.MACESOGDeployable.from_macesog(
        model,
        settings=SolverSettings(
            mesh_backend=mesh_backend,
            force_mode=force_mode,
            order=6,
            accuracy=1e-4,
            accuracy_metric="force",
            channel=0,
        ),
        backend="op",
        compile_friendly=True,
        device="cuda",
        dtype=torch.float64,
    )
    out_dep = deploy.forward_atomic_data(batch)

    e_lr_scale = max(abs(out_train["lr_energy"].item()), 1e-6)
    e_diff = abs(out_dep["energy"].item() - out_train["energy"].item())
    e_rel_lr = e_diff / e_lr_scale
    f_rel = (out_dep["force"] - out_train["forces"]).abs().max().item() / max(
        out_train["forces"].abs().max().item(), 1e-6
    )
    w_rel = (
        vir9_to_3x3(out_dep["virial"][0]) - out_train["virials"][0]
    ).abs().max().item() / max(out_train["virials"][0].abs().max().item(), 1e-6)
    print(
        f"\n[CUDA triclinic {mesh_backend}/{force_mode}] "
        f"dE={e_diff:.3e} (rel_LR={e_rel_lr:.3e}), dF_rel={f_rel:.3e}, dW_rel={w_rel:.3e}"
    )
    assert e_rel_lr < 5e-3
    assert f_rel < 1e-2
    assert w_rel < 1e-2


@pytest.mark.skipif(not CUDA_OP_READY, reason="CUDA or libsog_kspace_op.so unavailable")
@pytest.mark.parametrize("n_channels,qtot_val", [(1, 0.0), (2, 0.5)])
def test_cuda_deploy_1f1b_nonperiodic_direct_sum_parity(n_channels: int, qtot_val: float):
    """Non-periodic training eager MACESOG vs CUDA direct_sum 1F+1B (incl. multi-channel & charged)."""
    model = _make_model(
        seed=51,
        n_channels=n_channels,
        n_gaussian=5,
        output_scale=1.0,
        charge_neutral=True,
        device="cuda",
    )
    atoms = _make_nacl_cluster(seed=51)
    batch = _atoms_to_batch([atoms], device="cuda")
    qtot = torch.tensor([qtot_val], dtype=torch.float64, device="cuda")
    batch["total_charge"] = qtot

    out_train = model(
        _clone_batch(batch),
        training=False,
        compute_force=True,
        compute_virials=True,
    )
    deploy = modules.MACESOGDeployable.from_macesog(
        model,
        settings=SolverSettings(mesh_backend="bspline", order=6, channel=0),
        backend="op",
        periodic=False,
        compile_friendly=True,
        device="cuda",
        dtype=torch.float64,
    )
    out_dep = deploy.forward_atomic_data(batch, total_charge=qtot)

    e_lr_scale = max(abs(out_train["lr_energy"].item()), 1e-6)
    e_diff = abs(out_dep["energy"].item() - out_train["energy"].item())
    e_rel_lr = e_diff / e_lr_scale
    f_rel = (out_dep["force"] - out_train["forces"]).abs().max().item() / max(
        out_train["forces"].abs().max().item(), 1e-6
    )
    w_rel = (
        vir9_to_3x3(out_dep["virial"][0]) - out_train["virials"][0]
    ).abs().max().item() / max(out_train["virials"][0].abs().max().item(), 1e-6)
    print(
        f"\n[CUDA nonperiodic C={n_channels} Qtot={qtot_val}] "
        f"dE={e_diff:.3e} (rel_LR={e_rel_lr:.3e}), dF_rel={f_rel:.3e}, dW_rel={w_rel:.3e}"
    )
    assert e_rel_lr < 1e-4
    assert f_rel < 2e-4
    assert w_rel < 2e-4


# ── 5. Variable-Cell NPT CUDA Graph Capture & Replay ─────────────────────


@pytest.mark.skipif(not CUDA_OP_READY, reason="CUDA or libsog_kspace_op.so unavailable")
def test_cuda_npt_variable_cell_cuda_graph_replay_full_mace_sog():
    """Capture full real MACESOGDeployable (MACE + CUDA op + 1F+1B) in one CUDA graph & replay under NPT."""
    model = _make_model(seed=61, n_gaussian=5, output_scale=1.0, device="cuda")
    atoms = _make_nacl_periodic((2, 2, 2), seed=61)  # 64 atoms, L=11.28 A
    batch = _atoms_to_batch([atoms], device="cuda")

    deploy = modules.MACESOGDeployable.from_macesog(
        model,
        settings=SolverSettings(
            mesh_backend="midtown",
            force_mode="ad",
            order=6,
            accuracy=1e-4,
            channel=0,
        ),
        backend="op",
        compile_friendly=True,
        device="cuda",
        dtype=torch.float64,
    )
    inputs = deploy.full_lr_inputs_from_atomic_data(batch, pin_box=True)
    box_pinned = inputs[-1]
    base_cell = atoms.get_cell().array.copy()

    # Mandatory eager warmup before CUDA graph capture
    torch.cuda.synchronize()
    _ = deploy.full_lr(*inputs)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out_graph = deploy.full_lr(*inputs)
    stream.synchronize()

    # Mutate pinned CPU box in place: anisotropic orthorhombic fluctuations + triclinic shear
    deformations = [
        ("aniso_+0.4%", np.diag([1.004, 0.996, 1.002])),
        ("aniso_-0.3%", np.diag([0.997, 1.003, 0.998])),
        (
            "triclinic_shear",
            np.array(
                [[1.002, 0.005, -0.003], [0.002, 0.999, 0.004], [-0.001, 0.003, 1.001]],
                dtype=np.float64,
            ),
        ),
    ]
    for label, F_mat in deformations:
        new_box = torch.tensor(
            (base_cell @ F_mat).reshape(1, 9), dtype=torch.float64, device="cpu"
        )
        box_pinned.copy_(new_box)
        graph.replay()
        torch.cuda.synchronize()

        e_g = out_graph["energy"].clone()
        f_g = out_graph["force"].clone()
        w_g = out_graph["virial"].clone()

        out_eager = deploy.full_lr(*inputs[:-1], new_box.clone())
        de = (e_g - out_eager["energy"]).abs().max().item()
        df = (f_g - out_eager["force"]).abs().max().item()
        dw = (w_g - out_eager["virial"]).abs().max().item()
        print(f"\n[NPT CUDA Graph {label}] dE={de:.3e}, dF={df:.3e}, dW={dw:.3e}")
        assert de / max(abs(out_eager["energy"].item()), 1.0) < 1e-6
        assert df < 1e-5
        assert dw < 1e-5


# ── 6. make_fx -> torch.export -> AOTInductor (.pt2) Export & Reload ─────


def test_aoti_export_and_reload_cpu_reference(tmp_path: pathlib.Path):
    """Real MACESOGDeployable (CPU TraceableLongRangeSolver) -> make_fx -> torch.export -> AOTI .pt2."""
    problems = check_toolchain()
    if problems:
        pytest.skip("; ".join(problems))

    model = _make_model(seed=71, n_gaussian=5, output_scale=1.0, device="cpu")
    atoms = _make_nacl_periodic((2, 1, 1), seed=71)
    batch = _atoms_to_batch([atoms], device="cpu")
    box_max = float(np.linalg.norm(atoms.get_cell().array, axis=-1).max()) * 1.15

    deploy = modules.MACESOGDeployable.from_macesog(
        model,
        backend="reference",
        box_size_max=box_max,
        compile_friendly=True,
        device="cpu",
        dtype=torch.float64,
    )
    inputs = deploy.full_lr_inputs_from_atomic_data(batch)
    eager_out = deploy.full_lr(*inputs)

    traced = deploy.trace_full_lr(*inputs, tracing_mode="fake")
    keys = output_keys_of(traced, inputs)
    validate_output_keys({k: None for k in keys}, FULL_LR_OUTPUT_KEYS, what="mace_sog_cpu")

    exported = export_program(traced, inputs)
    pt2 = tmp_path / "mace_sog_cpu.pt2"
    payload = compile_artifact(exported, pt2, cuda=False)
    meta = build_metadata({"full_lr": FULL_LR_OUTPUT_KEYS})
    merged = install_artifacts(pt2, {"full_lr": payload}, metadata=meta)
    assert merged["has_full_lr_artifact"] is True
    assert read_metadata(pt2)["full_lr_output_keys"] == list(FULL_LR_OUTPUT_KEYS)

    fn = load_package(pt2)
    with torch.no_grad():
        loaded = fn(*inputs)
    if isinstance(loaded, (tuple, list)) and len(loaded) == 1 and isinstance(loaded[0], dict):
        loaded = loaded[0]
    errs = {}
    for idx, k in enumerate(FULL_LR_OUTPUT_KEYS):
        val = loaded[k] if isinstance(loaded, dict) else loaded[idx]
        errs[k] = (val - eager_out[k]).abs().max().item()
        assert errs[k] < 1e-8, f"CPU AOTI {k} err={errs[k]:.3e}"
    print(f"\n[CPU AOTI .pt2 ({len(payload)} B)] errs={errs}")


@pytest.mark.skipif(not CUDA_OP_READY, reason="CUDA or libsog_kspace_op.so unavailable")
def test_aoti_export_and_reload_cuda_op_dynamic_shapes(tmp_path: pathlib.Path):
    """Real MACESOGDeployable + CUDA sogkspace::latent_charge_sum -> dynamic-shape (N, E) AOTI .pt2."""
    problems = check_toolchain()
    if problems:
        pytest.skip("; ".join(problems))

    model = _make_model(seed=81, n_gaussian=5, output_scale=1.0, device="cuda")
    atoms16 = _make_nacl_periodic((2, 1, 1), seed=81)
    atoms32 = _make_nacl_periodic((2, 2, 1), seed=82)
    batch16 = _atoms_to_batch([atoms16], device="cuda")
    batch32 = _atoms_to_batch([atoms32], device="cuda")

    deploy = modules.MACESOGDeployable.from_macesog(
        model,
        settings=SolverSettings(
            mesh_backend="midtown",
            force_mode="ad",
            order=6,
            accuracy=1e-4,
            channel=0,
        ),
        backend="op",
        compile_friendly=True,
        device="cuda",
        dtype=torch.float64,
    )
    inputs16 = deploy.full_lr_inputs_from_atomic_data(batch16)
    inputs32 = deploy.full_lr_inputs_from_atomic_data(batch32)

    # Trace symbolically on N=16, export with dynamic N & E, compile once to CUDA .pt2
    traced = deploy.trace_full_lr(*inputs16, tracing_mode="symbolic")
    keys = output_keys_of(traced, inputs16)
    validate_output_keys({k: None for k in keys}, FULL_LR_OUTPUT_KEYS, what="mace_sog_cuda")

    dyn = deploy.full_lr_dynamic_shapes(*inputs16)
    exported = export_program(traced, inputs16, dynamic_shapes=dyn)
    pt2 = tmp_path / "mace_sog_cuda_dyn.pt2"
    payload = compile_artifact(exported, pt2, cuda=True)
    meta = build_metadata({"full_lr": FULL_LR_OUTPUT_KEYS})
    install_artifacts(pt2, {"full_lr": payload}, metadata=meta)

    fn = load_package(pt2)
    for label, inp in [("N=16", inputs16), ("N=32", inputs32)]:
        eager_out = deploy.full_lr(*inp)
        with torch.no_grad():
            loaded = fn(*inp)
        if isinstance(loaded, (tuple, list)) and len(loaded) == 1 and isinstance(loaded[0], dict):
            loaded = loaded[0]
        errs = {}
        for idx, k in enumerate(FULL_LR_OUTPUT_KEYS):
            val = loaded[k] if isinstance(loaded, dict) else loaded[idx]
            errs[k] = (val - eager_out[k]).abs().max().item()
            assert errs[k] < 1e-8, f"CUDA dynamic AOTI ({label}) {k} err={errs[k]:.3e}"
        print(f"\n[CUDA dynamic AOTI .pt2 ({len(payload)} B) {label}] errs={errs}")
