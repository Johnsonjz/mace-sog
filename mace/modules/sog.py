"""Real MACE + SOG 2.0 training and Mode B (1F+1B) deployment integration.

Couples real ``ScaleShiftMACE`` (with ``e3nn`` equivariant message passing) to
the SOG 2.0 long-range electrostatics library across all three coupling points:

1. Real-space pair kernel (``sog.v2.SOGKernel`` / ``LESKernel``) initialized
   from the single-hop cutoff ``r_max`` (never ``r_max * num_interactions``).
2. Per-atom scalar latent-charge readouts ``q_raw`` of shape ``(N, C)`` built
   directly on top of MACE's per-layer equivariant product features.
3. Conservative energy, force, and affine virial:
   - Training (``MACESOG``): single autograd graph over ``E_sr + E_lr`` using
     ``sog.build_sog`` / ``sog.Sog`` with MACE's symmetric displacement strain.
   - Deployment (``MACESOGDeployable``): single-graph 1F+1B via
     ``sog.v2.LongRangeSolver`` (``sogkspace::latent_charge_sum`` CUDA custom op
     or ``TraceableLongRangeSolver`` reference) with exact periodic/non-periodic
     edge-vector differentiation of ``E_sr + LongRangeSolver.fused_seed(sol, q_raw)``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from sog import ChargeConstraint, Sog, build_sog, lr_energy
from sog.v2 import (
    COULOMB_CONSTANT,
    SOG_DEFAULT_B,
    SOG_DEFAULT_M,
    BaseInteractionKernel,
    LongRangeSolver,
    SolverSettings,
    TraceableLongRangeSolver,
    grid_rule,
    kspace_op,
    vir9_to_3x3,
)
from sog.v2.export import trace_with_make_fx

from mace.modules.blocks import LinearReadoutBlock, NonLinearReadoutBlock
from mace.modules.models import ScaleShiftMACE
from mace.modules.utils import (
    get_atomic_virials_stresses,
    get_outputs,
    prepare_graph,
    safe_double,
    select_and_scatter_node_energy,
)
from mace.tools import compile as mace_compile
from mace.tools.scatter import scatter_sum


class PureSphericalHarmonics(nn.Module):
    """Pure-PyTorch drop-in replacement for ``e3nn.o3.SphericalHarmonics``.

    ``e3nn.o3._spherical_harmonics`` is decorated with ``@torch.jit.script``,
    which triggers a ``FakeTensor.data_ptr`` crash inside TorchScript's CUDA
    interpreter when tracing with ``make_fx`` / ``torch.export`` on GPU.
    This module evaluates the exact same real spherical harmonics polynomials
    (up to ``lmax <= 4``) using standard eager PyTorch operations.
    """

    def __init__(self, orig: o3.SphericalHarmonics) -> None:
        super().__init__()
        self.normalize = bool(orig.normalize)
        self.normalization = str(orig.normalization)
        self._ls_list = list(orig._ls_list)
        self._lmax = int(orig._lmax)
        self._is_range_lmax = bool(orig._is_range_lmax)
        if self._lmax > 4:
            raise NotImplementedError(
                f"PureSphericalHarmonics supports lmax <= 4, got {self._lmax}"
            )
        if self.normalization == "integral":
            scale = torch.cat(
                [
                    (math.sqrt(2 * l + 1) / math.sqrt(4.0 * math.pi))
                    * torch.ones(2 * l + 1, dtype=torch.float64)
                    for l in self._ls_list
                ]
            )
        elif self.normalization == "component":
            scale = torch.cat(
                [
                    math.sqrt(2 * l + 1) * torch.ones(2 * l + 1, dtype=torch.float64)
                    for l in self._ls_list
                ]
            )
        else:
            scale = torch.ones(
                sum(2 * l + 1 for l in self._ls_list), dtype=torch.float64
            )
        self.register_buffer("_scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            x = F.normalize(x, dim=-1)
        xx, yy, zz = x[..., 0], x[..., 1], x[..., 2]
        sh_0_0 = torch.ones_like(xx)
        if self._lmax == 0:
            sh = sh_0_0.unsqueeze(-1)
        else:
            sh_1_0, sh_1_1, sh_1_2 = xx, yy, zz
            if self._lmax == 1:
                sh = torch.stack([sh_0_0, sh_1_0, sh_1_1, sh_1_2], dim=-1)
            else:
                s3 = math.sqrt(3.0)
                y2 = yy * yy
                x2z2 = xx * xx + zz * zz
                sh_2_0 = s3 * xx * zz
                sh_2_1 = s3 * xx * yy
                sh_2_2 = y2 - 0.5 * x2z2
                sh_2_3 = s3 * yy * zz
                sh_2_4 = (0.5 * s3) * (zz * zz - xx * xx)
                if self._lmax == 2:
                    sh = torch.stack(
                        [
                            sh_0_0,
                            sh_1_0, sh_1_1, sh_1_2,
                            sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4,
                        ],
                        dim=-1,
                    )
                else:
                    sh_3_0 = math.sqrt(5.0 / 6.0) * (sh_2_0 * zz + sh_2_4 * xx)
                    sh_3_1 = math.sqrt(5.0) * sh_2_0 * yy
                    sh_3_2 = math.sqrt(3.0 / 8.0) * (4.0 * y2 - x2z2) * xx
                    sh_3_3 = 0.5 * yy * (2.0 * y2 - 3.0 * x2z2)
                    sh_3_4 = math.sqrt(3.0 / 8.0) * zz * (4.0 * y2 - x2z2)
                    sh_3_5 = math.sqrt(5.0) * sh_2_4 * yy
                    sh_3_6 = math.sqrt(5.0 / 6.0) * (sh_2_4 * zz - sh_2_0 * xx)
                    if self._lmax == 3:
                        sh = torch.stack(
                            [
                                sh_0_0,
                                sh_1_0, sh_1_1, sh_1_2,
                                sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4,
                                sh_3_0, sh_3_1, sh_3_2, sh_3_3, sh_3_4, sh_3_5, sh_3_6,
                            ],
                            dim=-1,
                        )
                    else:
                        sh_4_0 = 0.935414346693485 * sh_3_0 * zz + 0.935414346693485 * sh_3_6 * xx
                        sh_4_1 = (
                            0.661437827766148 * sh_3_0 * yy
                            + 0.810092587300982 * sh_3_1 * zz
                            + 0.810092587300983 * sh_3_5 * xx
                        )
                        sh_4_2 = (
                            -0.176776695296637 * sh_3_0 * zz
                            + 0.866025403784439 * sh_3_1 * yy
                            + 0.684653196881458 * sh_3_2 * zz
                            + 0.684653196881457 * sh_3_4 * xx
                            + 0.176776695296637 * sh_3_6 * xx
                        )
                        sh_4_3 = (
                            -0.306186217847897 * sh_3_1 * zz
                            + 0.968245836551855 * sh_3_2 * yy
                            + 0.790569415042095 * sh_3_3 * xx
                            + 0.306186217847897 * sh_3_5 * xx
                        )
                        sh_4_4 = (
                            -0.612372435695795 * sh_3_2 * xx
                            + sh_3_3 * yy
                            - 0.612372435695795 * sh_3_4 * zz
                        )
                        sh_4_5 = (
                            -0.306186217847897 * sh_3_1 * xx
                            + 0.790569415042096 * sh_3_3 * zz
                            + 0.968245836551854 * sh_3_4 * yy
                            - 0.306186217847897 * sh_3_5 * zz
                        )
                        sh_4_6 = (
                            -0.176776695296637 * sh_3_0 * xx
                            - 0.684653196881457 * sh_3_2 * xx
                            + 0.684653196881457 * sh_3_4 * zz
                            + 0.866025403784439 * sh_3_5 * yy
                            - 0.176776695296637 * sh_3_6 * zz
                        )
                        sh_4_7 = (
                            -0.810092587300982 * sh_3_1 * xx
                            + 0.810092587300982 * sh_3_5 * zz
                            + 0.661437827766148 * sh_3_6 * yy
                        )
                        sh_4_8 = -0.935414346693485 * sh_3_0 * xx + 0.935414346693486 * sh_3_6 * zz
                        sh = torch.stack(
                            [
                                sh_0_0,
                                sh_1_0, sh_1_1, sh_1_2,
                                sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4,
                                sh_3_0, sh_3_1, sh_3_2, sh_3_3, sh_3_4, sh_3_5, sh_3_6,
                                sh_4_0, sh_4_1, sh_4_2, sh_4_3, sh_4_4, sh_4_5, sh_4_6, sh_4_7, sh_4_8,
                            ],
                            dim=-1,
                        )
        if not self._is_range_lmax:
            sh = torch.cat(
                [sh[..., l * l : (l + 1) * (l + 1)] for l in self._ls_list], dim=-1
            )
        return sh * self._scale.to(dtype=sh.dtype, device=sh.device)


def _build_sog_readout(
    mace_readout: nn.Module,
    num_heads: int,
    n_channels: int,
    mlp_irreps: Optional[o3.Irreps] = None,
    cueq_config: Optional[Any] = None,
    oeq_config: Optional[Any] = None,
) -> nn.Module:
    """Create a scalar latent-charge readout mirroring a MACE energy readout."""
    irrep_out = o3.Irreps(f"{num_heads * n_channels}x0e")
    if isinstance(mace_readout, LinearReadoutBlock):
        return LinearReadoutBlock(
            irreps_in=mace_readout.linear.irreps_in,  # type: ignore[arg-type]
            irrep_out=irrep_out,
            cueq_config=cueq_config,
            oeq_config=oeq_config,
        )
    if isinstance(mace_readout, NonLinearReadoutBlock):
        hidden_irr = mlp_irreps if mlp_irreps is not None else mace_readout.hidden_irreps
        return NonLinearReadoutBlock(
            irreps_in=mace_readout.linear_1.irreps_in,  # type: ignore[arg-type]
            MLP_irreps=hidden_irr,
            gate=mace_readout.non_linearity._modules["acts"][0].f,  # type: ignore[index]
            irrep_out=irrep_out,
            num_heads=mace_readout.num_heads,
            cueq_config=cueq_config,
            oeq_config=oeq_config,
        )
    raise TypeError(f"Unsupported MACE readout block type: {type(mace_readout).__name__}")


class MACESOG(ScaleShiftMACE):
    """Real ``ScaleShiftMACE`` coupled to a SOG 2.0 long-range electrostatics head."""

    def __init__(
        self,
        sog_arguments: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self._mace_init_kwargs = dict(kwargs)
        super().__init__(**kwargs)
        self._init_sog_head(
            sog_arguments=sog_arguments,
            r_max=float(kwargs["r_max"]),
            cueq_config=kwargs.get("cueq_config", None),
            oeq_config=kwargs.get("oeq_config", None),
        )

    def _init_sog_head(
        self,
        *,
        sog_arguments: Optional[Dict[str, Any]],
        r_max: float,
        cueq_config: Optional[Any] = None,
        oeq_config: Optional[Any] = None,
        small_init_std: Optional[float] = None,
    ) -> None:
        args = dict(sog_arguments or {})
        self._sog_arguments = dict(args)

        # Single-hop cutoff rule: NEVER multiply r_max by num_interactions.
        r_cut = float(args.get("r_cut", r_max))
        self.sog_n_channels = int(args.get("n_channels", 1))
        self.sog_output_scale = float(args.get("output_scale", 0.1))
        charge_neutral = bool(args.get("charge_neutral", True))
        constrained_channel = int(args.get("constrained_channel", 0))
        constraint = (
            ChargeConstraint(channel=constrained_channel, neutral=True)
            if charge_neutral
            else None
        )
        mode = str(args.get("mode", "direct"))
        kspace_tolerance = float(args.get("kspace_tolerance", 1e-8))
        n_gaussian = int(args.get("n_gaussian", SOG_DEFAULT_M))
        width_ratio = float(args.get("width_ratio", SOG_DEFAULT_B))
        trainable_kernel = bool(args.get("trainable_kernel", True))
        prefactor = float(args.get("prefactor", COULOMB_CONSTANT))
        kernel: Optional[BaseInteractionKernel] = args.get("kernel", None)
        kernel_dtype = args.get("kernel_dtype", torch.float64)

        self.sog: Sog = build_sog(
            r_cut=r_cut,
            kernel=kernel,
            n_channels=self.sog_n_channels,
            n_gaussian=n_gaussian,
            width_ratio=width_ratio,
            trainable_kernel=trainable_kernel,
            mode=mode,
            kspace_tolerance=kspace_tolerance,
            constraint=constraint,
            prefactor=prefactor,
            dtype=kernel_dtype,
        )
        if "remove_self_interaction" in args:
            self.sog.solver.remove_self_interaction = bool(args["remove_self_interaction"])
        if "pme_order" in args:
            self.sog.solver.pme_order = int(args["pme_order"])
        if "pme_accuracy" in args:
            self.sog.solver.pme_accuracy = float(args["pme_accuracy"])
        if "pme_spacing" in args and args["pme_spacing"] is not None:
            self.sog.solver.pme_spacing = float(args["pme_spacing"])
        if "realspace_chunk_size" in args and args["realspace_chunk_size"] is not None:
            self.sog.solver.realspace_chunk_size = int(args["realspace_chunk_size"])

        mlp_irr_arg = args.get("charge_mlp_irreps", None)
        mlp_irreps = o3.Irreps(mlp_irr_arg) if mlp_irr_arg is not None else None
        self.sog_readouts = nn.ModuleList(
            [
                _build_sog_readout(
                    readout,
                    num_heads=len(self.heads),
                    n_channels=self.sog_n_channels,
                    mlp_irreps=mlp_irreps,
                    cueq_config=cueq_config,
                    oeq_config=oeq_config,
                )
                for readout in self.readouts
            ]
        )
        if small_init_std is not None:
            with torch.no_grad():
                for ro in self.sog_readouts:
                    if isinstance(ro, LinearReadoutBlock):
                        ro.linear.weight.normal_(0.0, float(small_init_std))
                    elif isinstance(ro, NonLinearReadoutBlock):
                        ro.linear_2.weight.normal_(0.0, float(small_init_std))

    @classmethod
    def from_pretrained(
        cls,
        sr_model: ScaleShiftMACE,
        sog_arguments: Optional[Dict[str, Any]] = None,
        *,
        small_init_std: float = 0.02,
        dtype: Optional[torch.dtype] = None,
    ) -> "MACESOG":
        """Attach a SOG 2.0 head onto an existing pretrained ``ScaleShiftMACE``."""
        import copy

        base = copy.deepcopy(sr_model)
        if dtype is not None:
            base = base.to(dtype=dtype)
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        # Transfer all state (modules, parameters, buffers, plain attributes) from ScaleShiftMACE.
        for k, v in base.__dict__.items():
            if k in ("_modules", "_parameters", "_buffers"):
                continue
            obj.__dict__[k] = v
        for k, v in base._parameters.items():
            obj._parameters[k] = v
        for k, v in base._buffers.items():
            obj._buffers[k] = v
        for k, v in base._modules.items():
            obj._modules[k] = v
        obj._mace_init_kwargs = None
        ref_dtype = next(obj.parameters()).dtype
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(ref_dtype)
            obj._init_sog_head(
                sog_arguments=sog_arguments,
                r_max=float(obj.r_max.item()),
                small_init_std=small_init_std,
            )
        finally:
            torch.set_default_dtype(prev_dtype)
        return obj

    def compute_sr_and_charges(
        self,
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        vectors: torch.Tensor,
        lengths: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        node_heads: torch.Tensor,
        num_atoms_arange: torch.Tensor,
        *,
        is_lammps: bool = False,
        lammps_class: Optional[Any] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        joint_embedding_data: Optional[Dict[str, torch.Tensor]] = None,
        use_float64_accumulation: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Run the real MACE equivariant backbone to produce SR energies and raw latent charges.

        Returns
        -------
        e0, e0_accumulated, inter_e, node_e0, node_inter_es, node_feats_out, q_raw
            where ``q_raw`` has shape ``(N, C)`` and remains attached to the autograd graph.
        """
        num_heads = len(self.heads)

        # Atomic energies
        raw_e0 = self.atomic_energies_fn(node_attrs)
        if num_heads == 1:
            node_e0 = raw_e0[:, 0]
        else:
            node_e0 = raw_e0[num_atoms_arange, node_heads]
        e0 = scatter_sum(src=node_e0, index=batch, dim=0, dim_size=num_graphs).to(
            vectors.dtype
        )
        e0_accumulated = e0
        if use_float64_accumulation:
            e0_accumulated = scatter_sum(
                src=node_e0.to(torch.float64),
                index=batch,
                dim=0,
                dim_size=num_graphs,
            )

        # Embeddings
        node_feats = self.node_embedding(node_attrs)
        edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(
            lengths, node_attrs, edge_index, self.atomic_numbers
        )

        if hasattr(self, "pair_repulsion"):
            pair_node_energy = self.pair_repulsion_fn(
                lengths, node_attrs, edge_index, self.atomic_numbers
            )
            if is_lammps:
                pair_node_energy = pair_node_energy[: lammps_natoms[0]]
        else:
            pair_node_energy = torch.zeros_like(node_e0)

        if hasattr(self, "joint_embedding") and joint_embedding_data is not None:
            embedding_features: Dict[str, torch.Tensor] = {
                name: joint_embedding_data[name] for name in self.embedding_specs
            }
            node_feats = node_feats + self.joint_embedding(
                batch, embedding_features, num_graphs
            )
            if hasattr(self, "embedding_readout"):
                embedding_node_energy, embedding_energy = select_and_scatter_node_energy(
                    self.embedding_readout(node_feats, node_heads),
                    num_atoms_arange,
                    node_heads,
                    batch,
                    num_graphs,
                )
                e0 = e0 + embedding_energy
                if use_float64_accumulation:
                    e0_accumulated = e0_accumulated + scatter_sum(
                        src=embedding_node_energy.to(torch.float64),
                        index=batch,
                        dim=0,
                        dim_size=num_graphs,
                    )
                node_e0 = safe_double(node_e0) + safe_double(embedding_node_energy)

        # Equivariant message-passing interactions & symmetric contractions
        node_es_list: List[torch.Tensor] = [pair_node_energy]
        node_feats_list: List[torch.Tensor] = []
        node_qs_list: List[torch.Tensor] = []

        for i, (interaction, product) in enumerate(zip(self.interactions, self.products)):
            node_attrs_slice = node_attrs
            if is_lammps and i > 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
            node_feats, sc = interaction(
                node_attrs=node_attrs_slice,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
                cutoff=cutoff,
                first_layer=(i == 0),
                lammps_class=lammps_class,
                lammps_natoms=lammps_natoms,
            )
            if is_lammps and i == 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
            node_feats = product(
                node_feats=node_feats, sc=sc, node_attrs=node_attrs_slice
            )
            node_feats_list.append(node_feats)

        # Short-range energy & latent charge readouts
        for i, (readout, sog_readout) in enumerate(zip(self.readouts, self.sog_readouts)):
            feat_idx = -1 if len(self.readouts) == 1 else i
            feat_i = node_feats_list[feat_idx]
            raw_es = readout(feat_i, node_heads)
            if num_heads == 1:
                node_es_list.append(raw_es[:, 0])
            else:
                node_es_list.append(raw_es[num_atoms_arange, node_heads])

            raw_qs = sog_readout(feat_i, node_heads)
            if num_heads == 1:
                node_qs_list.append(raw_qs.reshape(-1, self.sog_n_channels))
            else:
                q_reshaped = raw_qs.reshape(-1, num_heads, self.sog_n_channels)
                node_qs_list.append(q_reshaped[num_atoms_arange, node_heads, :])

        node_feats_out = torch.cat(node_feats_list, dim=-1)
        node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
        node_inter_es = self.scale_shift(node_inter_es, node_heads)
        inter_e = scatter_sum(node_inter_es, batch, dim=-1, dim_size=num_graphs)
        q_raw = torch.sum(torch.stack(node_qs_list, dim=0), dim=0) * self.sog_output_scale

        return (
            e0,
            e0_accumulated,
            inter_e,
            node_e0,
            node_inter_es,
            node_feats_out,
            q_raw,
        )

    def forward(  # pylint: disable=arguments-renamed
        self,
        data: Dict[str, torch.Tensor],
        training: bool = False,
        compute_force: bool = True,
        compute_virials: bool = False,
        compute_stress: bool = False,
        compute_displacement: bool = False,
        compute_hessian: bool = False,
        compute_edge_forces: bool = False,
        compute_atomic_stresses: bool = False,
        lammps_mliap: bool = False,
        energy_accumulation_dtype: Optional[str] = "float64",
    ) -> Dict[str, Optional[torch.Tensor]]:
        use_float64_accumulation = False
        if energy_accumulation_dtype is not None:
            if energy_accumulation_dtype != "float64":
                raise ValueError("energy_accumulation_dtype must be None or 'float64'")
            use_float64_accumulation = data["node_attrs"].device.type != "mps"

        ctx = prepare_graph(
            data,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_displacement=compute_displacement,
            lammps_mliap=lammps_mliap,
        )
        is_lammps = ctx.is_lammps
        num_atoms_arange = ctx.num_atoms_arange.to(torch.int64)
        num_graphs = ctx.num_graphs
        displacement = ctx.displacement
        positions = ctx.positions
        vectors = ctx.vectors
        lengths = ctx.lengths
        cell = ctx.cell
        pbc = ctx.pbc
        node_heads = ctx.node_heads.to(torch.int64)
        interaction_kwargs = ctx.interaction_kwargs

        (
            e0,
            e0_accumulated,
            inter_e,
            node_e0,
            node_inter_es,
            node_feats_out,
            q_raw,
        ) = self.compute_sr_and_charges(
            node_attrs=data["node_attrs"],
            edge_index=data["edge_index"],
            vectors=vectors,
            lengths=lengths,
            batch=data["batch"],
            num_graphs=num_graphs,
            node_heads=node_heads,
            num_atoms_arange=num_atoms_arange,
            is_lammps=is_lammps,
            lammps_class=interaction_kwargs.lammps_class,
            lammps_natoms=interaction_kwargs.lammps_natoms,
            joint_embedding_data=data,
            use_float64_accumulation=use_float64_accumulation,
        )

        # Prepare strained positions & periodic cell for SOG long-range evaluation.
        has_disp = (
            compute_virials or compute_stress or compute_displacement
        ) and displacement is not None
        sog_positions = data["positions"] if has_disp else positions
        cell_sog: Optional[torch.Tensor] = None
        if cell is not None:
            cell_sog = cell.reshape(num_graphs, 3, 3)
            if pbc is not None:
                pbc_tensor = pbc.to(device=cell_sog.device).reshape(num_graphs, 3)
                no_pbc_mask = ~pbc_tensor.any(dim=-1)
                cell_sog = cell_sog.masked_fill(no_pbc_mask[:, None, None], 0.0)
            if has_disp and displacement is not None:
                sym_disp = 0.5 * (displacement + displacement.transpose(-1, -2))
                cell_sog = cell_sog + torch.matmul(cell_sog, sym_disp)

        total_charge = data.get("total_charge", None)
        sog_out = self.sog(
            positions=sog_positions,
            cell=cell_sog,
            latent_charges=q_raw,
            batch=data["batch"],
            total_charge=total_charge,
            compute_energy=True,
        )
        assert sog_out["E_lr"] is not None
        e_lr = sog_out["E_lr"].to(inter_e.dtype)

        sr_energy = e0 + inter_e
        if use_float64_accumulation:
            sr_energy = (
                e0_accumulated
                + scatter_sum(
                    src=node_inter_es.to(torch.float64),
                    index=data["batch"],
                    dim=-1,
                    dim_size=num_graphs,
                )
            ).to(sr_energy.dtype)
        total_energy = sr_energy + e_lr
        node_energy = safe_double(node_e0.clone()) + safe_double(node_inter_es.clone())

        forces, virials, stress, hessian, edge_forces, _ = get_outputs(
            energy=inter_e + e_lr,
            positions=positions,
            displacement=displacement,
            vectors=vectors,
            cell=cell,
            pbc=pbc,
            training=training,
            compute_force=compute_force,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_hessian=compute_hessian,
            compute_edge_forces=compute_edge_forces or compute_atomic_stresses,
        )

        atomic_virials: Optional[torch.Tensor] = None
        atomic_stresses: Optional[torch.Tensor] = None
        if compute_atomic_stresses and edge_forces is not None:
            atomic_virials, atomic_stresses = get_atomic_virials_stresses(
                edge_forces=edge_forces,
                edge_index=data["edge_index"],
                vectors=vectors,
                num_atoms=positions.shape[0],
                batch=data["batch"],
                cell=cell,
                pbc=pbc,
            )

        return {
            "energy": total_energy,
            "sr_energy": sr_energy,
            "lr_energy": e_lr,
            "node_energy": node_energy,
            "interaction_energy": inter_e,
            "forces": forces,
            "edge_forces": edge_forces,
            "virials": virials,
            "stress": stress,
            "atomic_virials": atomic_virials,
            "atomic_stresses": atomic_stresses,
            "hessian": hessian,
            "displacement": displacement,
            "node_feats": node_feats_out,
            "raw_latent_charges": q_raw,
            "latent_charges": sog_out["latent_charges"],
        }


class MACESOGDeployable(nn.Module):
    """Mode B single-graph (1F+1B) deployment wrapper for a real ``MACESOG`` model.

    Evaluates the real MACE backbone + ``sog.v2.LongRangeSolver`` (CUDA
    ``sogkspace::latent_charge_sum`` op or ``TraceableLongRangeSolver``) with
    a single backward pass through ``E_sr + LongRangeSolver.fused_seed(sol, q_raw)``
    with respect to ``edge_vec``, yielding exact conservative forces and affine
    virials for both periodic (orthorhombic & triclinic) and non-periodic systems.
    """

    def __init__(
        self,
        mace_sog: MACESOG,
        *,
        settings: Optional[SolverSettings] = None,
        backend: str = "auto",
        reference: Optional[TraceableLongRangeSolver] = None,
        nk: int = 16,
        box_size_max: Optional[float] = None,
        periodic: bool = True,
    ) -> None:
        super().__init__()
        self.mace = mace_sog
        self.num_elements = int(mace_sog.atomic_numbers.numel())
        self.periodic = bool(periodic)

        default_channel = (
            mace_sog.sog.constrained_channel if mace_sog.sog.charge_neutral else -1
        )
        if settings is None:
            settings = SolverSettings(
                mesh_backend="midtown",
                force_mode="ad",
                order=6,
                accuracy=1e-4,
                channel=default_channel,
                prefactor=mace_sog.sog.prefactor,
                kspace_tolerance=mace_sog.sog.solver.kspace_tolerance,
            )
        # Pre-resolve mesh spacing once at deployment init so that CUDA Graph
        # Capture (NPT replay) and symbolic make_fx tracing never trigger a
        # `.item()` host sync / GuardOnDataDependentSymNode inside `sigma_min()`.
        if settings.spacing is None:
            resolved_spacing = grid_rule.spacing(
                settings.mesh_backend,
                settings.order,
                mace_sog.sog.kernel.sigma_min(),
                mace_sog.sog.kernel.kspace_cutoff(settings.kspace_tolerance),
                accuracy=settings.accuracy,
                force_mode=settings.force_mode,
                metric=settings.accuracy_metric,
            )
            settings = SolverSettings(
                mesh_backend=settings.mesh_backend,
                force_mode=settings.force_mode,
                order=settings.order,
                accuracy=settings.accuracy,
                accuracy_metric=settings.accuracy_metric,
                spacing=resolved_spacing,
                channel=settings.channel,
                prefactor=settings.prefactor,
                kspace_tolerance=settings.kspace_tolerance,
            )
        if reference is None and backend == "reference" and box_size_max is not None:
            reference = TraceableLongRangeSolver.from_kernel(
                mace_sog.sog.kernel,
                box_size_max=box_size_max,
                nk=nk,
                kspace_tolerance=settings.kspace_tolerance,
                channel=settings.channel,
                prefactor=settings.prefactor,
            )
        self.solver = LongRangeSolver(
            mace_sog.sog.kernel,
            settings=settings,
            backend=backend,
            reference=reference,
            nk=nk,
        )
        # Pre-populate the CPU operator coefficient cache on real tensors so
        # tracing with `make_fx(..., tracing_mode="symbolic")` before any eager
        # call cannot poison `kernel._sog_op_args_cache` with a FakeTensor.
        if kspace_op.kernel_eligible(mace_sog.sog.kernel):
            kspace_op._cached_operator_args(mace_sog.sog.kernel)

    @classmethod
    def from_macesog(
        cls,
        trained_model: MACESOG,
        *,
        settings: Optional[SolverSettings] = None,
        backend: str = "auto",
        reference: Optional[TraceableLongRangeSolver] = None,
        nk: int = 16,
        box_size_max: Optional[float] = None,
        periodic: bool = True,
        compile_friendly: bool = True,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "MACESOGDeployable":
        """Build a deployment wrapper from a trained ``MACESOG`` model.

        When ``compile_friendly=True``, rebuilds the MACE backbone with
        ``mace.tools.compile.disable_e3nn_codegen()``, copies all parameters
        with ``strict=True``, and then applies ``mace.tools.compile.simplify()``
        so the resulting module has no legacy TorchScript ``e3nn`` submodules
        and can be traced by ``make_fx`` / ``torch.export`` / AOTInductor.
        """
        if not compile_friendly:
            model_copy = trained_model
        else:
            sog_args = dict(trained_model._sog_arguments)
            k_state = dict(trained_model.sog.kernel.to_state_dict())
            k_state["trainable"] = False
            sog_args["kernel"] = BaseInteractionKernel.from_state_dict(k_state)
            sog_args["trainable_kernel"] = False
            mace_kwargs = dict(trained_model._mace_init_kwargs)
            ref_param = next(trained_model.parameters())
            target_dtype = ref_param.dtype if dtype is None else dtype
            target_device = ref_param.device if device is None else torch.device(device)
            prev_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(target_dtype)
                with mace_compile.disable_e3nn_codegen():
                    model_copy = MACESOG(sog_arguments=sog_args, **mace_kwargs)
            finally:
                torch.set_default_dtype(prev_dtype)
            model_copy.load_state_dict(trained_model.state_dict(), strict=True)
            model_copy = mace_compile.simplify(model_copy)
            if isinstance(model_copy.spherical_harmonics, o3.SphericalHarmonics):
                model_copy.spherical_harmonics = PureSphericalHarmonics(
                    model_copy.spherical_harmonics
                )
            model_copy.to(device=target_device, dtype=target_dtype)
            model_copy.eval()

        return cls(
            model_copy,
            settings=settings,
            backend=backend,
            reference=reference,
            nk=nk,
            box_size_max=box_size_max,
            periodic=periodic,
        )

    def _backbone_sr_and_charges(
        self,
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute scalar SR energy and raw latent charges ``q_raw`` from ``edge_vec``."""
        n_tot = node_attrs.shape[0]
        device = edge_vec.device
        batch = torch.zeros(n_tot, dtype=torch.int64, device=device)
        node_heads = torch.zeros(n_tot, dtype=torch.int64, device=device)
        num_atoms_arange = torch.arange(n_tot, dtype=torch.int64, device=device)
        lengths = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True)

        (
            _e0,
            _e0_acc,
            _inter_e,
            node_e0,
            node_inter_es,
            _node_feats_out,
            q_raw,
        ) = self.mace.compute_sr_and_charges(
            node_attrs=node_attrs,
            edge_index=edge_index,
            vectors=edge_vec,
            lengths=lengths,
            batch=batch,
            num_graphs=1,
            node_heads=node_heads,
            num_atoms_arange=num_atoms_arange,
            use_float64_accumulation=False,
        )
        node_e = node_e0.to(edge_vec.dtype) + node_inter_es.to(edge_vec.dtype)
        if node_mask is not None:
            node_e = node_e * node_mask.to(dtype=node_e.dtype)
        e_sr = node_e.sum()
        return e_sr, q_raw

    def forward_1f1b(
        self,
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        coord: torch.Tensor,
        box: Optional[torch.Tensor] = None,
        *,
        node_mask: Optional[torch.Tensor] = None,
        n_node_per_frame: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
        communicator: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Single-graph 1F+1B evaluation returning ``{"energy", "force", "virial"}``.

        Note on virials: differentiating ``E_sr + fused_seed(sol, q_raw)`` with
        respect to ``edge_vec`` directly produces BOTH exact periodic/non-periodic
        forces (via sender/receiver scatter) and the exact SR + charge-response
        affine virial ``-(edge_vec^T @ dS/d(edge_vec))`` without missing periodic
        image shifts.
        """
        n_tot = coord.shape[0]
        if node_mask is None:
            node_mask = torch.ones(n_tot, dtype=torch.bool, device=coord.device)
        if n_node_per_frame is None:
            n_node_per_frame = torch.tensor([n_tot], dtype=torch.int64, device=coord.device)

        with torch.enable_grad():
            edge_vec_leaf = edge_vec.detach().requires_grad_(True)
            e_sr, q_raw = self._backbone_sr_and_charges(
                node_attrs=node_attrs,
                edge_index=edge_index,
                edge_vec=edge_vec_leaf,
                node_mask=node_mask,
            )
            sol = self.solver.solve(
                coord,
                q_raw.detach(),
                box=box,
                node_mask=node_mask,
                n_node_per_frame=n_node_per_frame,
                total_charge=total_charge,
                communicator=communicator,
            )
            seed = LongRangeSolver.fused_seed(sol, q_raw)
            (g_edge,) = torch.autograd.grad(
                e_sr + seed,
                (edge_vec_leaf,),
                create_graph=False,
                retain_graph=False,
                allow_unused=True,
            )

        if g_edge is None:
            g_edge = torch.zeros_like(edge_vec)

        # edge_vec[e] = r[dst] - r[src] + shift => F_i = sum_{src=i} g_e - sum_{dst=i} g_e
        src = edge_index[0]
        dst = edge_index[1]
        f_sr_resp = torch.zeros((n_tot, 3), dtype=edge_vec.dtype, device=edge_vec.device)
        f_sr_resp = f_sr_resp.index_add(0, src, g_edge)
        f_sr_resp = f_sr_resp.index_add(0, dst, -g_edge)

        # Affine virial W = -dS/d(eps) = -(edge_vec^T @ g_edge), symmetrized.
        w_raw = -(edge_vec.transpose(0, 1) @ g_edge)
        w_sr_resp = 0.5 * (w_raw + w_raw.transpose(0, 1))
        w_dir = vir9_to_3x3(sol.virial[0].to(dtype=w_sr_resp.dtype))
        w_tot = w_sr_resp + w_dir

        e_tot = (e_sr.detach() + sol.energy().to(dtype=e_sr.dtype)).reshape(1)
        f_tot = f_sr_resp + sol.force.to(dtype=f_sr_resp.dtype)
        return {
            "energy": e_tot,
            "force": f_tot,
            "virial": w_tot.reshape(1, 9),
        }

    def forward_atomic_data(
        self,
        data: Dict[str, torch.Tensor],
        *,
        box_override: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run 1F+1B deployment directly on a single-frame MACE ``AtomicData`` dict."""
        positions = data["positions"]
        edge_index = data["edge_index"]
        shifts = data["shifts"]
        edge_vec = positions[edge_index[1]] - positions[edge_index[0]] + shifts

        box: Optional[torch.Tensor]
        if box_override is not None:
            box = box_override
        elif not self.periodic:
            box = None
        else:
            pbc = data.get("pbc", None)
            cell = data.get("cell", None)
            if cell is None:
                box = None
            elif pbc is not None and not bool(pbc.any().item()):
                box = None
            else:
                cell_3x3 = cell.reshape(3, 3)
                if float(torch.abs(torch.linalg.det(cell_3x3)).item()) <= 1e-12:
                    box = None
                else:
                    box = cell_3x3.detach().to(device="cpu", dtype=torch.float64).reshape(1, 9).contiguous()

        qtot = total_charge if total_charge is not None else data.get("total_charge", None)
        return self.forward_1f1b(
            node_attrs=data["node_attrs"],
            edge_index=edge_index,
            edge_vec=edge_vec,
            coord=positions,
            box=box,
            total_charge=qtot,
        )

    def full_lr(
        self,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        n_local: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_mask: torch.Tensor,
        destination_order: torch.Tensor,
        destination_row_ptr: torch.Tensor,
        source_order: torch.Tensor,
        source_row_ptr: torch.Tensor,
        coord: torch.Tensor,
        box: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """``FullLRTraceable`` ABI entry point (Mode B 1F+1B)."""
        del edge_mask, destination_order, destination_row_ptr, source_order, source_row_ptr
        node_attrs = F.one_hot(atype.to(torch.int64), num_classes=self.num_elements).to(
            dtype=edge_vec.dtype
        )
        n_tot = coord.shape[0]
        node_mask = torch.arange(n_tot, device=coord.device) < n_local.reshape(-1)[0]
        box_arg = box if self.periodic else None
        return self.forward_1f1b(
            node_attrs=node_attrs,
            edge_index=edge_index,
            edge_vec=edge_vec,
            coord=coord,
            box=box_arg,
            node_mask=node_mask,
            n_node_per_frame=n_node.reshape(1).to(device=coord.device, dtype=torch.int64),
        )

    def full_lr_inputs_from_atomic_data(
        self,
        data: Dict[str, torch.Tensor],
        *,
        pin_box: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Build a 12-tensor ``FullLRTraceable`` input tuple from a single-frame MACE dict."""
        positions = data["positions"].detach()
        device = positions.device
        dtype = positions.dtype
        n_tot = int(positions.shape[0])
        edge_index = data["edge_index"].to(device=device, dtype=torch.int64)
        shifts = data["shifts"].detach().to(device=device, dtype=dtype)
        edge_vec = (positions[edge_index[1]] - positions[edge_index[0]] + shifts).contiguous()
        edge_mask = torch.ones(edge_index.shape[1], dtype=dtype, device=device)

        atype = data["node_attrs"].argmax(dim=-1).to(device=device, dtype=torch.int64)
        n_node = torch.tensor([n_tot], dtype=torch.int64, device=device)
        n_local = torch.tensor([n_tot], dtype=torch.int64, device=device)

        src, dst = edge_index[0], edge_index[1]
        dest_order = torch.argsort(dst)
        dest_row = torch.searchsorted(dst[dest_order], torch.arange(n_tot + 1, device=device))
        src_order = torch.argsort(src)
        src_row = torch.searchsorted(src[src_order], torch.arange(n_tot + 1, device=device))

        if self.periodic and "cell" in data and data["cell"] is not None:
            box = (
                data["cell"]
                .detach()
                .to(device="cpu", dtype=torch.float64)
                .reshape(1, 9)
                .contiguous()
            )
        else:
            box = torch.zeros(1, 9, dtype=torch.float64, device="cpu")
        if pin_box and torch.cuda.is_available():
            box = box.pin_memory()

        return (
            atype,
            n_node,
            n_local,
            edge_index,
            edge_vec,
            edge_mask,
            dest_order.to(torch.int64),
            dest_row.to(torch.int64),
            src_order.to(torch.int64),
            src_row.to(torch.int64),
            positions.contiguous(),
            box,
        )

    def full_lr_dynamic_shapes(self, *sample_inputs: Any) -> Any:
        del sample_inputs
        n_atoms = torch.export.Dim("n_atoms", min=2)
        n_edges = torch.export.Dim("n_edges", min=2)
        n_atoms_plus_1 = n_atoms + 1
        return (
            {0: n_atoms},        # atype
            None,                # n_node
            None,                # n_local
            {1: n_edges},        # edge_index
            {0: n_edges},        # edge_vec
            {0: n_edges},        # edge_mask
            {0: n_edges},        # destination_order
            {0: n_atoms_plus_1}, # destination_row_ptr
            {0: n_edges},        # source_order
            {0: n_atoms_plus_1}, # source_row_ptr
            {0: n_atoms},        # coord
            None,                # box
        )

    def trace_full_lr(
        self, *inputs: torch.Tensor, tracing_mode: str = "symbolic", **kwargs: Any
    ) -> nn.Module:
        del kwargs
        return trace_with_make_fx(_FullLRWrapper(self), inputs, tracing_mode=tracing_mode)


class _FullLRWrapper(nn.Module):
    def __init__(self, deployable: MACESOGDeployable) -> None:
        super().__init__()
        self.deployable = deployable

    def forward(
        self,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        n_local: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_mask: torch.Tensor,
        destination_order: torch.Tensor,
        destination_row_ptr: torch.Tensor,
        source_order: torch.Tensor,
        source_row_ptr: torch.Tensor,
        coord: torch.Tensor,
        box: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return self.deployable.full_lr(
            atype,
            n_node,
            n_local,
            edge_index,
            edge_vec,
            edge_mask,
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
            coord,
            box,
        )


__all__ = [
    "PureSphericalHarmonics",
    "MACESOG",
    "MACESOGDeployable",
]
