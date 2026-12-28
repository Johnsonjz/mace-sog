# MACE-SOG

Equivariant **MACE** (`ScaleShiftMACE` / `MACE-OMAT-0` / `MACE-MP`) extended with
**[SOG 2.0](https://github.com/Johnsonjz/sog)** real-space sum-of-Gaussians
long-range electrostatics (`mace.modules.sog`: `MACESOG`, `MACESOGDeployable`,
`PureSphericalHarmonics`).

Standard MACE foundation models (`MACE-OMAT-0`, `MACE-MP-0`, `MACE-OFF23`) are
strictly short-range message-passing potentials. **MACE-SOG** couples a
single-hop real-space 7-Gaussian `SOGKernel` ($r_{\text{cut}} = r_{\max}$,
**never** scaled by `num_interactions`) and a per-atom latent-charge readout
head onto `ScaleShiftMACE` with:

- **Training (`MACESOG` & `MACESOG.from_pretrained`)**: exact periodic direct
  $k$-sum / non-periodic pair sum in a single PyTorch autograd graph (`E`, `F`,
  and symmetric-strain `stress`/`virial`).
- **Deployment (`MACESOGDeployable` 1F+1B + AOTI `.pt2`)**: single-graph 1F+1B
  execution via the CUDA custom op `sogkspace::latent_charge_sum` (`midtown`
  CubeS₂ / `quads` / `bspline`, `ad`/`ik` forces, variable-cell NPT CUDA Graph
  Replay, and `make_fx` / `torch.export` / AOTInductor `.pt2` packaging).

> **Weight Sharing with [`symmetrix-xl-sog`](https://github.com/Johnsonjz/symmetrix-xl-sog):**
> Because Symmetrix-XL natively accelerates standard two-layer MH-0 MACE
> checkpoints, **we train only one converged `MACE-OMAT-0-medium + SOG 2.0`
> model per dataset** (using MACE's native two-stage readout: `LinearReadoutBlock`
> + `NonLinearReadoutBlock(64x0e)`, +8.4k parameters / +0.09% of the 9.06M
> medium model) and **share the exact same converged weights** across both
> `mace-sog` (PyTorch / CUDA Graph / AOTI) and `symmetrix-xl-sog` (native
> C++/Kokkos CUDA SM90 `staged` + LAMMPS NVE/NPT, FP64 parity `3.4e-8 eV` /
> FP32 staged parity `4.7e-7 eV`).

## Converged Benchmark Results (`MACE-OMAT-0-medium` vs `MACE-SOG`)

Pretrained `mace-omat-0-medium` (`9.06M` params, `r_max = 6.0 Å`, MH-0) fine-tuned
for 20 epochs (AdamW, cosine decay, EMA 0.995; backbone LR `1.5e-4`, SOG readout
LR `1e-3`, kernel LR `3e-4`) on the exact same splits as `dpa4c-sog`:
- **H2O-SCAN0** (5,936 train / 697 val / 716 test, 192 atoms): **energy + forces
  only** (H2O-SCAN0 virials are invalid and excluded).
- **LGPS-PBE** (5,241 train / 654 val / 654 test) and **LGPS-PBEsol**
  (2,265 train / 285 val / 285 test): energy + forces + masked stress.

### Held-out Test Accuracy (Shared Weights with `symmetrix-xl-sog`)

| Dataset | Model | Params | E MAE (meV/at) | E RMSE (meV/at) | F MAE (meV/Å) | F RMSE (meV/Å) | S MAE (GPa) | V RMSE (meV/at) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H2O-SCAN0** *(E+F)* | `mace-omat-0-medium` (SR) | 9.06M | **0.140** | **0.175** | 26.05 | 44.06 | — | — |
| **H2O-SCAN0** *(E+F)* | **`MACE-SOG`** | 9.07M | 0.151 | 0.187 | **25.89 (-0.6%)** | **43.96 (-0.2%)** | — | — |
| **LGPS-PBE** *(all)* | `mace-omat-0-medium` (SR) | 9.06M | 0.285 | 0.439 | 16.53 | 23.25 | 0.0380 | 5.866 |
| **LGPS-PBE** *(all)* | **`MACE-SOG`** | 9.07M | **0.236 (-17.3%)** | **0.374 (-14.7%)** | **13.43 (-18.8%)** | **19.16 (-17.6%)** | **0.0351 (-7.6%)** | **5.423 (-7.6%)** |
| **LGPS-PBE** *(400-atom)* | `mace-omat-0-medium` (SR) | 9.06M | 0.219 | 0.283 | 17.15 | 23.85 | 0.0364 | 5.434 |
| **LGPS-PBE** *(400-atom)* | **`MACE-SOG`** | 9.07M | **0.160 (-27.0%)** | **0.197 (-30.6%)** | **13.83 (-19.3%)** | **19.52 (-18.1%)** | **0.0335 (-7.8%)** | **5.016 (-7.7%)** |
| **LGPS-PBEsol** *(all)* | `mace-omat-0-medium` (SR) | 9.06M | 0.250 | 0.370 | 18.01 | 25.57 | 0.0329 | 4.894 |
| **LGPS-PBEsol** *(all)* | **`MACE-SOG`** | 9.07M | **0.224 (-10.3%)** | **0.332 (-10.1%)** | **14.92 (-17.1%)** | **21.31 (-16.6%)** | **0.0324 (-1.7%)** | **4.779 (-2.4%)** |

> On compact 12.4 Å water cells (`H2O-SCAN0`), a 2-layer $r_{\max} = 6.0\text{ Å}$
> message-passing MACE backbone already spans the entire cell ($2 r_{\max} = 12\text{ Å}$),
> so force gain is modest (`-0.6%`); on superionic 400-atom LGPS cells
> ($18\times 18\times 26\text{ Å}^3$), adding SOG 2.0 reduces energy RMSE by
> **-30.6%** and force MAE by **-19.3%** with only **+0.09%** parameters.

### PyTorch MD Performance Overhead (1× NVIDIA H20, CUDA Graph 1F+1B & LAMMPS)

| System | Mode (`dt`) | `MACE` SR (ms/step) | `MACE-SOG` (ms/step) | Overhead |
| :--- | :--- | ---: | ---: | ---: |
| **H2O (192 atoms)** | GPU CUDA Graph (0.5 fs) | 19.34 | 19.26 | **< 1%** |
| **H2O (192 atoms)** | LAMMPS NVE / NPT (0.5 fs) | 66.07 / 65.23 | 65.14 / 64.89 | **< 1%** |
| **H2O (1,536 atoms)** | GPU CUDA Graph (0.5 fs) | 139.50 | 139.11 | **< 1%** |
| **H2O (1,536 atoms)** | LAMMPS NVE / NPT (0.5 fs) | 455.05 / 464.76 | 435.81 / 439.44 | **< 1%** |
| **LGPS (400 atoms)** | GPU CUDA Graph (1.0 fs) | 24.85 | 24.67 | **< 1%** |
| **LGPS (400 atoms)** | LAMMPS NVE / NPT (1.0 fs) | 69.34 / 72.84 | 70.37 / 69.36 | **+1.5% / < 1%** |
| **LGPS (3,200 atoms)** | GPU CUDA Graph (1.0 fs) | 182.17 | 181.30 | **< 1%** |
| **LGPS (3,200 atoms)** | LAMMPS NVE / NPT (1.0 fs) | 518.06 / 518.58 | 521.75 / 513.28 | **+0.7% / < 1%** |

For **15–35× faster** MD execution of the exact same converged weights, export
the checkpoint to [`symmetrix-xl-sog`](https://github.com/Johnsonjz/symmetrix-xl-sog).

## Quick Start & Tests

```bash
# 1. Install SOG 2.0 (with libsog_kspace_op.so for CUDA 1F+1B)
git clone https://github.com/Johnsonjz/sog.git && pip install -e sog

# 2. Install MACE-SOG
pip install -e .

# 3. Run the 26-test SOG verification suite (training, FD, CUDA op, NPT Graph, AOTI .pt2)
pytest tests/extensions/sog/ -q
```

```python
import torch
from mace.modules.sog import MACESOG

sr = torch.load("mace-omat-0-medium.model", map_location="cpu", weights_only=False)
model = MACESOG.from_pretrained(
    sr,
    sog_arguments={
        "charge_mlp_irreps": "64x0e",
        "mode": "direct",
        "trainable_kernel": True,
        "charge_neutral": True,
        "output_scale": 0.1,
    },
)
```

See [`examples/finetune_mace_sog.py`](examples/finetune_mace_sog.py) for the full
fine-tuning, held-out evaluation, and Symmetrix-XL bundle export workflow.

## References

```bibtex
@article{ji2025sognet,
  author  = {Ji, Yajie and Liang, Jiuyang and Xu, Zhenli},
  title   = {Machine-learning interatomic potentials for long-range systems},
  journal = {Phys. Rev. Lett.},
  volume  = {135},
  number  = {17},
  pages   = {178001},
  year    = {2025},
  doi     = {10.1103/ssp9-7s81},
}

@article{ji2026sognet,
  author  = {Ji, Yajie and Liang, Jiuyang and Xu, Zhenli},
  title   = {Accurate learning of long-range interatomic potentials by coupling
             {C}artesian atomic cluster expansion and sum-of-{G}aussians neural
             networks},
  journal = {J. Chem. Phys.},
  volume  = {164},
  number  = {2},
  pages   = {024109},
  year    = {2026},
  doi     = {10.1063/5.0303312},
}

@inproceedings{mace,
  author    = {Batatia, Ilyes and Kov\'acs, D\'avid P\'eter and Simm, Gregor N.
               C. and Ortner, Christoph and Cs\'anyi, G\'abor},
  title     = {{MACE}: Higher order equivariant message passing neural networks
               for fast and accurate force fields},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {35},
  pages     = {11423--11436},
  year      = {2022},
}

@article{cheng2025les,
  author  = {Cheng, Bingqing},
  title   = {Latent {E}wald summation for machine learning of long-range
             interactions},
  journal = {npj Comput. Mater.},
  volume  = {11},
  pages   = {80},
  year    = {2025},
  doi     = {10.1038/s41524-025-01577-7},
}

@article{zhang2021scan0,
  author  = {Zhang, Chunyi and Tang, Fujie and Chen, Mohan and Xu, Jianhang and
             Zhang, Linfeng and Qiu, Diana Y. and Perdew, John P. and
             Klein, Michael L. and Wu, Xifan},
  title   = {Modeling liquid water by climbing up {J}acob's ladder in density
             functional theory facilitated by using deep neural network potentials},
  journal = {J. Phys. Chem. B},
  volume  = {125},
  number  = {41},
  pages   = {11444--11456},
  year    = {2021},
  doi     = {10.1021/acs.jpcb.1c03884},
}

@article{huang2021lgps,
  author  = {Huang, Jianxing and Zhang, Linfeng and Wang, Han and Zhao, Jinbao and
             Cheng, Jun and E, Weinan},
  title   = {Deep potential generation scheme and simulation protocol for the
             {Li$_{10}$GeP$_2$S$_{12}$}-type superionic conductors},
  journal = {J. Chem. Phys.},
  volume  = {154},
  number  = {9},
  pages   = {094703},
  year    = {2021},
  doi     = {10.1063/5.0041849},
}

@article{lammps,
  author  = {Thompson, Aidan P. and Aktulga, H. Metin and Berger, Richard and
             Bolintineanu, Dan S. and Brown, W. Michael and Crozier, Paul S.
             and in 't Veld, Pieter J. and Kohlmeyer, Axel and Moore, Stan G.
             and Nguyen, Trung Dac and others},
  title   = {{LAMMPS}---a flexible simulation tool for particle-based materials
             modeling at the atomic, meso, and continuum scales},
  journal = {Comput. Phys. Commun.},
  volume  = {271},
  pages   = {108171},
  year    = {2022},
  doi     = {10.1016/j.cpc.2021.108171},
}
```
