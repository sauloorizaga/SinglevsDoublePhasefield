# SinglevsDoublePhasefield
MATLAB GPU scripts for single vs double precision in 3D phase-field simulations on a single GPU: Cahn–Hilliard coarsening, block copolymers, and phase field crystal (CSRK2), with timings and capacity tests up to 1280^3.

# Half the Bits, Twice the Grid
Single versus Double Precision for Large-Scale Three-Dimensional Phase-Field Simulations on GPUs

## Overview
Large three-dimensional grids are not a luxury in phase-field modeling: quantitative
statistics such as coarsening rates are correct only on domains much larger than the
microstructure. GPUs have brought such grids to a single device, almost always in double
precision. Single precision halves the memory, and most GPUs are much faster in it; the
question is whether it still gives the correct physics.

These scripts answer that question for Fourier-based, energy-stable convex-splitting schemes.
Single and double precision are advanced side by side from the same initial data:
- **Cahn–Hilliard coarsening:** the coarsening exponent in single precision agrees to four digits with double precision on 256^3 and 512^3 grids.
- **Block copolymers:** with random initial data the energies agree to eight digits up to t = 1000; with symmetric initial data round-off selects where the domains form, in either precision.
- **Phase field crystal (CSRK2, second order):** the energies agree to five digits and the structure factors coincide over seventeen decades.
- **Cost:** single precision halves the memory, is 1.8 to 6 times faster on an RTX PRO 6000, an H100 NVL and an L40S, and reaches 1280^3, more than two billion unknowns, where double precision runs out of memory.
- **Showcase:** a complete crystal-formation run of the phase field crystal equation on 1280^3 points in single precision takes under four hours on a desktop GPU.

## Requirements
- MATLAB with the Parallel Computing Toolbox and an NVIDIA GPU
- Tested with MATLAB R2026a (NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GB) and R2024b (NVIDIA H100 NVL, L40S and A100 on the UNM CARC clusters)

## Contents
* `CH_Coarsening_Single_vs_Double.m` — Cahn–Hilliard coarsening in single and double precision: exponent, energy, field difference, mass and structure factor (Table 1, Figs. 1–2)
* `BCP_CS_Single_vs_Double.m` — block copolymer (and Cahn–Hilliard with alpha = 0), random or symmetric initial data (Table 2, Figs. 3–5)
* `PFC3D_CSRK2_Single_vs_Double.m` — phase field crystal with CSRK2 in single and double precision (Figs. 7–8)
* `PFC3D_CSRK2_bench.m` — CSRK2 benchmark in double precision, run on each GPU (Table 5)
* `PFC3D_CSRK2_Capacity.m` — capacity test at 1024^3 and 1280^3, double and single (Table 6)
* `Timing_Single_vs_Double.m` — time per step in double and single precision, run on each GPU (Table 3)
* `Timing_SDM_v3.m` — double, single and mixed precision: time, memory and mass (Table 4)
* `Plot_Timing_RTXPRO_H100.m` — timing figure for the RTX PRO 6000 and the H100 NVL (Fig. 6)
* `PFC3D_CSRK2_1280_ShowcasePanels.m` — full crystal-formation run on 1280^3 points in single precision, with the 2x2 figure and timings (Section 6.4, Fig. 9)

## Output: Cahn–Hilliard coarsening, 512^3
Running **CH_Coarsening_Single_vs_Double.m** generates:

<img src="SinglevsDouble_CH.png" width=800px>

## Output: phase field crystal with CSRK2, 256^3
Running **PFC3D_CSRK2_Single_vs_Double.m** generates:

<img src="SinglevsDouble_PFC.png" width=800px>

## Output: time per step and speedup
Running **Plot_Timing_RTXPRO_H100.m** generates:

<img src="Timing_RTXPRO_H100.png" width=800px>

## Output: crystal formation on 1280^3 points, single precision
Running **PFC3D_CSRK2_1280_ShowcasePanels.m** generates:

<img src="PFC_N1280_single_2x2.png" width=800px>

## Usage
```matlab
% Cahn-Hilliard coarsening (Table 1):
%   N = 256, Lbox = 10*pi, fitWin = [25 100]
%   N = 512, Lbox = 16*pi, fitWin = [50 100]
% run CH_Coarsening_Single_vs_Double.m

% Block copolymer: IC = 'R' or 'C', alpha = 20 (BCP) or 0 (CH), Tf = 100 or 1000
% run BCP_CS_Single_vs_Double.m

% Phase field crystal, N = 256, Tf = 100. At t = 10 the double-precision run
% prints h^{3/2}||phi||_2 = 5.469569695809, the cross-device value of Table 5
% run PFC3D_CSRK2_Single_vs_Double.m

% Benchmarks and capacity (run on each GPU):
% run Timing_Single_vs_Double.m, Timing_SDM_v3.m, PFC3D_CSRK2_bench.m, PFC3D_CSRK2_Capacity.m

% Showcase, N = 1280 (test first with N = 128 or 256; plot strides are set automatically).
% About 3.6 h of simulation and 2.5 h of plotting on the RTX PRO 6000; needs about 9 GB of disk
% for the rescue file of the final field.
% run PFC3D_CSRK2_1280_ShowcasePanels.m
```
Memory reported by the scripts is measured by MATLAB between operations; the device-level
usage, which includes the cuFFT work space, is higher.

## Citation
If you use this code, please cite:
Orizaga, S. (2027).
"Half the Bits, Twice the Grid: Single versus Double Precision for Large-Scale
Three-Dimensional Phase-Field Simulations on GPUs"
Submitted for publication.
Code available at:
https://github.com/sauloorizaga/SinglevsDoublePhasefield

## Contact
We welcome questions, feedback, and potential collaboration
opportunities — feel free to reach out! <br>
**Saulo Orizaga** — saulo.orizaga@nmt.edu <br>
Associate Professor of Mathematics <br>
New Mexico Institute of Mining and Technology <br>
Socorro, NM 87801, USA.
