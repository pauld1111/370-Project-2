# AE370 Project 2: Debris-Cloud Impact on a Clamped Satellite Panel

Numerical solution of an initial boundary-value problem (IBVP): the transient stress in a 
clamped aluminium rear wall loaded by the debris cloud that a hypervelocity particle makes 
after punching through a Whipple bumper. The main output is a **yield map** over projectile 
diameter and impact speed, plus the critical impulse `J_crit` of the wall.

All time marching and spatial discretization are implemented from scratch. The only outside 
numerical call is a sparse LU factorization (`scipy.sparse.linalg.splu`) of the linear system at 
each step. 

## Synopsis

* **Rear wall:** Al 6061-T6, square, `L = 100 mm`, `h = 5 mm`, clamped on all four edges,
  at rest and undeformed at `t = 0`. Thin (Kirchhoff) plate:

  `rho_w h w_tt + D del^4 w = p(x,y,t)`, `D = E h^3 / (12 (1 - nu^2))`,
  `w = dw/dn = 0` on the boundary.
* **Load:** `p = F(t) g(r)`. `F` is a half-sine of duration `tau` with `integral F dt = J`.
  `g` is a parabolic footprint of radius `R`, `g ~ 1 - r^2/R^2`.
* **Debris cloud:** closed-form model after Swift (2001), with `G = Q = 1`. It maps projectile
  mass, speed and bumper properties to `(J, tau, R)`.
* **Quantity of interest:** `sigma* = max over (x, y, t) of the von Mises stress`.
  Because the plate is linear, `Sigma = sigma*/J` is independent of `J`, and
  `J_crit = sigma_Y(T) / Sigma`.
* **Thermal case:** results use the hot case, 100 C, which gives the lowest `J_crit`
  (notebook Sec. 1).

## Contents

| File | Purpose | 
| --- | --- |
| `Global_Constants.py` | All fixed numbers: geometry, material properties and temperature tables, handbook reference values, numerical defaults. SI units, temperatures in C. |
| `Global_Functions.py` | The solver and everything it needs (see below). |
| `Plate_Stress_Response.ipynb` | Main notebook: thermal-case choice, verification, resolution study, results and yield map. | 
| `370_Debris_Cloud_Math.ipynb` | Standalone, short worked example of the debris-cloud closure for one case (1 mm diameter, 500 kg/m^3 density, 20 km/s impact velocity), with energy and momentum assertions. |
| `requirements.txt` | Python dependencies. |

## `Global_Functions.py`

| Group | Functions |
| --- | --- |
| Material and scaling | `material_at_T`, `plate_rigidity`, `fundamental_period`, `omega_clamped_11`, `thermal_restrained_stress`, `kirchhoff_checks` |
| Debris cloud | `cloud_pulse(MP, Um, K, S, G, Q, R0, beta, eta) -> (J, tau, R)` |
| Spatial operators | `build_biharmonic` (13-point stencil, ghost-node clamped or simply-supported edges) |
| Load | `disk_footprint` (top-hat or parabolic, sub-cell sampled, normalized to unit integral), `half_sine_pulse` |
| Stress recovery | `curvatures` (one-sided second-order closure at clamped walls), `surface_stress`, `von_mises` |
| Solver | `PlateSolver`: `.march()` (trapezoidal rule), `.static_solve()`, `.eigenvalues()`, `.stress_fields()` |
| High-level runs | `run_pulse`, `run_impulsive`, `sigma_per_impulse`, `critical_impulse` |
| Verification | `manufactured` (manufactured solution and its forcing), `navier_ss_response` (exact modal series, simply supported) |
| Convergence | `richardson`, `observed_order` |

## Numerical method

* **Space:** second-order finite differences on an `N x N` interior grid, `dx = L/(N+1)`.
  The 13-point biharmonic operator uses a ghost node `w_{-1} = w_1` at a clamped edge.
* **Time:** trapezoidal rule (Newmark average acceleration) on the first-order system `(w, v)`.
  It is second-order, A-stable and non-dissipative. With a constant `dt` the matrix
  `I + dt^2 A / 4` is LU-factored once and re-used at every step.
* **Stress:** curvatures by central differences, and by the one-sided formula
  `w_nn = (8 w_1 - w_2) / (2 dx^2)` at a clamped wall, where the peak stress occurs.
  The static test in the notebook shows this wall stress converges at about first order, so
  the stress is the limiting quantity in the resolution study.

## Setup

* Python 3.10 or later (the notebook was last run with Python 3.15).
* `numpy`, `scipy`, `matplotlib`, and Jupyter.

```bash
pip install numpy scipy matplotlib jupyter
```

Keep `Global_Constants.py`, `Global_Functions.py` and both notebooks in the **same folder**.
The code imports them with `import Global_Constants as GC` and `import Global_Functions as GF`.

## Running

```bash
jupyter notebook Plate_Stress_Response.ipynb
```

Choose **Kernel -> Restart & Run All**. The notebook must be run in order, because later cells
re-use variables from earlier ones (`m`, `s81`, `T1h`, the lookup table `Sig_tab`, and so on).
Run time depends on the machine; the full notebook took several minutes in our runs, and the
resolution study (Sec. 3) and the lookup-table build (Sec. 6.1) are the slowest parts.

Notebook sections:

| Section | Content |
|---|---|
| 0 | Setup and plotting fixes (constrained layout, no minor log-tick labels) |
| 1 | Which thermal case limits: cold, room, hot. Result: hot, 100 C |
| 2 | Verification: eigenfrequencies, static plate limits, manufactured solution, Navier series, energy balance, short-pulse behavior and load profile, independent checks, summary |
| 3 | Resolution study: spatial, temporal, stability, run length, footprint sub-sampling, nodes across `R` |
| 4 | `Sigma(tau/T1, R/L)` map and dynamic load factor |
| 5 | Hand-off to the debris-cloud model |
| 6 | Cloud-driven results: `Sigma` lookup table (parabolic footprint), yield map, critical projectile mass `m_crit(v)` |
| end | Diagnostic: `sigma(t)` near the peak |

To shorten Sec. 3, set `FAST = True` in its first code cell; this limits the grid to `N <= 63`.
`370_Debris_Cloud_Math.ipynb` is independent of the plate solver and runs in a second.

## Using the solver

```python
import Global_Constants as GC, Global_Functions as GF

mat = GF.material_at_T(GC.AL6061_T6, GC.T_HOT_C)           # E and sigma_y at 100 C
s   = GF.PlateSolver(81, GC.L_PLATE, GC.H_PLATE, mat["E"], mat["nu"], mat["rho"])

# cloud for a 1 mm, 500 kg/m^3 particle at 20 km/s
rho_p, d_p, U = 500.0, 1e-3, 20e3
K = 1.5 * GC.AL7075_T6["rho"] * GC.H_BUMPER / (rho_p * d_p)
J, tau, R = GF.cloud_pulse(rho_p*3.14159265/6*d_p**3, U, K, GC.S_STANDOFF)

Sigma, run = GF.sigma_per_impulse(s, tau, R, profile="parabolic")   # Pa per N s
print("J_crit [N s] =", GF.critical_impulse(mat["sigma_y"], Sigma))
```

`cloud_pulse` returns `NaN` for `tau` and `R` when `Q K G^2 >= 1` (no forward cone).

## Choices that affect results

* **Footprint:** the parabolic profile is used for all results. A sharp-edged top-hat load does
  not converge for `tau/T1 < 0.02` (notebook Sec. 2.6), which includes the representative cloud.
* **Run length:** `3 T1` after the load. Shorter runs miss the peak.
* **Time step:** `dt = tau/20` in the lookup table. The impulsive limit uses `dt = T1/4000`.
* **Grid:** `N = 41` for fast sweeps (conservative), `N = 61` for the lookup table, and
  `N = 81` or Richardson-extrapolated values for headline numbers. Resolution error on `Sigma`
  at `N = 61` is a few percent; see Sec. 3 and the report for the measured values.
* **Validity range of the lookup:** `0.005 <= tau/T1 <= 3` and `R/L >= 0.05`. Outside it, the
  code uses the impulsive limit, a quasi-static solve, or marks the point unavailable (the
  reason is stored per point in `status`).
* **Thin-plate guard rails:** `L/h = 20` is at the limit of the usual rule of thumb, and the
  small-deflection limit is `w_max/h < 0.3` (`GC.WMAX_OVER_H_LIMIT`).

## Known limitations

* Elastic response only. `J_crit` marks the onset of yielding, not failure or perforation.
* The wall is assumed free of thermal stress (checked only as a caveat via
  `thermal_restrained_stress`).
* The temperature tables in `Global_Constants.py` for Al 6061-T6 are marked `[APPROX]`.
  Since thermal analysis was not the focus of this report, the team determined it was sufficient
  to use approximated values. If these results are to be used in the future or expanded upon, 
  these thermal values should be checked against a vetted source (the report's yield table is from ASM, 1990).
* Cloud model: no hole-diameter or energy-partition calibration (`G = Q = 1`), centered load,
  `beta = eta = 1`.
* The notebook shows figures inline and does not save them. Add `fig.savefig(...)` to the cells
  whose figures are in the report.

## References

* Swift, H. F. (2001), debris-cloud closure used in `cloud_pulse`; see `sources.bib`.
* Leissa, A. W., *Vibration of Plates* (clamped-plate frequency coefficient 35.99).
* Timoshenko and Woinowsky-Krieger, *Theory of Plates and Shells* (static clamped-plate
  coefficients 0.00126 and 0.0513).
* ASM International (1990), yield stress of Al 6061-T6 versus temperature.

## Authors

Paul Danguilan, Connor Edelstein, Raiden Mosier, Edison Zhu. University of Illinois
Urbana-Champaign, AE 370, Fall 2026.