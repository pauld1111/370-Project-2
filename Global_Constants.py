"""
Global_Constants.py
-------------------
All fixed numbers for the plate-response (stress) study.  SI units everywhere
(m, kg, s, Pa, N, N*s) except temperatures, which are in degrees C.

Nothing in here does any computation beyond building small lookup arrays.
Anything marked [PLACEHOLDER] or [APPROX] should be replaced with a vetted
value (MMPDS, NIST cryogenic database, your own design numbers) before the
report is written.
"""
import numpy as np

# --------------------------------------------------------------------------
# GEOMETRY
# --------------------------------------------------------------------------
L_PLATE = 0.100        # m   square side of the structural panel (10 cm)
H_PLATE = 0.005        # m   panel thickness (5 mm)
L_BUMPER = 0.100       # m   whipple shield side (10 cm)
H_BUMPER = 0.005       # m   whipple shield thickness (5 mm)
S_STANDOFF = 0.050     # m   [PLACEHOLDER] bumper-to-panel standoff
R0_CLOUD = 0.005       # m   [PLACEHOLDER] cloud radius at the bumper

# --------------------------------------------------------------------------
# MATERIALS  (room-temperature values, ~25 C)
# --------------------------------------------------------------------------
# Al 6061-T6 : structural panel.  sigma_y = typical 0.2% yield (MMPDS S-basis
# is lower, ~241 MPa for thick product; use that for a conservative design).
AL6061_T6 = dict(
    name="Al 6061-T6",
    E=68.9e9,          # Pa
    nu=0.33,
    rho=2700.0,        # kg/m^3
    sigma_y=276e6,     # Pa
    alpha=23.6e-6,     # 1/K  mean CTE
    # [APPROX] temperature scaling relative to the 25 C value.
    # Representative of handbook / cryogenic-database trends for 6061-T6:
    #   E rises ~7% at -150 C, falls ~3% at +100 C
    #   sigma_y rises ~10% at -150 C, falls ~4% at +100 C (short-term exposure)
    T_table_C=np.array([-196.0, -150.0, -80.0, 25.0, 100.0, 150.0, 200.0]),
    E_ratio=np.array([1.100, 1.070, 1.035, 1.000, 0.970, 0.945, 0.915]),
    sy_ratio=np.array([1.170, 1.100, 1.050, 1.000, 0.960, 0.900, 0.650]),
)

# Al 7075-T6 : whipple shield (only enters through the cloud closure, not the
# plate solve).  No temperature table -> constant properties.
AL7075_T6 = dict(
    name="Al 7075-T6",
    E=71.7e9,
    nu=0.33,
    rho=2810.0,
    sigma_y=503e6,
    alpha=23.4e-6,
    T_table_C=None, E_ratio=None, sy_ratio=None,
)

# --------------------------------------------------------------------------
# THERMAL CASES
# --------------------------------------------------------------------------
T_REF_C = 25.0         # C   reference temperature of the property table
T_COLD_C = -150.0      # C   eclipse
T_HOT_C = 100.0        # C   sunlit

# --------------------------------------------------------------------------
# CLASSICAL PLATE REFERENCE VALUES (used only for verification)
# --------------------------------------------------------------------------
OMEGA11_CLAMPED = 35.99            # omega_11 * L^2 * sqrt(rho h / D)   (Leissa)
OMEGA11_SIMPLY = 2.0 * np.pi**2    # = 19.739
STATIC_CENTER_CLAMPED = 0.00126    # w_c = c * q L^4 / D   (Timoshenko)
STATIC_CENTER_SIMPLY = 0.00406
STATIC_EDGE_MOMENT_CLAMPED = 0.0513  # |M_edge| = c * q L^2  (mid-edge, any nu)

# --------------------------------------------------------------------------
# NUMERICAL DEFAULTS
# --------------------------------------------------------------------------
N_DEFAULT = 41         # interior nodes per side (ODD so a node sits at the centre)
NPER_TAU = 40          # time steps per load duration  (dt <= tau/NPER_TAU)
NPER_T1 = 200          # time steps per fundamental period (dt <= T1/NPER_T1)
N_T1_RUN = 3.0         # simulate this many T1 after the load ends
SUBSAMPLE = 8          # sub-cell sampling for the disk-load footprint

# --------------------------------------------------------------------------
# DEFAULT LOAD (stand-ins until the debris-cloud notebook delivers numbers)
# --------------------------------------------------------------------------
R_OVER_L_DEFAULT = 0.32592
TAU_OVER_T1_DEFAULT = 0.15

# Kirchhoff validity guard rails
WMAX_OVER_H_LIMIT = 0.3   # small-deflection limit
L_OVER_H_MIN = 20.0       # thin-plate rule of thumb (your panel sits right at it)
