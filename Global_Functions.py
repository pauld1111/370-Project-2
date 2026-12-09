import numpy as np
import scipy.sparse as sp
import Global_Variables as gv

# Global functions document; table of contents
#  1: General Functions
#  2: Structural Functions
#       2a: Aluminum 6061-T6
#       2b: Aluminum 7075-T6
#       2c: Panel Specifications

# -----------------------------------------------------------------------------------------
# 1: General Functions
# -----------------------------------------------------------------------------------------


# -----------------------------------------------------------------------------------------
# 2: Structural Functions
# -----------------------------------------------------------------------------------------
def get_aluminum_density(temp_k: float, rho_ref: float, alpha_ref: float) -> float:
    """
    Calculates temperature-dependent aluminum density.
    Uses a first-order volumetric thermal expansion model:
        rho = rho_ref / (1 + 3 * alpha * dT)

    Parameters:
    - temp_k: Target temperature in Kelvin.
    - rho_ref: Reference density at 20°C in g/cm³.
    - alpha_ref: Linear coefficient of thermal expansion in 1/K.
    Returns:
    - Density in g/cm³.
    """
    # Convert Kelvin to Celsius
    temp_c = temp_k - gv.CELSIUS_TO_KELVIN

    # Reference temperature
    T_ref = 20.0

    # Temperature difference
    dT = temp_c - T_ref

    # Volumetric expansion approximation
    rho_t = rho_ref / (1.0 + 3.0 * alpha_ref * dT)
    return rho_t

#2a: Aluminum 6061-T6
def get_rho_6061(temp): return get_aluminum_density(temp, gv.rho_6061_ref, gv.alpha_6061) 

#2b: Aluminum 7075-T6
def get_rho_7075(temp): return get_aluminum_density(temp, gv.rho_7075_ref, gv.alpha_7075)