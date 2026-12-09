import numpy as np
import scipy.sparse as sp
import Global_Variables as gv
#Global functions document; table of contents
#  1: General Functions
#  2: Structural Functions
#  

#-----------------------------------------------------------------------------------------
# 1: General Functions
#-----------------------------------------------------------------------------------------




#-----------------------------------------------------------------------------------------
# 1: Structural Functions
#-----------------------------------------------------------------------------------------
def get_aluminum_density(temp_k: float, rho_ref: float = 2.81, alpha_ref: float = 23.6e-6) -> float:
    """Calculates the temperature-dependent density of 7075-T6 aluminum.
    Uses a first-order volumetric thermal expansion model: rho = rho_ref / (1 + 3 * alpha * dT)

    Parameters:
    - temp_c: Target temperature in Kelvin (valid range: -123.15 to 373.15).
    - rho_ref: Reference density at 20°C in g/cm³ (default 2.81).
    - alpha_ref: Linear CTE at 20°C in 1/K (default 23.6e-6).

    Returns:
    - Density in g/cm³ at the target temperature.
    """
    temp_c = temp_k + gv.KELVIN_TO_CELCIUS
    T_ref = 20.0  # Reference temperature in °C
    dT = temp_c - T_ref

    # Volumetric change approximation
    rho_t = rho_ref / (1.0 + 3.0 * alpha_ref * dT)
    return rho_t