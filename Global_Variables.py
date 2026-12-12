import numpy as np
import scipy.sparse as sp

# Global variable document; table of contents
#  1: General Variables
#  2: Structural Variables
#       2a: Aluminum 6061-T6
#       2b: Aluminum 7075-T6
#       2c: Panel Specifications

# -----------------------------------------------------------------------------------------
# 1: General Variables
# -----------------------------------------------------------------------------------------

CELSIUS_TO_KELVIN = 273.15
temp_k = 10.0

# -----------------------------------------------------------------------------------------
# 2: Structural Variables
# -----------------------------------------------------------------------------------------

# 2a: Aluminum 6061-T6
alpha_6061 = 23.6e-6  # 1/K
rho_6061_ref = 2.70       # g/cm^3
nu_6061 = 0.33
e_6061 = 68.9e9 # pa
ys_6061 = 276e6 # pa

# 2b: Aluminum 7075-T6
alpha_7075 = 23.6e-6  # 1/K
rho_7075_ref = 2.81       # g/cm^3
nu_7075 = 0.33
e_7075 = 71.7e9 # pa
ys_7075 = 503e6 # pa

# peepee

# 2c: Panel Specifications
depth = 0.005  # meters
length = 0.01   # meters
width = 0.01    # meters

# 2d: Shield Specifications
s_depth = 0.001
s_length = 0.01
s_width = 0.01
