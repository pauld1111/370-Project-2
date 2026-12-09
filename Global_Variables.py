import numpy as np
import scipy.sparse as sp
import Global_Functions as gf
#Global variable document; table of contents
#  1: General Variables
#  2: Structural Variables
#       2a: Aluminum 6061-T6
#       2b: Aluminum 7075
#       2c: Pannel Specifications

#-----------------------------------------------------------------------------------------
# 1: General Variables
#-----------------------------------------------------------------------------------------
KELVIN_TO_CELCIUS = 273.15
temp_k = 10

#-----------------------------------------------------------------------------------------
# 2: Structural Variables
#-----------------------------------------------------------------------------------------

#2a: Aluminum 6061-T6
alpha_6061 = 23.6 * 10^(-6) #m/K
rho_6061 = lambda temp_k: gf.get_aluminum_density(temp_k, 2.81) #kg/m^3
v_6061 = 0.33


#2b: Aluminum 7075-T6
rho_7075 = lambda temp_k: gf.get_aluminum_density(temp_k, 2.81) #kg/m^3

#2c: Panel Specifications
depth = 0.005 #meters
length = 1 #meters
width = 1 #meters

print(rho_7075)
