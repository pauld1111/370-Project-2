import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import inv

# =============================================================================
# 1. SETUP GEOMETRY, MATERIAL & INITIAL MESH DEFINITIONS
# =============================================================================
E = 210e9          # Young's Modulus (Pa)
nu = 0.3           # Poisson's ratio
rho = 7850         # Density (kg/m^3)
thickness = 0.01    # Plate thickness (m)
Lx, Ly = 1.0, 1.0  # Spatial dimensions
nx, ny = 24, 24    # Mesh density

x = np.linspace(0, Lx, nx + 1)
y = np.linspace(0, Ly, ny + 1)
X, Y = np.meshgrid(x, y)
nodes = np.vstack([X.ravel(), Y.ravel()]).T
num_nodes = len(nodes)
num_dof = 2 * num_nodes

elements = []
for j in range(ny):
    for i in range(nx):
        n0 = j * (nx + 1) + i
        n1 = n0 + 1
        n2 = (j + 1) * (nx + 1) + i
        n3 = n2 + 1
        elements.append([n0, n1, n2])
        elements.append([n1, n3, n2])
elements = np.array(elements)
num_elements = len(elements)

# Plane Stress Elastic Matrix
D = (E / (1 - nu**2)) * np.array([
    [1,  nu, 0],
    [nu, 1,  0],
    [0,  0,  (1 - nu) / 2]
])

# =============================================================================
# 2. MATRIX ASSEMBLY & B-MATRIX PRE-CALCULATION
# =============================================================================
I, J, V_K, V_M = [], [], [], []
B_matrices = [] # Pre-store element shape function derivatives for fast stress calculations

for elem in elements:
    dofs = []
    for node in elem:
        dofs.extend([2 * node, 2 * node + 1])
    
    node_coords = nodes[elem]
    A_mat = np.vstack([np.ones(3), node_coords.T])
    Area = 0.5 * np.linalg.det(A_mat)
    
    b = [node_coords[1,1] - node_coords[2,1], node_coords[2,1] - node_coords[0,1], node_coords[0,1] - node_coords[1,1]]
    c = [node_coords[2,0] - node_coords[1,0], node_coords[0,0] - node_coords[2,0], node_coords[1,0] - node_coords[0,0]]
    
    B = (1.0 / (2.0 * Area)) * np.array([
        [b[0], 0,    b[1], 0,    b[2], 0],
        [0,    c[0], 0,    c[1], 0,    c[2]],
        [c[0], b[0], c[1], b[1], c[2], b[2]]
    ])
    B_matrices.append(B)
    
    Ke = B.T @ D @ B * Area * thickness
    Me = (rho * thickness * Area / 3) * np.eye(6)
    
    for r in range(6):
        for c_idx in range(6):
            I.append(dofs[r]); J.append(dofs[c_idx])
            V_K.append(Ke[r, c_idx]); V_M.append(Me[r, c_idx])

K_global = sp.coo_matrix((V_K, (I, J)), shape=(num_dof, num_dof)).tocsr()
M_global = sp.coo_matrix((V_M, (I, J)), shape=(num_dof, num_dof)).tocsr()

# Boundary Conditions
fixed_dofs = []
for node_idx, (x_c, y_c) in enumerate(nodes):
    if x_c == 0 or x_c == Lx or y_c == 0 or y_c == Ly:
        fixed_dofs.extend([2 * node_idx, 2 * node_idx + 1])
fixed_dofs = np.array(fixed_dofs)
free_dofs = np.delete(np.arange(num_dof), fixed_dofs)

# =============================================================================
# 3. INITIAL CONDITIONS & EXPLICIT SOLVER WITH STRESS TRACKING
# =============================================================================
v0 = np.zeros(num_dof)
for node_idx, (x_c, y_c) in enumerate(nodes):
    if 0.4 <= x_c <= 0.6 and 0.4 <= y_c <= 0.6:
        v0[2 * node_idx + 1] = -100.0 # Instantaneous impact velocity

M_free = M_global[np.ix_(free_dofs, free_dofs)].tocsc()
K_free = K_global[np.ix_(free_dofs, free_dofs)].tocsc()
M_inv = inv(M_free)

dt = 1e-6
total_steps = 250

u_free = np.zeros(len(free_dofs))
v_free = v0[free_dofs]
a_free = -M_inv @ (K_free @ u_free)
u_prev_free = u_free - dt * v_free + (dt**2 / 2) * a_free

# Arrays to keep track of maximum configurations over time
max_elem_deform = np.zeros(num_elements)
max_elem_stress = np.zeros(num_elements)

# Time Loop
for step in range(total_steps):
    a_free = -M_inv @ (K_free @ u_free)
    u_next_free = 2 * u_free - u_prev_free + (dt**2) * a_free
    
    u_full = np.zeros(num_dof)
    u_full[free_dofs] = u_free
    
    # Calculate deformation and stress per element at this time increment
    for e_idx, elem in enumerate(elements):
        # Element global DOF indexes
        dofs = [2*elem[0], 2*elem[0]+1, 2*elem[1], 2*elem[1]+1, 2*elem[2], 2*elem[2]+1]
        u_elem = u_full[dofs]
        
        # 1. Track displacement magnitude
        mag = np.mean(np.sqrt(u_full[0::2][elem]**2 + u_full[1::2][elem]**2))
        if mag > max_elem_deform[e_idx]:
            max_elem_deform[e_idx] = mag
            
        # 2. Track stress tensor components: sigma = D * B * u
        B = B_matrices[e_idx]
        sigma = D @ B @ u_elem
        sig_xx, sig_yy, tau_xy = sigma[0], sigma[1], sigma[2]
        
        # 3. Calculate Von Mises scalar stress
        von_mises = np.sqrt(sig_xx**2 + sig_yy**2 - sig_xx*sig_yy + 3*tau_xy**2)
        if von_mises > max_elem_stress[e_idx]:
            max_elem_stress[e_idx] = von_mises
            
    u_prev_free = u_free.copy()
    u_free = u_next_free.copy()

# Scaling units for clarity
max_elem_deform *= 1000.0  # Convert to mm
max_elem_stress /= 1e6     # Convert to MPa

# =============================================================================
# 4. SIDE-BY-SIDE SIDE COMPARISON PLOTTING
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))

# Plot 1: Maximum Displacement Gradient
plot_def = ax1.tripcolor(nodes[:, 0], nodes[:, 1], elements, facecolors=max_elem_deform, cmap='viridis', shading='flat')
ax1.triplot(nodes[:, 0], nodes[:, 1], elements, color='white', linewidth=0.2, alpha=0.3)
ax1.set_title("Maximum Displacement Magnitude", fontsize=11, fontweight='bold')
ax1.set_xlabel("Width X (m)")
ax1.set_ylabel("Height Y (m)")
ax1.axis('equal')
cbar1 = fig.colorbar(plot_def, ax=ax1, pad=0.04)
cbar1.set_label("Displacement (mm)")

# Plot 2: Maximum Von Mises Stress Gradient
plot_strs = ax2.tripcolor(nodes[:, 0], nodes[:, 1], elements, facecolors=max_elem_stress, cmap='magma', shading='flat')
ax2.triplot(nodes[:, 0], nodes[:, 1], elements, color='white', linewidth=0.2, alpha=0.3)
ax2.set_title("Maximum Von Mises Stress Distribution Field", fontsize=11, fontweight='bold')
ax2.set_xlabel("Width X (m)")
ax2.set_ylabel("Height Y (m)")
ax2.axis('equal')
cbar2 = fig.colorbar(plot_strs, ax=ax2, pad=0.04)
cbar2.set_label("Stress intensity (MPa)")

plt.suptitle("Instantaneous Impact Structural Performance Gradients", fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()
