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
nx, ny = 24, 24    # Increased mesh density for smoother gradient plots

x = np.linspace(0, Lx, nx + 1)
y = np.linspace(0, Ly, ny + 1)
X, Y = np.meshgrid(x, y)
nodes = np.vstack([X.ravel(), Y.ravel()]).T
num_nodes = len(nodes)
num_dof = 2 * num_nodes

# Generate CST Triangles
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

# Plane Stress Elastic Matrix
D = (E / (1 - nu**2)) * np.array([
    [1,  nu, 0],
    [nu, 1,  0],
    [0,  0,  (1 - nu) / 2]
])

# =============================================================================
# 2. MATRIX ASSEMBLY & BOUNDARY CONDITIONS
# =============================================================================
I, J, V_K, V_M = [], [], [], []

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
    
    Ke = B.T @ D @ B * Area * thickness
    Me = (rho * thickness * Area / 3) * np.eye(6)  # Lumped mass
    
    for r in range(6):
        for c_idx in range(6):
            I.append(dofs[r]); J.append(dofs[c_idx])
            V_K.append(Ke[r, c_idx]); V_M.append(Me[r, c_idx])

K_global = sp.coo_matrix((V_K, (I, J)), shape=(num_dof, num_dof)).tocsr()
M_global = sp.coo_matrix((V_M, (I, J)), shape=(num_dof, num_dof)).tocsr()

# Boundary Conditions: Fully clamped/fixed perimeter
fixed_dofs = []
for node_idx, (x_c, y_c) in enumerate(nodes):
    if x_c == 0 or x_c == Lx or y_c == 0 or y_c == Ly:
        fixed_dofs.extend([2 * node_idx, 2 * node_idx + 1])
fixed_dofs = np.array(fixed_dofs)
free_dofs = np.delete(np.arange(num_dof), fixed_dofs)

# =============================================================================
# 3. TRANSIENT SOLUTION LOGIC WITH PEAK MAGNITUDE TRACKING
# =============================================================================
v0 = np.zeros(num_dof)
for node_idx, (x_c, y_c) in enumerate(nodes):
    # Centered rectangular impact zone
    if 0.4 <= x_c <= 0.6 and 0.4 <= y_c <= 0.6:
        v0[2 * node_idx + 1] = -100.0  # -100 m/s vertical velocity

M_free = M_global[np.ix_(free_dofs, free_dofs)].tocsc()
K_free = K_global[np.ix_(free_dofs, free_dofs)].tocsc()
M_inv = inv(M_free)

dt = 1e-6          # Explicit step resolution
total_steps = 250  # Capture the first primary wave propagation cycle

u_free = np.zeros(len(free_dofs))
v_free = v0[free_dofs]
a_free = -M_inv @ (K_free @ u_free)
u_prev_free = u_free - dt * v_free + (dt**2 / 2) * a_free

# Array to store the absolute peak deformation magnitude recorded at each node
max_node_deform = np.zeros(num_nodes)

# Central Difference Explicit Integration Loop
for step in range(total_steps):
    a_free = -M_inv @ (K_free @ u_free)
    u_next_free = 2 * u_free - u_prev_free + (dt**2) * a_free
    
    # Expand free DOFs out to full structural space array
    u_full = np.zeros(num_dof)
    u_full[free_dofs] = u_free
    
    # Extract u and v displacements for every node at this specific microsecond
    u_x = u_full[0::2]
    u_y = u_full[1::2]
    
    # Compute absolute magnitude: sqrt(u_x^2 + u_y^2)
    current_magnitude = np.sqrt(u_x**2 + u_y**2)
    
    # Element-wise maximum retention filter
    max_node_deform = np.maximum(max_node_deform, current_magnitude)
    
    # Step forward
    u_prev_free = u_free.copy()
    u_free = u_next_free.copy()

# Map node maximum deformations to element values by averaging the 3 corner nodes
max_elem_deform = np.zeros(len(elements))
for idx, elem in enumerate(elements):
    max_elem_deform[idx] = np.mean(max_node_deform[elem]) * 1000.0  # Convert to mm

# =============================================================================
# 4. GENERATING THE 2D GRADIENT GRADIENT PLOT
# =============================================================================
plt.figure(figsize=(8, 7))

# Create continuous field fill mapping using matplotlib's tripcolor
tripcolor_plot = plt.tripcolor(
    nodes[:, 0], nodes[:, 1], elements, 
    facecolors=max_elem_deform, 
    cmap='viridis', 
    shading='flat'
)

# Overlap element mesh line frameworks faintly to display discretization boundaries
plt.triplot(nodes[:, 0], nodes[:, 1], elements, color='white', linewidth=0.2, alpha=0.3)

# Highlight boundaries and add descriptions
plt.title("2D Gradient Profile: Maximum Elastic Deformation (mm)\nInstantaneous Impact Shockwave Distribution Field", fontsize=11, fontweight='bold', pad=15)
plt.xlabel("Plate Width X (m)", fontsize=10)
plt.ylabel("Plate Height Y (m)", fontsize=10)

# Configure colorbar indicator panel
cbar = plt.colorbar(tripcolor_plot, pad=0.04)
cbar.set_label("Max Displacement Magnitude (mm)", fontsize=10)

plt.axis('equal')
plt.xlim(0, Lx)
plt.ylim(0, Ly)
plt.tight_layout()
plt.show()