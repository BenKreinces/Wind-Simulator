import numpy as np
import matplotlib.pyplot as plt
from grid import createGrid, initializeFields
from fluxes import divergence
from momentum import diffusion
# Domain parameters
Lx = 4.0
Ly = 2.0

Nx = 20
Ny = 10

# Fluid parameters
rho = 1.225
nu = 1.5e-5

# Incoming wind velocity
U = 1.0

# Create computational grid
dx, dy, Xp, Yp, Xu, Yu, Xv, Yv = createGrid(
    Lx, Ly, Nx, Ny
)

# Initialize fluid fields
p, u, v = initializeFields(Nx, Ny)

# Plot variable locations
plt.scatter(Xp, Yp, label="Pressure", s=15)
plt.scatter(Xu, Yu, label="u velocity", s=15)
plt.scatter(Xv, Yv, label="v velocity", s=15)

# Plot control volume boundaries
for x in np.linspace(0, Lx, Nx + 1):
    plt.axvline(x, color="gray", alpha=0.3)

for y in np.linspace(0, Ly, Ny + 1):
    plt.axhline(y, color="gray", alpha=0.3)

plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Staggered Computational Grid")
plt.axis("equal")
plt.legend()
plt.show()


# Initialize uniform horizontal flow
u[:, :] = U
v[:, :] = 0

u[5, 10] = 2 * U

div = divergence(u, v, dx, dy)

plt.figure()
plt.imshow(
    div,
    origin="lower",
    extent=[0, Lx, 0, Ly],
    cmap="RdBu_r"
)
plt.colorbar(label="Velocity divergence (1/s)")
plt.title("Conservation of Mass Error")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.show()

diffU = diffusion(u, dx, dy, nu)
diffV = diffusion(v, dx, dy, nu)
