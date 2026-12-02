import numpy as np
import matplotlib.pyplot as plt

from grid import createGrid, initializeFields
from momentum import diffusion

Lx = 4.0
Ly = 2.0

Nx = 100
Ny = 50

nu = 0.01
dt = 0.01
steps = 1000

dx, dy, Xp, Yp, Xu, Yu, Xv, Yv = createGrid(
    Lx, Ly, Nx, Ny
)

p, u, v = initializeFields(Nx, Ny)

# Initial Gaussian velocity distribution
u = np.exp(
    -((Xu - Lx/2)**2 + (Yu - Ly/2)**2) / 0.02
)

plt.figure()
plt.contourf(Xu, Yu, u, levels=50, vmin=0, vmax=1)
plt.colorbar(label="Velocity (m/s)")
plt.title("Initial velocity distribution")
plt.axis("equal")

# Time evolution
for i in range(steps):

    u += dt * diffusion(u, dx, dy, nu)

plt.figure()
plt.contourf(Xu, Yu, u, levels=np.linspace(0, 1, 51))
plt.colorbar(label="Velocity (m/s)")
plt.title(f"Velocity after {steps * dt:.1f} seconds")
plt.axis("equal")

plt.show()