import numpy as np
import matplotlib.pyplot as plt

from grid import createGrid, initializeFields
from fluxes import divergence
from pressure import solvePressure, correctVelocity

Lx = 4.0
Ly = 2.0

Nx = 40
Ny = 20

rho = 1.225
dt = 0.01

dx, dy, Xp, Yp, Xu, Yu, Xv, Yv = createGrid(
    Lx, Ly, Nx, Ny
)

p, u, v = initializeFields(Nx, Ny)

# Uniform horizontal flow
u[:] = 1.0

# Introduce a disturbance
u[Ny // 2, Nx // 2] = 2.0

divBefore = divergence(u, v, dx, dy)

# Solve pressure equation
p = solvePressure(
    p, u, v, dx, dy, rho, dt,
    iterations=2000
)

# Correct velocities
u, v = correctVelocity(
    u, v, p, dx, dy, rho, dt
)

divAfter = divergence(u, v, dx, dy)

print("Maximum divergence before:",
      np.max(np.abs(divBefore)))

print("Maximum divergence after:",
      np.max(np.abs(divAfter)))

print("RMS divergence before:",
      np.sqrt(np.mean(divBefore**2)))

print("RMS divergence after:",
      np.sqrt(np.mean(divAfter**2)))

# Plot divergence before and after
limit = np.max(np.abs(divBefore))

plt.figure()
plt.contourf(Xp, Yp, divBefore,
             levels=np.linspace(-limit, limit, 51),
             cmap="RdBu_r")
plt.colorbar()
plt.title("Divergence before correction")
plt.axis("equal")

plt.figure()
plt.contourf(Xp, Yp, divAfter,
             levels=np.linspace(-limit, limit, 51),
             cmap="RdBu_r")
plt.colorbar()
plt.title("Divergence after correction")
plt.axis("equal")

plt.figure()
plt.contourf(Xp, Yp, p, levels=50)
plt.colorbar(label="Pressure (Pa)")
plt.title("Pressure field")
plt.axis("equal")

plt.show()