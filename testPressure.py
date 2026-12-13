import numpy as np
import matplotlib.pyplot as plt

from grid import createGrid, initializeFields
from geometry import createCylinderMask, createVelocityMasks
from boundary import applyBoundary, applyObstacleBoundary
from fluxes import divergence
from pressure import (
    buildPressureMatrix,
    solvePressure,
    correctVelocity
)


# Domain parameters
Lx = 4.0
Ly = 2.0

Nx = 80
Ny = 40


# Fluid parameters
rho = 1.225
U0 = 1.0
dt = 0.01


# Create grid
dx, dy, Xp, Yp, Xu, Yu, Xv, Yv = createGrid(
    Lx, Ly, Nx, Ny
)

p, u, v = initializeFields(Nx, Ny)


# Cylinder geometry
xc = 1.0
yc = 1.0
R = 0.25

solidP = createCylinderMask(Xp, Yp, xc, yc, R)
solidU, solidV = createVelocityMasks(solidP)

fluidP = ~solidP


# Initialize uniform flow
u[:, :] = U0
v[:, :] = 0.0

u, v = applyBoundary(u, v, U0)
u, v = applyObstacleBoundary(u, v, solidU, solidV)


# Divergence before pressure correction
divBefore = divergence(u, v, dx, dy)


# Build pressure matrix
A = buildPressureMatrix(Nx, Ny, dx, dy, solidP)


# Solve pressure equation
p = solvePressure(
    p, u, v, dx, dy, rho, dt, A, solidP
)


# Correct velocity
u, v = correctVelocity(
    u, v, p, dx, dy, rho, dt, solidU, solidV
)


# Divergence after pressure correction
divAfter = divergence(u, v, dx, dy)


# Diagnostics
print("Solid pressure cells:", np.sum(solidP))
print("Blocked u faces:", np.sum(solidU))
print("Blocked v faces:", np.sum(solidV))

print("\nMaximum divergence before:",
      np.max(np.abs(divBefore[fluidP])))

print("Maximum divergence after:",
      np.max(np.abs(divAfter[fluidP])))

print("\nMaximum blocked u velocity:",
      np.max(np.abs(u[solidU])))

print("Maximum blocked v velocity:",
      np.max(np.abs(v[solidV])))

print("\nRMS divergence before:",
      np.sqrt(np.mean(divBefore[fluidP]**2)))

print("RMS divergence after:",
      np.sqrt(np.mean(divAfter[fluidP]**2)))


# Mass conservation
massFlowIn = rho * np.sum(u[:, 0]) * dy
massFlowOut = rho * np.sum(u[:, -1]) * dy

print("\nInlet mass flow:", massFlowIn)
print("Outlet mass flow:", massFlowOut)
print("Mass flow imbalance:", massFlowIn - massFlowOut)


# Interpolate velocities to pressure cell centers
uCenter = (u[:, :-1] + u[:, 1:]) / 2
vCenter = (v[:-1, :] + v[1:, :]) / 2

velocityMagnitude = np.sqrt(uCenter**2 + vCenter**2)


# Mask solid cells for plotting
uPlot = np.ma.masked_where(solidP, uCenter)
vPlot = np.ma.masked_where(solidP, vCenter)

velocityPlot = np.ma.masked_where(
    solidP, velocityMagnitude
)

pPlot = np.ma.masked_where(solidP, p)

divBeforePlot = np.ma.masked_where(solidP, divBefore)
divAfterPlot = np.ma.masked_where(solidP, divAfter)


def drawObstacle():

    plt.contourf(
        Xp, Yp, solidP.astype(float),
        levels=[0.5, 1.5],
        colors=["black"]
    )

    plt.axis("equal")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.tight_layout()


# Plot 1: Velocity field
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, velocityPlot,
    levels=50, cmap="viridis"
)

plt.colorbar(label="Velocity magnitude (m/s)")

plt.streamplot(
    Xp, Yp, uPlot, vPlot,
    color="white", density=1.5
)

plt.title("Velocity after pressure projection")
drawObstacle()


# Plot 2: Pressure
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, pPlot,
    levels=50, cmap="RdBu_r"
)

plt.colorbar(label="Pressure (Pa)")
plt.title("Projection pressure field")
drawObstacle()


# Plot 3: Divergence before correction
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, divBeforePlot,
    levels=50, cmap="RdBu_r"
)

plt.colorbar(label="Divergence (1/s)")
plt.title("Divergence before pressure correction")
drawObstacle()


# Plot 4: Divergence after correction
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, divAfterPlot,
    levels=50, cmap="RdBu_r"
)

plt.colorbar(label="Divergence (1/s)")
plt.title("Divergence after pressure correction")
drawObstacle()


plt.show()