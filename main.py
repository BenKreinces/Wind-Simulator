import numpy as np
import matplotlib.pyplot as plt
import time

from grid import createGrid, initializeFields
from fluxes import divergence
from boundary import applyBoundary
from solver import predictor, calculateTimeStep
from pressure import (
    buildPressureMatrix,
    solvePressure,
    correctVelocity
)


# Domain parameters
Lx = 4.0
Ly = 2.0

Nx = 20
Ny = 10


# Fluid parameters
rho = 1.225
nu = 1.5e-5

# Incoming wind velocity
U0 = 1.0


# Time parameters
tEnd = 10.0
t = 0.0
step = 0


# Create computational grid
dx, dy, Xp, Yp, Xu, Yu, Xv, Yv = createGrid(
    Lx, Ly, Nx, Ny
)


# Initialize fluid fields
p, u, v = initializeFields(Nx, Ny)

u[:, :] = U0
v[:, :] = 0.0


# Build pressure matrix once
matrixStart = time.perf_counter()

A = buildPressureMatrix(Nx, Ny, dx, dy)

matrixTime = time.perf_counter() - matrixStart

print("Pressure matrix shape:", A.shape)
print("Nonzero matrix entries:", A.nnz)
print(f"Matrix construction time: {matrixTime:.6f} s")


# Introduce velocity disturbance
u[Ny // 2, Nx // 2] = 2 * U0


# Initial divergence
divInitial = divergence(u, v, dx, dy)

print("Initial maximum divergence:",
      np.max(np.abs(divInitial)))


# Store simulation history
timeHistory = []
divBeforeHistory = []
divAfterHistory = []


# Timing
startTime = time.perf_counter()
pressureTime = 0.0

while t < tEnd:

    u, v = applyBoundary(u, v, U0)

    dt = calculateTimeStep(u, v, dx, dy, nu)

    # Prevent overshooting the final simulation time
    dt = min(dt, tEnd - t)

    uStar, vStar = predictor(u, v, dx, dy, nu, dt)

    uStar, vStar = applyBoundary(uStar, vStar, U0, predictor=True)

    p = solvePressure(p, uStar, vStar, dx, dy, rho, dt, A)

    u, v = correctVelocity(uStar, vStar, p, dx, dy, rho, dt)

    u, v = applyBoundary(u, v, U0)

    t += dt
    step += 1

    if step % 100 == 0:
        div = divergence(u, v, dx, dy)

        print(
            f"Step: {step} | "
            f"Time: {t:.4f} s | "
            f"dt: {dt:.6f} s | "
            f"Divergence: {np.max(np.abs(div)):.6e}"
        )


# Total simulation runtime
simulationTime = time.perf_counter() - startTime


# Interpolate velocities to cell centers
uCenter = (u[:, :-1] + u[:, 1:]) / 2
vCenter = (v[:-1, :] + v[1:, :]) / 2

# Calculate velocity magnitude
velocityMagnitude = np.sqrt(uCenter**2 + vCenter**2)


# Final divergence
divFinal = divergence(u, v, dx, dy)


# Final diagnostics
print("\nSimulation complete")

print("Maximum u:", np.max(u))
print("Minimum u:", np.min(u))
print("Maximum absolute v:", np.max(np.abs(v)))
print("Maximum absolute pressure:", np.max(np.abs(p)))
print("Maximum divergence:", np.max(np.abs(divFinal)))

print("Interior maximum divergence:",
      np.max(np.abs(divFinal[1:-1, 1:-1])))


# Mass flow diagnostics
massFlowIn = rho * np.sum(u[:, 0]) * dy
massFlowOut = rho * np.sum(u[:, -1]) * dy

print("\nMass conservation")
print(f"Inlet mass flow: {massFlowIn:.8f} kg/s")
print(f"Outlet mass flow: {massFlowOut:.8f} kg/s")
print(f"Mass flow imbalance: {massFlowIn - massFlowOut:.6e} kg/s")


# Performance diagnostics
print("\nPerformance")
print(f"Grid resolution: {Nx} x {Ny}")
print(f"Pressure unknowns: {Nx * Ny}")
print(f"Matrix construction time: {matrixTime:.6f} s")
print(f"Simulation runtime: {simulationTime:.6f} s")
print(f"Total pressure solver time: {pressureTime:.6f} s")
print(f"Average time per step: {simulationTime / steps:.6f} s")
print(f"Average pressure solve: {pressureTime / steps:.6f} s")

print(
    f"Percentage of runtime spent solving pressure: "
    f"{100 * pressureTime / simulationTime:.2f}%"
)


# Plot 1: Velocity magnitude and streamlines
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, velocityMagnitude,
    levels=np.linspace(0, 2 * U0, 51),
    cmap="viridis",
    extend="max"
)

plt.colorbar(label="Velocity magnitude (m/s)")

plt.streamplot(
    Xp, Yp, uCenter, vCenter,
    color="white",
    density=1
)

plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title(f"Velocity field at t = {t:.2f} s")
plt.axis("equal")
plt.tight_layout()


# Plot 2: Pressure field
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, p,
    levels=50,
    cmap="RdBu_r"
)

plt.colorbar(label="Pressure (Pa)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title(f"Pressure field at t = {t:.2f} s")
plt.axis("equal")
plt.tight_layout()


# Plot 3: Initial divergence
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, divInitial,
    levels=50,
    cmap="RdBu_r"
)

plt.colorbar(label="Divergence (1/s)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Initial velocity divergence")
plt.axis("equal")
plt.tight_layout()


# Plot 4: Final divergence
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, divFinal,
    levels=50,
    cmap="RdBu_r"
)

plt.colorbar(label="Divergence (1/s)")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title(f"Velocity divergence at t = {t:.2f} s")
plt.axis("equal")
plt.tight_layout()


# Plot 5: Divergence history
plt.figure(figsize=(10, 5))

plt.semilogy(
    timeHistory, divBeforeHistory,
    label="Before pressure correction"
)

plt.semilogy(
    timeHistory, divAfterHistory,
    label="After pressure correction"
)

plt.xlabel("Time (s)")
plt.ylabel("Maximum absolute divergence (1/s)")
plt.title("Mass conservation over time")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.show()