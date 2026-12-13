import numpy as np
import matplotlib.pyplot as plt

from grid import createGrid, initializeFields
from fluxes import divergence
from boundary import applyBoundary
from solver import predictor
from pressure import solvePressure, correctVelocity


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
dt = 0.01
steps = 1000
t = 0.0


# Create computational grid
dx, dy, Xp, Yp, Xu, Yu, Xv, Yv = createGrid(
    Lx, Ly, Nx, Ny
)


# Initialize fluid fields
p, u, v = initializeFields(Nx, Ny)

u[:, :] = U0
v[:, :] = 0.0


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


# Time evolution
for i in range(steps):

    # Apply boundary conditions
    u, v = applyBoundary(u, v, U0)

    # Calculate intermediate velocities
    uStar, vStar = predictor(
        u, v, dx, dy, nu, dt
    )

    # Apply intermediate velocity boundary conditions
    uStar, vStar = applyBoundary(
        uStar, vStar, U0, predictor=True
    )

    # Divergence before pressure correction
    divBefore = divergence(uStar, vStar, dx, dy)

    # Solve pressure Poisson equation
    p = solvePressure(
        p, uStar, vStar, dx, dy, rho, dt
    )

    # Correct velocities using pressure gradient
    u, v = correctVelocity(
        uStar, vStar, p, dx, dy, rho, dt
    )

    # Reapply boundary conditions
    u, v = applyBoundary(u, v, U0)

    # Divergence after pressure correction
    divAfter = divergence(u, v, dx, dy)

    # Advance time
    t += dt

    # Store diagnostics
    timeHistory.append(t)

    divBeforeHistory.append(
        np.max(np.abs(divBefore))
    )

    divAfterHistory.append(
        np.max(np.abs(divAfter))
    )

    # Print diagnostics
    if i < 10 or (i + 1) % 100 == 0:

        print(
            f"Step: {i + 1}/{steps} | "
            f"Time: {t:.2f} s | "
            f"Before: {np.max(np.abs(divBefore)):.6e} | "
            f"After: {np.max(np.abs(divAfter)):.6e}"
        )


# Interpolate velocities to cell centers
uCenter = (u[:, :-1] + u[:, 1:]) / 2
vCenter = (v[:-1, :] + v[1:, :]) / 2

# Calculate velocity magnitude
velocityMagnitude = np.sqrt(uCenter**2 + vCenter**2)


# Final diagnostics
divFinal = divergence(u, v, dx, dy)

print("\nSimulation complete")
print("Maximum u:", np.max(u))
print("Minimum u:", np.min(u))
print("Maximum absolute v:", np.max(np.abs(v)))
print("Maximum absolute pressure:", np.max(np.abs(p)))
print("Maximum divergence:", np.max(np.abs(divFinal)))

print("Interior maximum divergence:",
      np.max(np.abs(divFinal[1:-1, 1:-1])))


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