import numpy as np
import matplotlib.pyplot as plt
import time

from grid import createGrid, initializeFields
from fluxes import divergence
from geometry import createCylinderMask, createVelocityMasks
from forces import calculateForces, calculateCoefficients
from boundary import applyBoundary, applyObstacleBoundary


from solver import predictor, calculateTimeStep

from pressure import buildPressureMatrix, solvePressure, correctVelocity



# Domain parameters
Lx = 4.0 #domain length
Ly = 2.0 #domain height
Nx = 160 #x grid cells
Ny = 80 #y grid cells

rho = 1.225 #fluid density
nu = 0.0005 #kinematic velocity

U0 = 1.0 #inlet velocity 

tEnd = 20.0 #sim duration
t = 0.0
step = 0 

obstacleEnabled = True # Obstacle parameters

xc = 1.0 #cylinder center x
yc = 1.0 #cylinder center y
R = 0.25 #Cylinder radius


# Create computational grid
dx, dy, Xp, Yp, Xu, Yu, Xv, Yv = createGrid(Lx, Ly, Nx, Ny)


# Initialize fluid fields
p, u, v = initializeFields(Nx, Ny)

u[:, :] = U0
v[:, :] = 0.0


# Create obstacle masks
if obstacleEnabled:
    solidP = createCylinderMask(Xp, Yp, xc, yc, R)

else:
    solidP = np.zeros((Ny, Nx), dtype=bool)

solidU, solidV = createVelocityMasks(solidP)
fluidP = ~solidP


u, v = applyBoundary(u, v, U0)

u, v = applyObstacleBoundary(u, v, solidU, solidV)


# Build pressure matrix once
matrixStart = time.perf_counter()

A = buildPressureMatrix(Nx, Ny, dx, dy, solidP)

matrixTime = time.perf_counter() - matrixStart


print("Pressure matrix shape:", A.shape)
print("Nonzero matrix entries:", A.nnz)
print("Fluid cells:", np.sum(fluidP))
print("Solid cells:", np.sum(solidP))
print(f"Matrix construction time: {matrixTime:.6f} s")


# Initial divergence
divInitial = divergence(u, v, dx, dy)

print("Initial maximum divergence:", np.max(np.abs(divInitial[fluidP])))


startTime = time.perf_counter()
pressureTime = 0.0


while t < tEnd:
    u, v = applyBoundary(u, v, U0)
    u, v = applyObstacleBoundary(u, v, solidU, solidV)

    # Adaptive time step
    dt = calculateTimeStep(u, v, dx, dy, nu)
    dt = min(dt, tEnd - t)

    uStar, vStar = predictor(u, v, dx, dy, nu, dt, solidU, solidV)

    uStar, vStar = applyBoundary(uStar, vStar, U0, predictor=True)

    # Prevent predictor flow through obstacle
    uStar, vStar = applyObstacleBoundary(uStar, vStar, solidU, solidV)

    pressureStart = time.perf_counter()

    p = solvePressure(p, uStar, vStar, dx, dy, rho, dt, A, solidP)

    pressureTime += (time.perf_counter() - pressureStart)

    u, v = correctVelocity(uStar, vStar, p, dx, dy, rho, dt, solidU, solidV)

    u, v = applyBoundary(u, v, U0)

    u, v = applyObstacleBoundary(u, v, solidU, solidV)

    t += dt
    step += 1

    # Periodic diagnostics
    if step % 100 == 0:
        div = divergence(u, v, dx, dy)
        maxDiv = np.max(np.abs(div[fluidP]))

        print(
            f"Step: {step} | "
            f"Time: {t:.4f} s | "
            f"dt: {dt:.6f} s | "
            f"Divergence: {maxDiv:.6e}"
        )

# Aerodynamic forces
if obstacleEnabled:
    (Fx, Fy, FxPressure, FyPressure, FxViscous, FyViscous ) = calculateForces(p, u, v, solidP, dx, dy, rho, nu)
    D = 2 * R
    Cd, Cl = calculateCoefficients(Fx, Fy, rho, U0, D)
    Re = U0 * D / nu
    print("\nAerodynamic results")
    print(f"Reynolds number: {Re:.4f}")
    print(f"Pressure drag: {FxPressure:.6f} N/m")
    print(f"Viscous drag: {FxViscous:.6f} N/m")
    print(f"Pressure lift: {FyPressure:.6f} N/m")
    print(f"Viscous lift: {FyViscous:.6f} N/m")
    print(f"Total drag: {Fx:.6f} N/m")
    print(f"Total lift: {Fy:.6f} N/m")
    print(f"Drag coefficient: {Cd:.6f}")
    print(f"Lift coefficient: {Cl:.6f}")

# Total simulation runtime
simulationTime = time.perf_counter() - startTime

# Interpolate velocities to cell centers
uCenter = (u[:, :-1] + u[:, 1:]) / 2
vCenter = (v[:-1, :] + v[1:, :]) / 2

velocityMagnitude = np.sqrt(uCenter**2 + vCenter**2)

divFinal = divergence(u, v, dx, dy)


# Final diagnostics
print("\nSimulation complete")

print("Total steps:", step)
print("Maximum fluid u:", np.max(u[~solidU]))
print("Minimum fluid u:", np.min(u[~solidU]))

print("Maximum absolute fluid v:",np.max(np.abs(v[~solidV])))

print("Maximum absolute fluid pressure:",np.max(np.abs(p[fluidP])))

print("Maximum fluid divergence:",np.max(np.abs(divFinal[fluidP])))

print("RMS fluid divergence:",np.sqrt(np.mean(divFinal[fluidP]**2)))


# Obstacle diagnostics
if obstacleEnabled:
    print("\nObstacle diagnostics")

    print("Maximum blocked u velocity:",
          np.max(np.abs(u[solidU])))

    print("Maximum blocked v velocity:",
          np.max(np.abs(v[solidV])))


# Mass conservation
massFlowIn = rho * np.sum(u[:, 0]) * dy
massFlowOut = rho * np.sum(u[:, -1]) * dy

print("\nMass conservation (unit depth)")

print(f"Inlet mass flow: {massFlowIn:.8f} kg/s")
print(f"Outlet mass flow: {massFlowOut:.8f} kg/s")

print(
    f"Mass flow imbalance: "
    f"{massFlowIn - massFlowOut:.6e} kg/s"
)


# Performance diagnostics
print("\nPerformance")

print(f"Grid resolution: {Nx} x {Ny}")
print(f"Matrix unknowns: {Nx * Ny}")
print(f"Fluid pressure unknowns: {np.sum(fluidP)}")

print(
    f"Matrix construction time: "
    f"{matrixTime:.6f} s"
)

print(f"Simulation runtime: {simulationTime:.6f} s")

print(
    f"Total pressure solver time: "
    f"{pressureTime:.6f} s"
)

print(
    f"Average time per step: "
    f"{simulationTime / step:.6f} s"
)

print(
    f"Average pressure solve: "
    f"{pressureTime / step:.6f} s"
)

print(
    f"Percentage of runtime spent solving pressure: "
    f"{100 * pressureTime / simulationTime:.2f}%"
)


# Mask solid cells for plotting
uPlot = np.ma.masked_where(solidP, uCenter)
vPlot = np.ma.masked_where(solidP, vCenter)

velocityPlot = np.ma.masked_where(
    solidP, velocityMagnitude
)

pPlot = np.ma.masked_where(solidP, p)

divInitialPlot = np.ma.masked_where(
    solidP, divInitial
)

divFinalPlot = np.ma.masked_where(
    solidP, divFinal
)


def drawObstacle():

    if obstacleEnabled:

        plt.contourf(
            Xp, Yp, solidP.astype(float),
            levels=[0.5, 1.5],
            colors=["black"]
        )

    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.axis("equal")
    plt.tight_layout()


# Plot 1: Velocity magnitude and streamlines
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, velocityPlot,
    levels=np.linspace(0, 2 * U0, 51),
    cmap="viridis",
    extend="max"
)

plt.colorbar(label="Velocity magnitude (m/s)")

plt.streamplot(
    Xp, Yp, uPlot, vPlot,
    color="white",
    density=1.5
)

plt.title(f"Velocity field at t = {t:.2f} s")
drawObstacle()
plt.savefig(f'plots/Velocity{Re:g}{Nx}{Ny}.png')

# Plot 2: Pressure field
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, pPlot,
    levels=50,
    cmap="RdBu_r"
)

plt.colorbar(label="Pressure (Pa)")
plt.title(f"Pressure field at t = {t:.2f} s")
drawObstacle()
plt.savefig(f'plots/Pressure{Re:g}{Nx}{Ny}.png')

# Plot 3: Initial divergence
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, divInitialPlot,
    levels=50,
    cmap="RdBu_r"
)

plt.colorbar(label="Divergence (1/s)")
plt.title("Initial velocity divergence")
drawObstacle()
plt.savefig(f'plots/InitialDivergence{Re:g}{Nx}{Ny}.png')

# Plot 4: Final divergence
plt.figure(figsize=(10, 5))

plt.contourf(
    Xp, Yp, divFinalPlot,
    levels=50,
    cmap="RdBu_r"
)

plt.colorbar(label="Divergence (1/s)")
plt.title(f"Velocity divergence at t = {t:.2f} s")
drawObstacle()
plt.savefig(f'plots/FinalDivergence{Re:g}{Nx}{Ny}.png')

plt.show()