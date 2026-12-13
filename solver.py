import numpy as np

from boundary import (
    createGhostCells,
    applyObstacleBoundary
)

from momentum import (
    diffusionU,
    diffusionV,
    advectionU,
    advectionV
)


def predictor(u, v, dx, dy, nu, dt,
              solidU, solidV):

    # Create external ghost cells
    uGhost, vGhost = createGhostCells(u, v)

    # Calculate diffusion
    diffU = diffusionU(
        u, uGhost, dx, dy, nu, solidU
    )

    diffV = diffusionV(
        v, vGhost, dx, dy, nu, solidV
    )

    # Calculate advection
    advU = advectionU(
        u, v, uGhost, dx, dy, solidU
    )

    advV = advectionV(
        u, v, vGhost, dx, dy, solidV
    )

    # Calculate intermediate velocities
    uStar = u + dt * (diffU - advU)
    vStar = v + dt * (diffV - advV)

    # Enforce obstacle boundary
    uStar, vStar = applyObstacleBoundary(
        uStar, vStar, solidU, solidV
    )

    return uStar, vStar


def calculateTimeStep(u, v, dx, dy, nu,
                      CFL=0.5, dtMax=0.1):

    uMax = np.max(np.abs(u))
    vMax = np.max(np.abs(v))

    advectionRate = (
        uMax / dx + vMax / dy
    )

    # Conservative diffusion rate including
    # reflected no-slip boundary stencils
    diffusionRate = 4 * nu * (
        1 / dx**2 + 1 / dy**2
    )

    totalRate = advectionRate + diffusionRate

    if totalRate == 0:
        return dtMax

    dt = CFL / totalRate

    return min(dt, dtMax)