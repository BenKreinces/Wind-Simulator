import numpy as np

from boundary import createGhostCells

from momentum import diffusionU, diffusionV, advectionU, advectionV



def predictor(u, v, dx, dy, nu, dt):

    # Create temporary ghost cells
    uGhost, vGhost = createGhostCells(u, v)

    diffU = diffusionU(u, uGhost, dx, dy, nu)
    diffV = diffusionV(v, vGhost, dx, dy, nu)

    advU = advectionU(u, v, uGhost, dx, dy)
    advV = advectionV(u, v, vGhost, dx, dy)

    uStar = u + dt * (diffU - advU)
    vStar = v + dt * (diffV - advV)

    return uStar, vStar


def calculateTimeStep(u, v, dx, dy, nu, CFL=0.5, dtMax=0.1):

    uMax = np.max(np.abs(u))
    vMax = np.max(np.abs(v))
    advectionRate = uMax / dx + vMax / dy
    diffusionRate = 2 * nu * (1 / dx**2 + 1 / dy**2)

    totalRate = advectionRate + diffusionRate
    if totalRate == 0:
        return dtMax
    dt = CFL / totalRate

    return min(dt, dtMax)