import numpy as np

from boundary import createGhostCells


# Original generic diffusion function
def diffusion(q, dx, dy, nu):

    diff = np.zeros_like(q)

    d2qdx2 = (
        q[1:-1, 2:]
        - 2 * q[1:-1, 1:-1]
        + q[1:-1, :-2]
    ) / dx**2

    d2qdy2 = (
        q[2:, 1:-1]
        - 2 * q[1:-1, 1:-1]
        + q[:-2, 1:-1]
    ) / dy**2

    diff[1:-1, 1:-1] = nu * (d2qdx2 + d2qdy2)

    return diff


def diffusionU(u, uGhost, dx, dy, nu):

    diff = np.zeros_like(u)

    uP = uGhost[1:-1, 1:-1]
    uE = uGhost[1:-1, 2:]
    uW = uGhost[1:-1, :-2]
    uN = uGhost[2:, 1:-1]
    uS = uGhost[:-2, 1:-1]

    d2udx2 = (uE - 2 * uP + uW) / dx**2
    d2udy2 = (uN - 2 * uP + uS) / dy**2
    diff[:, 1:-1] = nu * (d2udx2 + d2udy2)

    return diff


def diffusionV(v, vGhost, dx, dy, nu):

    diff = np.zeros_like(v)

    vP = vGhost[1:-1, 1:-1]
    vE = vGhost[1:-1, 2:]
    vW = vGhost[1:-1, :-2]
    vN = vGhost[2:, 1:-1]
    vS = vGhost[:-2, 1:-1]

    d2vdx2 = (vE - 2 * vP + vW) / dx**2
    d2vdy2 = (vN - 2 * vP + vS) / dy**2

    diff[1:-1, :] = nu * (d2vdx2 + d2vdy2)

    return diff


def advectionU(u, v, uGhost, dx, dy):

    adv = np.zeros_like(u)

    # Neighboring horizontal velocities
    uP = uGhost[1:-1, 1:-1]
    uE = uGhost[1:-1, 2:]
    uW = uGhost[1:-1, :-2]
    uN = uGhost[2:, 1:-1]
    uS = uGhost[:-2, 1:-1]

    # Horizontal face velocities
    ue = (uP + uE) / 2
    uw = (uP + uW) / 2

    # Vertical face velocities
    vn = (v[1:, :-1] + v[1:, 1:]) / 2
    vs = (v[:-1, :-1] + v[:-1, 1:]) / 2

    uEast = np.where(ue >= 0, uP, uE)
    uWest = np.where(uw >= 0, uW, uP)

    uNorth = np.where(vn >= 0, uP, uN)
    uSouth = np.where(vs >= 0, uS, uP)

    Fe = ue * uEast
    Fw = uw * uWest

    Fn = vn * uNorth
    Fs = vs * uSouth

    adv[:, 1:-1] = ((Fe - Fw) / dx + (Fn - Fs) / dy)
    return adv


def advectionV(u, v, vGhost, dx, dy):

    adv = np.zeros_like(v)

    # Neighboring vertical velocities
    vP = vGhost[1:-1, 1:-1]
    vE = vGhost[1:-1, 2:]
    vW = vGhost[1:-1, :-2]
    vN = vGhost[2:, 1:-1]
    vS = vGhost[:-2, 1:-1]

    # Vertical face velocities
    vn = (vP + vN) / 2
    vs = (vP + vS) / 2

    # Horizontal face velocities
    ue = (u[1:, 1:] + u[:-1, 1:]) / 2
    uw = (u[1:, :-1] + u[:-1, :-1]) / 2

   
    vEast = np.where(ue >= 0, vP, vE)
    vWest = np.where(uw >= 0, vW, vP)
    vNorth = np.where(vn >= 0, vP, vN)
    vSouth = np.where(vs >= 0, vS, vP)

    #  vertical velocity for incoming flow
    vWest[:, 0] = np.where(uw[:, 0] >= 0, 0.0, vP[:, 0])

    # Momentum fluxes
    Fe = ue * vEast
    Fw = uw * vWest
    Fn = vn * vNorth
    Fs = vs * vSouth

    adv[1:-1, :] = ((Fe - Fw) / dx + (Fn - Fs) / dy)

    return adv