import numpy as np


# Original generic diffusion function
# Retained for test.py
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


def diffusionU(u, uGhost, dx, dy, nu, solidU):

    diff = np.zeros_like(u)

    uP = uGhost[1:-1, 1:-1]
    uE = uGhost[1:-1, 2:]
    uW = uGhost[1:-1, :-2]
    uN = uGhost[2:, 1:-1]
    uS = uGhost[:-2, 1:-1]

    # Pad obstacle mask to match ghost array
    mask = np.pad(
        solidU,
        ((1, 1), (0, 0)),
        mode="constant",
        constant_values=False
    )

    # Tangential no-slip boundary approximation
    uN = np.where(
        mask[2:, 1:-1], -uP, uN
    )

    uS = np.where(
        mask[:-2, 1:-1], -uP, uS
    )

    # Diffusion in x and y
    d2udx2 = (
        uE - 2 * uP + uW
    ) / dx**2

    d2udy2 = (
        uN - 2 * uP + uS
    ) / dy**2

    diff[:, 1:-1] = nu * (
        d2udx2 + d2udy2
    )

    # Do not evolve solid velocities
    diff[solidU] = 0.0

    return diff


def diffusionV(v, vGhost, dx, dy, nu, solidV):

    diff = np.zeros_like(v)

    vP = vGhost[1:-1, 1:-1]
    vE = vGhost[1:-1, 2:]
    vW = vGhost[1:-1, :-2]
    vN = vGhost[2:, 1:-1]
    vS = vGhost[:-2, 1:-1]

    # Pad obstacle mask to match ghost array
    mask = np.pad(
        solidV,
        ((0, 0), (1, 1)),
        mode="constant",
        constant_values=False
    )

    # Tangential no-slip boundary approximation
    vE = np.where(
        mask[1:-1, 2:], -vP, vE
    )

    vW = np.where(
        mask[1:-1, :-2], -vP, vW
    )

    # Diffusion in x and y
    d2vdx2 = (
        vE - 2 * vP + vW
    ) / dx**2

    d2vdy2 = (
        vN - 2 * vP + vS
    ) / dy**2

    diff[1:-1, :] = nu * (
        d2vdx2 + d2vdy2
    )

    # Do not evolve solid velocities
    diff[solidV] = 0.0

    return diff


def advectionU(u, v, uGhost, dx, dy, solidU):

    adv = np.zeros_like(u)

    # Neighboring horizontal velocities
    uP = uGhost[1:-1, 1:-1]
    uE = uGhost[1:-1, 2:]
    uW = uGhost[1:-1, :-2]
    uN = uGhost[2:, 1:-1]
    uS = uGhost[:-2, 1:-1]

    # Horizontal transporting velocities
    ue = (uP + uE) / 2
    uw = (uP + uW) / 2

    # Vertical transporting velocities
    vn = (v[1:, :-1] + v[1:, 1:]) / 2
    vs = (v[:-1, :-1] + v[:-1, 1:]) / 2

    # Upwind transported velocities
    uEast = np.where(ue >= 0, uP, uE)
    uWest = np.where(uw >= 0, uW, uP)

    uNorth = np.where(vn >= 0, uP, uN)
    uSouth = np.where(vs >= 0, uS, uP)

    # Momentum fluxes
    Fe = ue * uEast
    Fw = uw * uWest

    Fn = vn * uNorth
    Fs = vs * uSouth

    adv[:, 1:-1] = (
        (Fe - Fw) / dx
        + (Fn - Fs) / dy
    )

    # Do not evolve solid velocities
    adv[solidU] = 0.0

    return adv


def advectionV(u, v, vGhost, dx, dy, solidV):

    adv = np.zeros_like(v)

    # Neighboring vertical velocities
    vP = vGhost[1:-1, 1:-1]
    vE = vGhost[1:-1, 2:]
    vW = vGhost[1:-1, :-2]
    vN = vGhost[2:, 1:-1]
    vS = vGhost[:-2, 1:-1]

    # Vertical transporting velocities
    vn = (vP + vN) / 2
    vs = (vP + vS) / 2

    # Horizontal transporting velocities
    ue = (u[1:, 1:] + u[:-1, 1:]) / 2
    uw = (u[1:, :-1] + u[:-1, :-1]) / 2

    # Upwind transported velocities
    vEast = np.where(ue >= 0, vP, vE)
    vWest = np.where(uw >= 0, vW, vP)

    vNorth = np.where(vn >= 0, vP, vN)
    vSouth = np.where(vs >= 0, vS, vP)

    # Prescribed vertical velocity at inlet
    vWest[:, 0] = np.where(
        uw[:, 0] >= 0, 0.0, vP[:, 0]
    )

    # Momentum fluxes
    Fe = ue * vEast
    Fw = uw * vWest

    Fn = vn * vNorth
    Fs = vs * vSouth

    adv[1:-1, :] = (
        (Fe - Fw) / dx
        + (Fn - Fs) / dy
    )

    # Do not evolve solid velocities
    adv[solidV] = 0.0

    return adv