import numpy as np

def diffusion(q, dx, dy, nu):
#q either u or v
    diff = np.zeros_like(q)
    d2qdx2 = (q[1:-1, 2:] - 2 * q[1:-1, 1:-1] + q[1:-1, :-2]) / dx**2
    d2qdy2 = (q[2:, 1:-1] - 2 * q[1:-1, 1:-1] + q[:-2, 1:-1]) / dy**2
    diff[1:-1, 1:-1] = nu * (d2qdx2 + d2qdy2)
    return diff

def advectionU(u, v, dx, dy):
    #u is vx and v is vy
    adv = np.zeros_like(u)

    # Neighboring horizontal velocity nodes
    uP = u[1:-1, 1:-1]
    uE = u[1:-1, 2:]
    uW = u[1:-1, :-2]
    uN = u[2:, 1:-1]
    uS = u[:-2, 1:-1]

    # Advecting velocities at faces
    ue = (uP + uE) / 2
    uw = (uP + uW) / 2

    vn = (v[2:-1, :-1] + v[2:-1, 1:]) / 2 #vNW + vNE / 2
    vs = (v[1:-2, :-1] + v[1:-2, 1:]) / 2 #vSW + vSE / 2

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

    # Net momentum flux per unit volume
    adv[1:-1, 1:-1] = (
        (Fe - Fw) / dx
        + (Fn - Fs) / dy
    )

    return adv