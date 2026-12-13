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

    Fe = ue * uEast
    Fw = uw * uWest
    Fn = vn * uNorth
    Fs = vs * uSouth

    adv[1:-1, 1:-1] = ((Fe - Fw) / dx + (Fn - Fs) / dy)

    return adv

def advectionV(u, v, dx, dy):
    # u is vx and v is vy
    adv = np.zeros_like(v)
    # Neighboring vertical velocity nodes
    vP = v[1:-1, 1:-1]
    vE = v[1:-1, 2:]
    vW = v[1:-1, :-2]
    vN = v[2:, 1:-1]
    vS = v[:-2, 1:-1]

    # Neighboring horizontal velocity nodes
    uNE = u[1:, 2:-1]
    uSE = u[:-1, 2:-1]
    uNW = u[1:, 1:-2]
    uSW = u[:-1, 1:-2]

    # Advecting velocities at faces
    vn = (vP + vN) / 2
    vs = (vP + vS) / 2
    ue = (uNE + uSE) / 2
    uw = (uNW + uSW) / 2

    vEast = np.where(ue >= 0, vP, vE)
    vWest = np.where(uw >= 0, vW, vP)
    vNorth = np.where(vn >= 0, vP, vN)
    vSouth = np.where(vs >= 0, vS, vP)

    Fe = ue * vEast
    Fw = uw * vWest
    Fn = vn * vNorth
    Fs = vs * vSouth

    adv[1:-1, 1:-1] = ((Fe - Fw) / dx + (Fn - Fs) / dy)

    return adv