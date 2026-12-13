import numpy as np
from momentum import diffusion, advectionU, advectionV

def predictor(u, v, dx, dy, nu, dt): #Needed for pressure

    diffU = diffusion(u, dx, dy, nu)
    diffV = diffusion(v, dx, dy, nu)

    advU = advectionU(u, v, dx, dy)
    advV = advectionV(u, v, dx, dy)

    uStar = u + dt * (diffU - advU)
    vStar = v + dt * (diffV - advV)

    return uStar, vStar