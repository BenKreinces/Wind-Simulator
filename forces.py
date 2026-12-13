import numpy as np


def calculateForces(p, u, v, solidP, dx, dy, rho, nu):
    mu = rho * nu
    Ny, Nx = solidP.shape
    # Interpolate velocities to cell centers
    uCenter = (u[:, :-1] + u[:, 1:]) / 2
    vCenter = (v[:-1, :] + v[1:, :]) / 2

    FxPressure = 0.0
    FyPressure = 0.0
    FxViscous = 0.0
    FyViscous = 0.0

    # Loop through solid cells
    for j, i in np.argwhere(solidP):

        # West face
        if i > 0 and not solidP[j, i - 1]:
            FxPressure += p[j, i - 1] * dy
            FyViscous += (mu * vCenter[j, i - 1] / (dx / 2) * dy)

        # East face
        if i < Nx - 1 and not solidP[j, i + 1]:
            FxPressure -= p[j, i + 1] * dy
            FyViscous += (mu * vCenter[j, i + 1]/ (dx / 2) * dy)

        # South face
        if j > 0 and not solidP[j - 1, i]:
            FyPressure += p[j - 1, i] * dx
            FxViscous += (mu * uCenter[j - 1, i]/ (dy / 2) * dx)

        # North face
        if j < Ny - 1 and not solidP[j + 1, i]:
            FyPressure -= p[j + 1, i] * dx
            FxViscous += (mu * uCenter[j + 1, i]/ (dy / 2) * dx)

    Fx = FxPressure + FxViscous
    Fy = FyPressure + FyViscous

    return (Fx, Fy,FxPressure, FyPressure,FxViscous, FyViscous)


def calculateCoefficients(Fx, Fy, rho, U0, D):
    referenceForce = 0.5 * rho * U0**2 * D
    Cd = Fx / referenceForce
    Cl = Fy / referenceForce
    return Cd, Cl