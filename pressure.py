import numpy as np
from fluxes import divergence


def solvePressure(p, uStar, vStar, dx, dy, rho, dt,
                  tolerance=0.0001, maxIterations=10000):

    rhs = rho / dt * divergence(uStar, vStar, dx, dy)

    p = p.copy()

    # Initialize neighboring cell coefficients
    aE = np.full_like(p, 1 / dx**2)
    aW = np.full_like(p, 1 / dx**2)
    aN = np.full_like(p, 1 / dy**2)
    aS = np.full_like(p, 1 / dy**2)

    # Zero pressure gradient boundaries
    aW[:, 0] = 0
    aS[0, :] = 0
    aN[-1, :] = 0

    # Outlet boundary
    aE[:, -1] = 0

    # Central cell coefficient
    aP = aE + aW + aN + aS

    # Fixed zero pressure at outlet face
    aP[:, -1] += 2 / dx**2

    error = np.inf
    iteration = 0

    while error > tolerance and iteration < maxIterations:

        pOld = p.copy()

        # Neighboring pressure contributions
        neighbors = np.zeros_like(p)

        # East
        neighbors[:, :-1] += aE[:, :-1] * pOld[:, 1:]

        # West
        neighbors[:, 1:] += aW[:, 1:] * pOld[:, :-1]

        # North
        neighbors[:-1, :] += aN[:-1, :] * pOld[1:, :]

        # South
        neighbors[1:, :] += aS[1:, :] * pOld[:-1, :]

        # Calculate Poisson equation residual
        residual = neighbors - aP * pOld - rhs

        # Check convergence using the residual
        error = np.max(np.abs(residual))

        if error <= tolerance:
            break

        # Jacobi pressure update
        p = (neighbors - rhs) / aP

        iteration += 1

    if error > tolerance:
        print("Warning: pressure solver did not converge")

    return p


def correctVelocity(uStar, vStar, p, dx, dy, rho, dt):

    u = uStar.copy()
    v = vStar.copy()

    # Interior pressure gradients
    dpdx = (p[:, 1:] - p[:, :-1]) / dx
    dpdy = (p[1:, :] - p[:-1, :]) / dy

    # Correct interior velocities
    u[:, 1:-1] -= dt / rho * dpdx
    v[1:-1, :] -= dt / rho * dpdy

    # Pressure gradient at outlet face
    dpdxOutlet = (0 - p[:, -1]) / (dx / 2)

    # Correct outlet velocity
    u[:, -1] -= dt / rho * dpdxOutlet

    return u, v