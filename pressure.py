import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import cg

from fluxes import divergence


def buildPressureMatrix(Nx, Ny, dx, dy):
    
    N = Nx * Ny
    A = lil_matrix((N, N))
    ax = 1 / dx**2
    ay = 1 / dy**2

    for j in range(Ny):
        for i in range(Nx):
            k = j * Nx + i
            diagonal = 0.0

            # West neighbor
            if i > 0:
                A[k, k - 1] = -ax
                diagonal += ax
            # East neighbor
            if i < Nx - 1:
                A[k, k + 1] = -ax
                diagonal += ax
            else:
                # Fixed zero pressure at outlet face
                diagonal += 2 * ax
            # South neighbor
            if j > 0:
                A[k, k - Nx] = -ay
                diagonal += ay
            # North neighbor
            if j < Ny - 1:
                A[k, k + Nx] = -ay
                diagonal += ay

            # Central coefficient
            A[k, k] = diagonal
    return A.tocsr()


def solvePressure(p, uStar, vStar, dx, dy, rho, dt, A,
                  tolerance=0.0001, maxIterations=10000):

    # Right-hand side of negative Poisson equation
    rhs = -rho / dt * divergence(uStar, vStar, dx, dy)

    # Convert 2D field into 1D vector
    b = rhs.ravel()

    # Solve using Conjugate Gradient
    pVector, info = cg(
        A,
        b,
        x0=p.ravel(),
        rtol=0.0,
        atol=tolerance,
        maxiter=maxIterations
    )

    if info != 0:
        print(f"Warning: CG pressure solver failed, info={info}")

    # Convert pressure vector back to 2D field
    return pVector.reshape(p.shape)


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