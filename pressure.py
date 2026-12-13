import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import cg

from fluxes import divergence


def buildPressureMatrix(Nx, Ny, dx, dy, solidP=None):

    if solidP is None:
        solidP = np.zeros((Ny, Nx), dtype=bool)

    N = Nx * Ny
    A = lil_matrix((N, N))
    ax = 1 / dx**2
    ay = 1 / dy**2

    for j in range(Ny):
        for i in range(Nx):
            k = j * Nx + i
            # Skip solid pressure cells
            if solidP[j, i]:
                A[k, k] = 1.0
                continue
            diagonal = 0.0
            # West neighbor
            if i > 0 and not solidP[j, i - 1]:
                A[k, k - 1] = -ax
                diagonal += ax
            # East neighbor
            if i < Nx - 1:
                if not solidP[j, i + 1]:
                    A[k, k + 1] = -ax
                    diagonal += ax

            else:
                # Fixed zero pressure at outlet
                diagonal += 2 * ax

            # South neighbor
            if j > 0 and not solidP[j - 1, i]:
                A[k, k - Nx] = -ay
                diagonal += ay
            # North neighbor
            if j < Ny - 1 and not solidP[j + 1, i]:
                A[k, k + Nx] = -ay
                diagonal += ay
            A[k, k] = diagonal
    return A.tocsr()


def solvePressure(p, uStar, vStar, dx, dy, rho, dt, A, solidP=None, tolerance=0.0001, maxIterations=10000):

    rhs = -rho / dt * divergence(uStar, vStar, dx, dy)
    # No pressure equation inside solid cells
    if solidP is not None:
        rhs[solidP] = 0.0

    b = rhs.ravel()
    pVector, info = cg(
        A,
        b,
        x0=p.ravel(),
        rtol=0.0,
        atol=tolerance,
        maxiter=maxIterations
    )

    if info != 0:
        raise RuntimeError(
            f"CG pressure solver failed, info={info}"
        )

    return pVector.reshape(p.shape)


def correctVelocity(uStar, vStar, p, dx, dy, rho, dt, solidU=None, solidV=None):

    u = uStar.copy()
    v = vStar.copy()
    # Interior pressure gradients
    dpdx = (p[:, 1:] - p[:, :-1]) / dx
    dpdy = (p[1:, :] - p[:-1, :]) / dy
    # Prevent pressure correction across solid faces
    if solidU is not None:
        dpdx[solidU[:, 1:-1]] = 0.0
    if solidV is not None:
        dpdy[solidV[1:-1, :]] = 0.0

    # Correct interior velocities
    u[:, 1:-1] -= dt / rho * dpdx
    v[1:-1, :] -= dt / rho * dpdy

    # Correct outlet velocity
    dpdxOutlet = (0 - p[:, -1]) / (dx / 2)

    u[:, -1] -= dt / rho * dpdxOutlet

    if solidU is not None:
        u[solidU] = 0.0
    if solidV is not None:
        v[solidV] = 0.0

    return u, v