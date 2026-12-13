import numpy as np


def applyBoundary(u, v, U0, predictor=False):

    # Prescribed inlet velocity
    u[:, 0] = U0

    if predictor:
        u[:, -1] = u[:, -2]

    # no flow top and bottom walls
    v[0, :] = 0
    v[-1, :] = 0

    return u, v

def createGhostCells(u, v):

    # Add ghost rows above and below u
    uGhost = np.pad(u,((1, 1), (0, 0)),mode="edge")

    # Add ghost columns to the left and right of v
    vGhost = np.pad(v,((0, 0), (1, 1)), mode="edge")
    uGhost[0, :] = u[0, :]
    uGhost[-1, :] = u[-1, :]
    vGhost[:, 0] = -v[:, 0]
    vGhost[:, -1] = v[:, -1]

    return uGhost, vGhost