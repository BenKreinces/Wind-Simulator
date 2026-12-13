import numpy as np


def createCylinderMask(Xp, Yp, xc, yc, R): #pressure center
    solidP = (Xp - xc)**2 + (Yp - yc)**2 <= R**2
    return solidP

def createVelocityMasks(solidP):

    Ny, Nx = solidP.shape

    solidU = np.zeros((Ny, Nx + 1), dtype=bool)
    solidV = np.zeros((Ny + 1, Nx), dtype=bool)

    solidU[:, 1:-1] = (solidP[:, :-1] | solidP[:, 1:])

    solidV[1:-1, :] = (solidP[:-1, :] | solidP[1:, :])

    solidU[:, 0] = solidP[:, 0]
    solidU[:, -1] = solidP[:, -1]
    solidV[0, :] = solidP[0, :]
    solidV[-1, :] = solidP[-1, :]

    return solidU, solidV