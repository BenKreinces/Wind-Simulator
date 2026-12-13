import numpy as np


def createGrid(Lx, Ly, Nx, Ny):
    dx = Lx / Nx
    dy = Ly / Ny

    xFaces = np.linspace(0, Lx, Nx + 1)
    yFaces = np.linspace(0, Ly, Ny + 1)
    xCenters = (xFaces[1:] + xFaces[:-1]) / 2
    yCenters = (yFaces[1:] + yFaces[:-1]) / 2

    #Pressure at center
    Xp, Yp = np.meshgrid(xCenters, yCenters)
    #Horizontal velocity at center of left and right faces
    Xu, Yu = np.meshgrid(xFaces, yCenters)
    #Vertical velocity at center of top and bottom faces
    Xv, Yv = np.meshgrid(xCenters, yFaces)

    return dx, dy, Xp, Yp, Xu, Yu, Xv, Yv


def initializeFields(Nx, Ny):
    p = np.zeros((Ny, Nx)) # Pressure
    u = np.zeros((Ny, Nx + 1)) # x velocity
    v = np.zeros((Ny + 1, Nx)) # y velocity

    return p, u, v