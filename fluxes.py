import numpy as np

def divergence(u, v, dx, dy):
    dudx = (u[:, 1:] - u[:, :-1]) / dx
    dvdy = (v[1:, :] - v[:-1, :]) / dy
    return dudx + dvdy