def applyBoundary(u, v, U0, predictor=False):
    # Inlet
    u[:, 0] = U0
    
    # Outlet: intermediate velocity only
    if predictor:
        u[:, -1] = u[:, -2]

    # Bottom and top: no penetration
    v[0, :] = 0
    v[-1, :] = 0

    return u, v