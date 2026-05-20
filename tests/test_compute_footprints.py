import numpy as np

from src.analyze.eeio_core.eeio import compute_footprints
from src.analyze.eeio_core.iot import IOTable


def test_simple_1D():
    """
    simple sanity test of compute_footprint(), against numpy-coded (rather than xarray-codded) footprints
    done using absolute-value formulations (orange background in the paper)
    AND  intensity formulations (blue background in the paper) - checking that everything is equal
    """
    iot = IOTable.from_random_with_homogeneous_prices(n_impact=4, n_industry=3, n_va_category=1, n_fd_category=2)

    # ========= Compute values with numpy, using intensity formulation ==========
    Z_phi = iot.Z_phi.values
    F_phi = iot.F_phi.values
    Z_eur = iot.Z_eur.values
    V = iot.V.values
    ET = iot.ET.values
    E = ET.T
    n = Z_phi.shape[0]

    X_phi = (Z_phi.sum(axis=1) + F_phi.sum(axis=1))[:, np.newaxis]
    X_eur = (Z_eur.sum(axis=0) + V.sum(axis=0))[:, np.newaxis]

    eTphi = ET / (X_phi.T)
    eeur = E / X_eur

    a = Z_phi / (X_phi.T)
    b = Z_eur / X_eur

    L = np.linalg.inv(np.eye(n) - a)
    G = np.linalg.inv(np.eye(n) - b)

    xpT = eTphi @ L
    xm = G @ eeur

    F_allcat = xpT[:, :, None] * F_phi[None, :, :]  # (impact, down_alloc, fd_category)
    P = xpT[:, :, None] * iot.Z_phi.values[None, :, :]  # (impact, down_alloc, buyer)
    V_allcat = xm[None, :, :] * V[:, :, None]  # (va_category, up_alloc, impact)
    M = xm[None, :, :] * iot.Z_eur.values[:, :, None]  # (seller, up_alloc, impact)

    # ========== Compute values with numpy, using absolute-value formulation ===========
    # (A for absolute-value formulation, simpler to write that carrying all units)

    aA = Z_eur / X_eur.T
    vA = V / X_eur.T

    bA = Z_phi / X_phi
    fA = F_phi / X_phi

    LA = np.linalg.inv(np.eye(n) - aA)
    GA = np.linalg.inv(np.eye(n) - bA)

    F_allcatA = (E.T @ GA)[:, :, None] * fA[None, :, :]  # (impact, down_alloc, fd_category)
    V_allcatA = vA[:, :, None] * (LA @ E)[None, :, :]  # (va_category, up_alloc, impact)
    xpTA = (F_allcatA / F_phi[None, :, :])[:, :, 0]  # (impact, down_alloc)
    xmA = (V_allcatA / V[:, :, None])[0, :, :]  # (up_alloc, impact)
    PA = (E.T @ GA)[:, :, None] * bA[None, :, :]  # (impact, down_alloc, buyer)
    MA = aA[:, :, None] * (LA @ E)[None, :, :]  # (seller, up_alloc, impact)

    # ========= Now check everything is equal ============
    for use_inverse in [False, True]:
        footprints = compute_footprints(iot, use_inverse=use_inverse)
        # downstream alloc
        assert (np.isclose(xpT, footprints.x_p.values)).all()
        assert (np.isclose(xpT, xpTA)).all()
        assert (np.isclose(F_allcat, footprints.F.values)).all()
        assert (np.isclose(F_allcat, F_allcatA)).all()
        assert (np.isclose(P, footprints.P.values)).all()
        assert (np.isclose(P, PA)).all()
        # upstream alloc
        assert (np.isclose(xm.T, footprints.x_m.values.T)).all()
        assert (np.isclose(xm, xmA)).all()
        assert (np.isclose(V_allcat, footprints.V.values)).all()
        assert (np.isclose(V_allcat, V_allcatA)).all()
        assert (np.isclose(M, footprints.M.values)).all()
        assert (np.isclose(M, MA)).all()

    # OLD - keep a copy if we put back up_direct dim
    # assert (np.isclose(xpT, footprints.x_p.sum(dim='up_direct').values)).all()
    # assert (np.isclose(F_allcat, footprints.F.sum(dim='up_direct').values)).all()
    # assert (np.isclose(P, footprints.P.sum(dim='up_direct').values)).all()
    # ---
    # assert (np.isclose(xm.T, footprints.x_m.sum(dim='down_direct').values.T)).all()
    # assert (np.isclose(V_allcat, footprints.V.sum(dim='down_direct').values)).all()
    # assert (np.isclose(M, footprints.M.sum(dim='down_direct').values)).all()