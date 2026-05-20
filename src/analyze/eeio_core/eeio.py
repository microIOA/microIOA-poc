from dataclasses import dataclass, asdict

import numpy as np
import xarray as xr

from src.analyze.mu_ioa.flatten import with_flattened_iot
from src.analyze.eeio_core.iot import IOTable


@dataclass
class FootprintResult:
    """
    Container.
    Holds footprint results.
    """
    #############################################
    #           FOOTPRINT SHAPES                #
    #############################################
    # <_direct> dimensions removed for now, we aggregate on them - can add back later

    # ======== DOWNSTREAM IMPUTATION ============
    # x^{\epsi\phi} intensity footprint
    x_p: xr.DataArray  # (impact, <up_direct>, down_alloc) (applies to all buyers, whether intermediate or FD)
    # F^{\epsi} absolute footprint:
    F: xr.DataArray  # (impact,<up_direct>, down_alloc, fd_category)
    # P absolute footprint:
    P: xr.DataArray  # (impact, <up_direct>, down_alloc, buyer)

    # ======== UPSTREAM IMPUTATION ============
    # x^{\epsi\euro} intensity footprint
    x_m: xr.DataArray | None  # (up_alloc, <down_direct>, impact) (applies to all sellers, whether intermediate or FD)
    # V^{\epsi} footprint:
    V: xr.DataArray | None  # (va_category, up_alloc, <down_direct>, impact)
    # M absolute footprint:
    M: xr.DataArray | None  # (seller, up_alloc, <down_direct>, impact)

    # ======== NUMERICAL VERIFICATION ============
    # e_residual_p: residuals from downstream intensity equation: (I-a)^T @ x_p - e
    e_residual_p: xr.DataArray | None = None  # (down_alloc, impact)
    # e_residual_m: residuals from upstream intensity equation: (I-b) @ x_m - e
    e_residual_m: xr.DataArray | None = None  # (impact, up_alloc)

    # Condition numbers for numerical stability assessment
    cond_I_minus_a: float | None = None  # Condition number of (I-a)
    cond_I_minus_b: float | None = None  # Condition number of (I-b)


@with_flattened_iot
def compute_footprints(iot: IOTable, use_inverse: bool=False) -> FootprintResult:
    """
    Compute environmental footprints using Leontief and Ghosh formulations.
    Handles all dimensions:
    - E can have more than 1 impact
    - FD and VA can have more than one category (and so do intermediates Z)
    - When calculating impacts, we may want to keep origin index (entity at which direct emissions are incurred)
      and destination index (entity to which emissions are allocated)
    This leads to 4D footprints (3D for intensity) if we sum no dimension.
    This functions sums no dimension.

    This function uses the INTENSITY-BASED formulations (blue background in Table 3 of the paper)

    REM: if data uses a multi-index, this can cause many pain points in combining/transposing etc.
    To make things more clear, if this is the case we work on the flattened data - then map back.
    decorator with_flattened_iot does that.

    # TODO: maybe re-add option to keep (some of?) the dimensions/groups on dims up_direct and down_direct ?
    """
    x_p, F, P, e_residual_p, cond_I_minus_a = None, None, None, None, None
    x_m, V, M, e_residual_m, cond_I_minus_b = None, None, None, None, None

    if iot.X_phi is not None:  # physical data undefined on aggregated EEIOTs
        X_phiT = iot.X_phi.rename({'seller': 'buyer'})

        # Coefficient matrices
        a = iot.Z_phi / X_phiT  # (physical) Leontief technical coefficients
        # direct intensities
        eT_phi = (iot.ET.rename({'entity': 'buyer'}) / X_phiT).rename({'buyer': 'up_direct'})  # (impacts, up_direct)

        x_p, e_residual_p, cond_I_minus_a = solve_leontief(a, eT_phi, use_inverse)

        # Downstream-allocated footprints
        F = x_p * iot.F_phi.rename({'seller': 'down_alloc'})
        P = x_p * iot.Z_phi.rename({'seller': 'down_alloc'})

    if iot.X_eur is not None:  # monetary undefined for internal alloc
        # Ghosh alloc coeffs
        b = iot.Z_eur / iot.X_eur  # (monetary) Ghosh allocation coefficients
        # direct intensities
        e_eur = (iot.ET.rename({'entity': 'seller'}) / iot.X_eur).transpose().rename({'seller': 'down_direct'})  # (down_direct, impact)

        x_m, e_residual_m, cond_I_minus_b = solve_ghosh(b, e_eur, use_inverse)

        V = iot.V.rename({'buyer': 'up_alloc'}) * x_m
        M = iot.Z_eur.rename({'buyer': 'up_alloc'}) * x_m
    
    return FootprintResult(
        x_p=x_p, F=F, P=P,
        x_m=x_m, V=V, M=M,
        e_residual_p=e_residual_p, cond_I_minus_a=cond_I_minus_a,
        e_residual_m=e_residual_m, cond_I_minus_b=cond_I_minus_b
    )


def solve_leontief(a, eT, use_inverse):
    I_minus_a = np.eye(a.shape[0]) - a

    if use_inverse:
        # Explicit inverse method
        # Rem: Careful with dims renaming! the 'up_direct' dim of L is NOT the dim aligned with up_direct output,
        # but the dim that WILL MULTIPLY with up_direct data (=e)
        L = np.linalg.inv(I_minus_a).rename({'buyer': 'down_alloc', 'seller': 'up_direct'})  # (seller, buyer)
        # downstream-allocated footprints
        x_p = eT * L
        # Temporarilly give up the possibility of keeping up_direct dim...
        # with system solve approach this is too much of a pain for now.
        x_p = x_p.sum(dim='up_direct')
        e_residual_p = None
        cond_I_minus_a = np.linalg.cond(I_minus_a.values)
    else:
        # Solve linear system (I-a)^T x^p = e for each impact
        # x_p shape: (down_alloc,) - column vector
        # e shape: (up_direct,) - column vector

        # So far we aggregate on <up_direct> dim,
        # To relax, we could pass e = [diag(e_impact1) | diag(e_impact2) | ...]
        # where diag() allows distinguising origins. But let's keep this for later.

        rhs = eT.values.T  # (up_direct, impact)
        # lstsq solves: A @ x = b, where A = (I - a)^T (down_alloc, up_direct)
        # x will be (down_alloc, impacts)
        x_p_values, res_sum_sq = np.linalg.lstsq(I_minus_a.T, rhs, rcond=None)[:2]
        # Compute per-equation residuals: (I - a)^T @ x_p - rhs
        residual_matrix = I_minus_a.values.T @ x_p_values - rhs  # (up_direct, impact)

        x_p = xr.DataArray(
            x_p_values.T,  # (impact, down_alloc)
            dims=['impact', 'down_alloc'],
            coords={'impact': eT.impact.values, 'down_alloc': a.buyer.values}
        )
        e_residual_p = xr.DataArray(
            residual_matrix.T,  # (impact, up_direct)
            dims=['impact', 'up_direct'],
            coords={'impact': eT.impact.values, 'up_direct': a.buyer.values}
        )
        cond_I_minus_a = np.linalg.cond(I_minus_a)

    return x_p, e_residual_p, cond_I_minus_a


def solve_ghosh(b, e, use_inverse):
    I_minus_b = np.eye(b.shape[0]) - b

    if use_inverse:
        # Ghosh inverse, same remark with dims naming
        G = np.linalg.inv(I_minus_b).rename({'buyer': 'down_direct', 'seller': 'up_alloc'})
        # upstream-allocated footprints
        x_m = G.transpose() * e  # transpose is just for having the right order of labels
        # like x_m, sum on up_direct for now...
        x_m = x_m.sum(dim='down_direct')
        e_residual_m = None
        cond_I_minus_b = np.linalg.cond(I_minus_b.values)
    else:
        # solve (I-b) x^m = e for each impact
        # x_m shape: (up_alloc,) - column vector
        # e shape: (down_direct,) - column vector

        # So far we aggregate on <down_direct> dim. (can relax)

        rhs = e.values  # (down_direct, impact)
        x_m_values, res_sum_sq = np.linalg.lstsq(I_minus_b, rhs, rcond=None)[:2]
        # Compute per-equation residuals: (I-b) x_m - rhs
        residual_matrix = I_minus_b.values @ x_m_values - rhs  # (down_direct, impact)

        x_m = xr.DataArray(
            x_m_values,  # (up_alloc, impact)
            dims=['up_alloc', 'impact'],
            coords={'up_alloc': b.seller.values, 'impact': e.impact.values}
        )

        e_residual_m = xr.DataArray(
            residual_matrix,  # (up_alloc, impact)
            dims=['up_alloc', 'impact'],
            coords={'up_alloc': b.seller.values, 'impact': e.impact.values}
        )
        cond_I_minus_b = np.linalg.cond(I_minus_b)

    return x_m, e_residual_m, cond_I_minus_b


@with_flattened_iot
def compute_footprints_downstream_with_euro(iot: IOTable, use_inverse: bool = False) -> FootprintResult:
    """
    Method muIOA-€ in comparison Table.
    Uses monetary data ALSO to compute downstream (product) footprints.
    This methods allows separating the effect of price heterogeneity vs aggregation in EEIO
    (which uses monetary everywhere) when compared to muIOA
    """
    res = compute_footprints(iot)

    # now do again the downsteam computation, but imputing according to monetary units
    X_eurT = iot.X_eur.rename({'seller': 'buyer'})

    # Coefficient matrices
    a = iot.Z_eur / X_eurT  # (monetary) Leontief technical coefficients (unitless)
    # direct intensities
    eT_eur = (iot.ET.rename({'entity': 'buyer'}) / X_eurT).rename({'buyer': 'up_direct'})  # (impacts, up_direct)

    x_p, e_residual_p, cond_I_minus_a = solve_leontief(a, eT_eur, use_inverse)

    F = x_p * iot.F_eur.rename({'seller': 'down_alloc'})
    P = x_p * iot.Z_eur.rename({'seller': 'down_alloc'})

    # rename some fields in result
    res.x_p = x_p
    res.F = F
    res.P = P
    res.e_residual_p = e_residual_p
    res.cond_I_minus_a = cond_I_minus_a

    return res


def compute_simple_footprints(iot, downstream_monetary=False):
    """
    Compute footprints - in the simple case
    with only 1 environmental impact and 1 FD category

    <REMOVED>: also aggregate on origin: now compute_footprints() does it

    Returns a simplified FootprintResult with:
    - Single impact and FD categories squeezed out
    - Origin dimensions (up_direct, down_direct) aggregated (summed)

    downstream_monetary option if for the μIOA-€ comparison in paper.
    """
    compute_fn = compute_footprints if not downstream_monetary else compute_footprints_downstream_with_euro
    res = compute_fn(iot)

    # Squeeze all DataArrays, leave other fields as-is
    squeezed = {
        k: v.squeeze() if isinstance(v, xr.DataArray) else v
        for k, v in asdict(res).items()
    }
    return FootprintResult(**squeezed)

    # If we add back 'up_direct' and 'down_direct' dims:
    # return FootprintResult(
    #     # Physical results - aggregate origin (up_direct), keep allocation (down_alloc)
    #     x_p=res.x_p.sum(dim='up_direct').squeeze(),  # (down_alloc,)
    #     F=res.F.sum(dim='up_direct').squeeze(),  # (down_alloc,)
    #     P=res.P.sum(dim='up_direct').squeeze(),  # (down_alloc, buyer)
    #     # Monetary results - aggregate origin (down_direct), keep allocation (up_alloc)
    #     x_m=res.x_m.sum(dim='down_direct').squeeze(), # (up_alloc,)
    #     V=res.V.sum(dim='down_direct').squeeze(), # (va_category,up_alloc)
    #     M=res.M.sum(dim='down_direct').squeeze()  # (seller, up_alloc)
    # )
