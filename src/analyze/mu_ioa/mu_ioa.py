import os
import pickle

import pandas as pd
import xarray
from xarray import concat

from src.analyze.eeio_core.eeio import compute_simple_footprints
from src.analyze.eeio_core.iot import IOTable
from src.analyze.mu_ioa.display import display_muio_results
from src.analyze.mu_ioa.pi.pi import compute_Pi
from src.analyze.mu_ioa.pi.utils import check_consistent_Zphi_JK
from src.common.state import EconomyState


def calculate_impacts_muioa(
        data_dir: str,
        downstream_monetary: bool = False,
        partial_participation: bool = False
):

    state = EconomyState.load(os.path.join(data_dir, "state.pt"))
    all_scales, _, omega = state.forward()
    omega.apply_prices_scores(state.price_score_vars)
    omega.to_dense()

    # Compute Pi
    pi = compute_Pi(all_scales, state.op_costs_vars, omega.traded_products, partial_participation=partial_participation)

    # check that we get consistent marginal sums (physical) from Omega vs Pi
    check_consistent_Zphi_JK(omega.dense_phi, pi)

    iot = combine_omega_pi(omega, pi)  # do a few consistency checks on it compared to original data ?

    # Compute footprints
    footprints = compute_simple_footprints(iot, downstream_monetary=downstream_monetary)

    # Display and save results (only for main method - units not coded yet for μIOA-€)
    if not downstream_monetary:
        save_dir = 'results'
        display_muio_results(footprints, partial_participation)
        if not partial_participation:
            # save base muIOA table to reuse (aggregate) later in EEIO script
            with open(os.path.join(save_dir, 'iot_full.pkl'), 'wb') as f:
                pickle.dump(iot, f)

    return footprints


def combine_omega_pi(omega, pi):
    """
    Essentially does what paper 4.3 describes.
    """
    # Separate 'components'
    omega_phi_main = omega.dense_phi.drop_sel(K=['FINAL'])
    omega_phi_fd = omega.dense_phi.sel(K=['FINAL'])
    omega_eur_main = omega.dense_eur.drop_sel(K=['FINAL'])
    omega_eur_fd = omega.dense_eur.sel(K=['FINAL'])
    pi_main = pi.drop_sel(J=['VA_labor', 'CO2'])
    pi_va = pi.sel(J=['VA_labor'])
    pi_e = pi.sel(J=['CO2'])

    # compute also process allocation coeffs Gamma (Pi normalized on J,K ; deal with zeros)
    sum_jk = pi_main.sum(dim='L')
    zero_sum_mask = (sum_jk == 0.)
    if zero_sum_mask.any():
        inconsistent = abs(pi_main.where(zero_sum_mask)).max(dim='L') > 1e-12
        assert not inconsistent.any()
    gamma = pi_main / sum_jk.where(sum_jk != 0, 1)

    # muIOA main combination
    z_phi_ijkl_main = omega_phi_main * gamma
    z_eur_ijkl_main = omega_eur_main * gamma

    def to_rs(a):
        return a.stack(R=['I', 'J'], S=['K', 'L'])

    # Re-shape into R=(I,J) and S=(K,L)
    # 1 - Physical
    z_phi_rs = to_rs(z_phi_ijkl_main)
    f_phi_rs = to_rs(omega_phi_fd.expand_dims(L=['FD_']))  # (put additional dim to then easily concat)
    # 2 - Env
    e_rs = to_rs(pi_e.expand_dims(I=['E_']))
    # 3 - Monetary
    z_eur_rs = to_rs(z_eur_ijkl_main)
    f_eur_rs = to_rs(omega_eur_fd.expand_dims(L=['FD_']))
    v_rs = to_rs(pi_va.expand_dims(I=['VA_']))

    # Remaining part of VA (profits + taxes - subsidies)
    # are deduced by the difference (by entity, product): revenue by selling this product - costs for making it
    revenue = z_eur_rs.sum(dim='S') + f_eur_rs.sum(dim='S')
    costs = z_eur_rs.sum(dim='R') + v_rs.sum(dim='R')
    profit = revenue.rename({'I': 'K', 'J': 'L', 'R': 'S'}) - costs
    # =============================================
    #           REM about profit
    # =============================================
    # in practice we can have neg profit (or even neg VA) for some (entity, products), cf paper
    # in this case, we'd need to calculated grouped VA-side impacts
    # Check that this does not happen in this toy example:
    assert (profit.values >= 0.).all()

    # Expand profit along R so we can stack it with the rest of VA,
    profit_R_index = pd.MultiIndex.from_tuples([('VA_', 'VA_profit')], names=v_rs.indexes['R'].names)

    profit = profit.expand_dims(R=profit_R_index)
    profit = profit.assign_coords(xarray.Coordinates.from_pandas_multiindex(profit_R_index, 'R'))
              # .assign_coords(R=profit_R_index))  # (tell xarray this is a MultiIndex)

    # concatenate the profit row into the right place
    v_rs = concat([v_rs, profit], dim='R')

    # Prepare for removing 'ghost' rows and columns, which correspond to non-existing (entity, product) combinations
    X_phi = z_phi_rs.sum(dim='S') + f_phi_rs.sum(dim='S')
    active_R = abs(X_phi) > 1e-10
    active_S = active_R.rename({'R': 'S'})

    # put everything into an IOTable
    iot = IOTable(
        Z_phi=z_phi_rs.sel(R=active_R, S=active_S).rename({'R': 'seller', 'S': 'buyer'}),
        F_phi=f_phi_rs.sel(R=active_R).rename({'R': 'seller', 'S': 'fd_category'}),
        ET=e_rs.sel(S=active_S).rename({'R': 'impact', 'S': 'entity'}),
        Z_eur=z_eur_rs.sel(R=active_R, S=active_S).rename({'R': 'seller', 'S': 'buyer'}),
        F_eur=f_eur_rs.sel(R=active_R).rename({'R': 'seller', 'S': 'fd_category'}),
        V=v_rs.sel(S=active_S).rename({'R': 'va_category', 'S': 'buyer'})
    )

    return iot