import numpy as np
import xarray as xr

from data.core_data import ENTITIES
from src.analyze.eeio_core.eeio import compute_footprints
from src.analyze.eeio_core.iot import IOTable, np_to_xr_iot
from src.analyze.mu_ioa.pi.s import build_Sk
from src.analyze.mu_ioa.pi.theta import build_Theta
from src.analyze.mu_ioa.pi.utils import build_Pk_set


def compute_Pi(all_scales, op_costs_vars, traded_products, partial_participation):
    """
    Naive, unoptimized implem: sufficient for this simple example
    """

    # Pre-allocate Pi. Dims are:
    # j: all products + labor + profits + environment
    # k: all entities
    # l: all products
    labels_j = traded_products + ['VA_labor'] + ['CO2']  # 'VA_profit' will be calculated afterwards, from balances
    labels_k = ENTITIES
    labels_l = traded_products
    shape = (len(labels_j), len(labels_k), len(labels_l))

    Pi = xr.DataArray(
        np.zeros(shape),
        dims=['J', 'K', 'L'],
        coords={
            'J': labels_j,
            'K': labels_k,
            'L': labels_l
        }
    )

    # loop on entities and fill Pi[:, k, :]
    for k in ENTITIES:
        Zktot_in_out = get_or_estimate_entity_alloc(k, all_scales, op_costs_vars, partial_participation)

        for (j_, l_), value in Zktot_in_out.to_series().items():
            if value == 0:
                continue
            j = j_.strip('in,')
            if j == 'op_costs':
                j = 'VA_labor'

            Pi.loc[{'J': j, 'K': k, 'L': l_.strip(',out')}] = value

    return Pi



def get_or_estimate_entity_alloc(entity: str, all_scales, op_costs_vars, partial_participation):
    """
    Compute Pi[:, k, :] for entity k (denoted with str name).

    partial_participation=True is used to compute the model muIOA-partial (described in paper),
    where entity ManuCo_Basic does not declare its internal process.
    => we estimate its Thetak_tilde at ENTITY-level (here we just take the same as similar entity=ManuCo_Advanced),
    in a real implementation we could estimate it statistically .
    """
    # hard-code the non-participating entity for this simple example
    if (not partial_participation) or (not entity == 'ManuCo_Basic'):
        return get_entity_alloc(entity, all_scales, op_costs_vars)

    assert entity == 'ManuCo_Basic'
    model_entity = 'ManuCo_Advanced'
    model_thetak = get_entity_alloc(model_entity, all_scales, op_costs_vars, return_entity_level_theta=True)

    Pk = build_Pk_set(entity)

    Sk_in_out = build_Sk(entity, Pk, all_scales, op_costs_vars).sum(dim='process').drop_sel(input=Pk['int'])
    Zk_in_out = - Sk_in_out * model_thetak

    return Zk_in_out


def get_entity_alloc(entity: str, all_scales, op_costs_vars, return_entity_level_theta=False):

    Pk = build_Pk_set(entity)
    Sk = build_Sk(entity, Pk, all_scales, op_costs_vars)

    Thetak = build_Theta(entity, Pk, Sk)

    Zkdir_in_out, Zkvia = compute_Zks(Pk, Sk, Thetak)

    # if there are any intermediates, solve the system
    Zktot_in_out = Zkdir_in_out
    if Zkvia is not None:
        Zkalloc_in_out = solve_internal_alloc(Zkvia)
        Zktot_in_out+= Zkalloc_in_out

    if not return_entity_level_theta:
        return Zktot_in_out
    else:
        Sk_in_out = Sk.sum(dim='process').drop_sel(input=Pk['int'])
        Thetak_in_out = -Zktot_in_out / Sk_in_out
        return Thetak_in_out


def  compute_Zks(Pk: dict, Sk: xr.DataArray, Thetak: xr.DataArray):
    """
    Compute entity-level internal IO tables, as in paper 4.4.3.

    REM: because the product classification will always be split by which process makes them (in our simple case no need),
    we can collapse over process dimension.
    (in other words, vectors -(Sk * Thetak)[l, :, l] have at most one non-zero value
    - corresponding to process p(l) as in equation (14) of paper)
    """
    Zk_withzeros = -(Sk * Thetak).sum(dim='process')

    # Get rid of 'always zero' parts
    Zk = Zk_withzeros.sel(input=Pk['in'] + Pk['int'], output=Pk['int'] + Pk['out'])

    # Select 'already input->output assigned' part
    Zkdir_in_out = Zk.sel(input=Pk['in'], output=Pk['out'])

    # Get Zkvia, if any intermediates exist
    Zkvia = None
    if len(Pk['int']):
        Zkvia = Zk.copy()
        Zkvia.loc[Pk['in'], Pk['out']] = 0.  # Set selected-out part to zero

    return Zkdir_in_out, Zkvia


def solve_internal_alloc(Zkvia):
    """(paper 4.4.4) """

    # 'separate' components
    idx_in_row = np.where(Zkvia.input.str.contains('in,', regex=False))[0]  # not very robust but ok for this demo
    idx_int_row = np.where(Zkvia.input.str.contains(',int', regex=False))[0]
    idx_int_col = np.where(Zkvia.output.str.contains(',int', regex=False))[0]
    idx_out_col = np.where(Zkvia.output.str.contains(',out', regex=False))[0]

    Zk_in_int = Zkvia.isel(input=idx_in_row, output=idx_int_col)
    Zk_int_int = Zkvia.isel(input=idx_int_row, output=idx_int_col)
    Zk_int_out = Zkvia.isel(input=idx_int_row, output=idx_out_col)
    Z0 = Zkvia.isel(input=idx_in_row, output=idx_out_col)
    assert (Z0 == 0.).all()

    # (paper 4.4.4) - Entity-internal allocation
    # change labels so they are adapted to the allocation function
    iot = IOTable(**np_to_xr_iot(Zk_int_int.values, None, Zk_int_out.values, None, None, Zk_in_int.values))
    # do internal allocation using Leontief formula
    Zkalloc_in_out = compute_footprints(iot).F.sum(dim='down_alloc')  #.sum(dim=['up_direct', 'down_alloc'])

    # turn back into original labels and output allocated in->out table
    return xr.DataArray(
        Zkalloc_in_out.values,
        dims=['input', 'output'],
        coords={
            'input': Zkvia.input.isel(input=idx_in_row),
            'output': Zkvia.output.isel(output=idx_out_col)
        }
    )



