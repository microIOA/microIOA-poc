from typing import Dict

import numpy as np

from data.core_data import process_recipes, ENTITY_PROCESS_PAIRS


def get_entity_processes(entity: str):
    return {p: process_recipes[p] for (e, p) in ENTITY_PROCESS_PAIRS if e == entity}


def build_Pk_set(entity: str)-> Dict:
    """
    Get (ordered) set of products: P^k = P_{in} U P_{int} U P_{out} (paper 4.4.1)
        - In this paper, there is no entity with >1 process that makes the same product so we don't keep process info
            But in a more complex proto we should.
        - Some products (e.g. scrap from Stamping_Advanced) are partially sold externally, partially used internally
            In this case, Scap appears as two 'products' in P^k: Scrap,int and Scrap,out
    """

    entity_processes = get_entity_processes(entity)

    P_in, P_int, P_out = [], [], []

    P_in.append(f"in,op_costs")
    P_in.append(f"in,CO2")

    for p, r in entity_processes.items():
        # Go through inputs and record them in P_in
        if 'inputs' in r.keys():
            for inp in r['inputs'].keys():
                if r['input_type'][inp] == 'external':
                    P_in.append(f"in,{inp}")
                # no need to deal with internal inputs here
                # we will append them (as input) to P_int when iterating over products of maker processes

        # Go through outputs and record them in P_int (outputs of this process + input to another) or P_out (external outputs)
        for outp_name in r['outputs'].keys():
            if r['output_type'][outp_name] in ['internal', 'both']:
                prod_name = f"{outp_name},int"
                P_int.append(prod_name)
            if r['output_type'][outp_name] in ['external', 'both']:
                prod_name = f"{outp_name},out"
                P_out.append(prod_name)

    return {'in': P_in,
            'int': P_int,
            'out': P_out,
            'all': P_in + P_int + P_out,
            'counts': (len(P_in), len(P_int), len(P_out))
            }


def check_consistent_Zphi_JK(omega_phi, pi, atol=1e-3):
    """
    Marginal sums of Omega vs Pi:
    - sum_i Omega has a key 'final demand' that is not present in Pi
    - sum_l Pi has 2 keys 'op_costs' and 'environment' that are not present in Omega
    Appart from this, Zphi_{JK} obtained from marginal-sum of Omega_phi on I vs Pi on L should be equal.
    """
    sum_jk_omega_phi = omega_phi.sum(dim='I')
    sum_jk_pi = pi.sum(dim='L')

    # check that the keys difference is as expected
    assert (set(sum_jk_pi.coords['J'].values) - set(sum_jk_omega_phi.coords['J'].values)) == {'VA_labor', 'CO2'}
    assert set(sum_jk_omega_phi.coords['K'].values) - set(sum_jk_pi.coords['K'].values) == {'FINAL'}

    # and check that both approaches give equal margin
    # Due to non-perfect numerical precision of optimized balances, we use a not-too-stringent tolerance
    assert np.isclose(sum_jk_omega_phi - sum_jk_pi, 0., atol=atol).all()

