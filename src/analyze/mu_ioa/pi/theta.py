from typing import Dict

import numpy as np
import xarray as xr

from src.analyze.mu_ioa.pi.utils import get_entity_processes


def build_Theta(entity: str, Pk: Dict, Sk: dict):
    """
    From process recipes, gather Theta^p for all processes p of entity k.
    Assemble in an entity-level Theta^k of shape |P^k| * |processes| * |P^k|
    """
    entity_processes = get_entity_processes(entity)

    # pre-allocate Theta^k
    n_prod = sum(Pk['counts'])
    Thetak = np.zeros((n_prod, len(entity_processes), n_prod))

    # go through processes and fill in alloc values
    for i_proc, (p, r) in enumerate(entity_processes.items()):
        Skp = Sk[:, i_proc]
        # find input indices
        (inp_idxs,) = np.where(Skp < 0.)

        # find output indices
        #(outp_idxs,) = np.where(Skp > 0.)

        # iterate on inputs and outputs
        for inp_idx in inp_idxs:  # includes op_cost and env inputs
            outputs = r['outputs'].keys()
            for outp in outputs:
                # find output indices: if there are more than one,
                # it means that the product is both used internally and sold externally
                (outp_idxs,) = np.where([outp==label.strip('in,').strip(',int').strip(',out') for label in Pk['all']])
                assert len(outp_idxs <= 2)
                # get quantity(/ies)
                qties = np.array([Skp[i] for i in outp_idxs])
                for outp_idx, qty_n in zip(outp_idxs, qties / qties.sum()):
                    theta = r['theta'][outp] if 'theta' in r.keys() else 1.
                    Thetak[inp_idx, i_proc, outp_idx] = qty_n * theta
                    # REM: the same alloc coeffs apply to all inputs of a process
                    # (this is because we aim at modeling UNIT processes) - if we have additional technological
                    # knowledge to do otherwise, then we should further decompose the process

    return xr.DataArray(
        Thetak,
        dims=['input', 'process', 'output'],
        coords={'input': Pk['all'], 'process': list(entity_processes.keys()), 'output': Pk['all']}
    )
