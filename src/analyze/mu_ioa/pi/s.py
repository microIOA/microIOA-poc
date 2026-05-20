import math
from typing import Dict

import numpy as np
import xarray as xr

from src.analyze.mu_ioa.pi.utils import get_entity_processes


def build_Sk(entity: str, Pk: Dict, all_scales: Dict, op_costs_vars: Dict):
    """
    Go again through process recipes for this entity and build S_k, based on indices defined in product set P^k.
    S^k has shape |P^k| * |processes|
    """

    entity_processes = get_entity_processes(entity)

    # pre-allocate S^k
    Sk = np.zeros((sum(Pk['counts']),len(entity_processes)))

    # Go through recipes again and fill input values in S^k
    for i_proc, (p, r) in enumerate(entity_processes.items()):
        proc_scale = all_scales[(entity, p)].item()
        if 'inputs' in r.keys():
            for inp, inp_scale in r['inputs'].items():
                if r['input_type'][inp] == 'internal':
                    idx = Pk['all'].index(f"{inp},int")
                else:
                    idx = Pk['all'].index(f"in,{inp}")
                Sk[idx, i_proc] = -proc_scale * inp_scale
        idx_opc = Pk['all'].index("in,op_costs")
        Sk[idx_opc, i_proc] = -proc_scale * math.exp(op_costs_vars[p].item())
        idx_env = Pk['all'].index(f"in,CO2")
        Sk[idx_env, i_proc] = -proc_scale * r['environment']['CO2']

            # do another pass and record all outputs
    for i_proc, (p, r) in enumerate(entity_processes.items()):
        proc_scale = all_scales[(entity, p)]
        for outp, outp_scale in r['outputs'].items():
            if r['output_type'][outp] == 'internal':
                idx_int = Pk['all'].index(f"{outp},int")
                q_int = proc_scale * outp_scale
                assert q_int == -Sk[idx_int, :].sum()
                Sk[idx_int, i_proc] = q_int
            elif r['output_type'][outp] == 'external':
                idx_out = Pk['all'].index(f"{outp},out")
                q_out = proc_scale * outp_scale
                Sk[idx_out, i_proc] = q_out
            else:
                # split output between int and out,
                # according to (known) needs by other internal processes
                # this below works because each internal input is provided by EXACTLY ONE entity process
                # Change in the future if we relax this
                assert r['output_type'][outp] == 'both'
                idx_int = Pk['all'].index(f"{outp},int")
                idx_out = Pk['all'].index(f"{outp},out")
                q_int = -Sk[idx_int, :].sum()
                q_out = proc_scale * outp_scale - q_int
                assert q_out > 0.
                Sk[idx_int, i_proc] = q_int
                Sk[idx_out, i_proc] = q_out

    return xr.DataArray(
        Sk,
        dims=['input', 'process'],
        coords={'input': Pk['all'], 'process': list(entity_processes.keys())}
    )
