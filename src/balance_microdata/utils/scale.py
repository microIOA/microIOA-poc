from collections import defaultdict

import torch

from data.core_data import ENTITY_PROCESS_PAIRS, process_recipes, TARGET_FINAL_DEMAND_RANGES
from data.derived_data import CHILD_PROCESSES, PROCESS_COUPLINGS


def compute_all_scales(scales, transform=lambda a: a):
    # Compute all scales including children
    all_scales = {}  # (entity, process) -> scale
    for entity, process in ENTITY_PROCESS_PAIRS:
        if process in CHILD_PROCESSES:
            parent, coupling = PROCESS_COUPLINGS[process]
            all_scales[(entity, process)] = transform(scales[(entity, parent)]) * coupling
        else:
            all_scales[(entity, process)] = transform(scales[(entity, process)])
    return all_scales


def get_op_costs_from_torch_vars(op_costs_vars):
    return {k: torch.exp(v) for k, v in op_costs_vars.items()}


def compute_imbalances(all_scales, origin_fractions):

    # We will compute and store imbalances separately for FD-products and non-FD products
    # That's because in this parameterization, FD is parameterized as positive imbalance on FD products: defines FD,
    # whereas non-FD products have to be perfectly balanced.
    # formats: {(seller, product): imbalance}
    imbalances_fd_p = {}
    imbalances_nfd_p = {}

    # Main loop: each producer process
    for (seller, process), scale in all_scales.items():
        if scale.item() == 0:
            continue

        recipe = process_recipes[process]

        for output_product, output_coeff in recipe.get('outputs', {}).items():
            if output_coeff <= 0:
                continue

            production = scale * output_coeff
            output_product_type = recipe.get('output_type', {}).get(output_product, 'external')

            total_consumed = torch.tensor(0.0)

            # === CONSUMPTION BY OTHER PROCESSES ===
            for (buyer, other_process), other_scale in all_scales.items():
                # Skip self
                if buyer == seller and other_process == process:
                    continue

                other_recipe = process_recipes[other_process]

                # Check if this other process uses our product as input
                if output_product not in other_recipe.get('inputs', {}):
                    continue

                input_coeff = other_recipe['inputs'][output_product]
                input_type = other_recipe['input_type'][output_product]

                # Case 1: Internal flow (same entity)
                if buyer == seller:
                    assert input_type == 'internal'
                    # in our simple example, internal inputs are ENTIRELY met by internal supply (no need for fraction)
                    total_consumed = total_consumed + other_scale * input_coeff

                # Case 2: External flow (different entity)
                else:
                    if not output_product_type in ['external', 'both']:
                        continue

                    if input_type == "external":  # in this simple example, processes get their inputs either
                        # totally from inside, or totally from outside
                        fractions = origin_fractions[output_product][buyer]
                        if seller in fractions:
                            total_consumed = total_consumed + fractions[seller] * other_scale * input_coeff

            imbalance = production - total_consumed

            if output_product in TARGET_FINAL_DEMAND_RANGES: # and output_product_type:
                assert output_product_type in ['external', 'both']
                # max 1 process per seller makes each product, in this simple example,
                # so we don't need to carry process as key. Use assert to make sure
                # code will fail if we relax this in the future.
                assert (seller, output_product) not in imbalances_fd_p.keys()
                imbalances_fd_p[(seller, output_product)] = imbalance
            else:
                # same remark
                assert (seller, output_product) not in imbalances_nfd_p.keys()
                imbalances_nfd_p[(seller, output_product)] = imbalance

    # Quick normalization: to obtained better-behaved losses that do not depend on unit choice,
    # we calculate NORMALIZED imbalances (per (seller, product)), normalized by total production (product)
    total_prod = defaultdict(float)
    for (seller, process), scale in all_scales.items():
        recipe = process_recipes[process]
        for p, coeff in recipe.get('outputs', {}).items():
            if coeff > 0:
                total_prod[p] += scale * coeff

    norm_imb_fd, norm_imb_nfd = {}, {}

    for (seller, output_product), imb in imbalances_fd_p.items():
        norm_imb_fd[(seller, output_product)] = imb / (total_prod.get(output_product, 0.) + 1e-9)

    for (seller, output_product), imb in imbalances_nfd_p.items():
        norm_imb_nfd[(seller, output_product)] = imb / (total_prod.get(output_product, 0.) + 1e-9)

    # Return both
    return {
        'raw': (imbalances_fd_p, imbalances_nfd_p),
        'norm': (norm_imb_fd, norm_imb_nfd)
    }