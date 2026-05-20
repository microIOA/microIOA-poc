import os
from collections import defaultdict

from data.core_data import process_recipes, ENTITY_PROCESS_PAIRS
from src.common.state import EconomyState

LCA_EFs = {
    # (process, product): EF
    ('PowerGen_Green', 'E'): process_recipes['PowerGen_Green']['environment']['CO2'],
    ('PowerGen_Brown', 'E'): process_recipes['PowerGen_Brown']['environment']['CO2'],
    ('IronOreExtraction', 'IronOre'): process_recipes['IronOreExtraction']['environment']['CO2'],
    ('ServiceProvision', 'T'): process_recipes['ServiceProvision']['environment']['CO2']

}

LCA_TRUNCATED_INPUTS = ['Scrap', 'C']

PROCESS_TO_ENTITY = {t[1]: t[0] for t in ENTITY_PROCESS_PAIRS}

ENTITY_TO_PROCESS = defaultdict(list)
for entity, process in ENTITY_PROCESS_PAIRS:
    ENTITY_TO_PROCESS[entity].append(process)

def calculate_impacts_lca(data_dir='./data_dir'):
    state = EconomyState.load(os.path.join(data_dir, "state.pt"))
    all_scales, origin_fractions, omega = state.forward()

    def get_input_origins_by_process(input: str, process: str):
        maker = PROCESS_TO_ENTITY[process]
        origin_fs = origin_fractions[input][maker]
        origins_by_process = {}
        for origin, origin_frac in origin_fs.items():
            procs_of_maker = ENTITY_TO_PROCESS[origin]
            # for our simple example, no multi-process entity upstream => easy
            assert len(procs_of_maker) == 1
            proc = procs_of_maker[0]
            origins_by_process[proc] = origin_frac.item()
        return origins_by_process

    def lca(product: str, process: str, depth: int):
        """
        Example LCA.
        Recursive-tree implementation.
        Result: footprint per unit of product

        """
        # go over process (input, quantity) values. For each:
        # - Get origins for this product (if internal, parent process, if not, get origins)
        #   * if depth >= 1  get lca of it
        #   * if product is neglected ('cut-off'), drop it
        #   * otherwise (depth=0 or product in 'EF-directly' product), get EF
        #   * multiply by quantity
        recipe = process_recipes[process]
        process_scale = recipe['outputs'][product]

        inputs = recipe['inputs']
        total_footprint = recipe['environment']['CO2']
        for input, input_scale in inputs.items():
            if input in LCA_TRUNCATED_INPUTS:
                continue

            if recipe['input_type'][input] == 'internal':
                origins_by_process_for_this_input = {recipe['parent']: 1.0}
            else:
                assert recipe['input_type'][input] == 'external'
                origins_by_process_for_this_input = get_input_origins_by_process(input, process)

            for origin_process, origin_fraction in origins_by_process_for_this_input.items():
                if (depth == 0) or ((origin_process, input) in LCA_EFs.keys()):
                    ef = LCA_EFs[(origin_process, input)]
                else:
                    assert depth >= 1
                    ef = lca(input, origin_process, depth -1)

                total_footprint += ef * origin_fraction * input_scale

        main_ef = total_footprint / process_scale
        # Normally we would allocate between co-products here, if any;
        # here scrap is cut-off, so no need for this step.

        # For the case of basic cars, 5% go back to 'Stamping_Basic'. (internal loop)
        # Just hard code it, for simplicity.
        # And because there's no other entity-output, here cut-off with output_alloc ~ loop or system resolution
        if (process, product) == ('Finishing_Basic', 'C'):
            prop_cars_that_go_out = 1. - process_recipes['Stamping_Basic']['inputs']['C'] / recipe['outputs']['C']
            main_ef /= prop_cars_that_go_out

        print(f'Emission factor for: {process}: {main_ef} \n')
        return main_ef

    footprints = {}
    for product, process in zip(['C']*2, ['Finishing_Advanced', 'Finishing_Basic']):
        footprints[(product, process)] = lca(product, process, depth=2)

    return footprints





