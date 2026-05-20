import os
import pickle

from data.core_data import EEIO_COMPANY_TO_SECTOR_MAPPING
from src.analyze.eeio_core.eeio import compute_simple_footprints


def calculate_impacts_eeio(results_dir: str):

    with open(os.path.join(results_dir, 'iot_full.pkl'), 'rb') as f:
        iot = pickle.load(f)

    # aggregate every (relevant) field of iot intro sector
    for field_name, da in iot.__dict__.items():
        # aggregate only monetary fields: physical-unit aggregation by sector is undefined
        new_val = aggregate_dims(da) if not 'phi' in field_name else None
        setattr(
            iot,
            field_name,
            new_val
        )

    # iot is now at sector resolution ; we can apply footprint computation to it
    footprints = compute_simple_footprints(iot, downstream_monetary=True)

    return footprints


def aggregate_dims(da):
    """
    Aggregate selected dimensions of a DataArray using a label mapping.
    """
    dims_to_aggregate = ["seller", "buyer", "entity"]
    for dim in dims_to_aggregate:
        if dim in da.dims:
            # map coordinate
            mapped = da[dim].to_series().map(lambda t: EEIO_COMPANY_TO_SECTOR_MAPPING[t[0]])
            # replace coordinate with sector labels after removing old labels
            da = da.drop_vars([dim] + list(da[dim].indexes[dim].names))
            da = da.assign_coords({dim: (dim, mapped)})
            # aggregate
            da = da.groupby(dim).sum()

    return da
