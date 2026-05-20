from functools import wraps

import pandas as pd
import xarray as xr
from pandas import MultiIndex

from data.core_data import EEIO_SECTORS
from src.analyze.eeio_core.iot import IOTable


def with_flattened_iot(func):
    """
    Decorator that flattens MultiIndex dimensions in IOTable before calling func,
    and restores original labels to the result.
    The flattening/restore is used only on a full IOTable with physical and monetary data;
    so we can assume all fields are there.
    """
    @wraps(func)
    def wrapper(iot, *args, **kwargs):
        # Check if flattening is needed
        try:
            has_multiindex = isinstance(iot.X_phi.indexes.get('seller'), MultiIndex)
        except AttributeError:
            # happens when used on EEIO table, physical attributes removed
            # do a basic check that we are indead dealing with an EEIO table, and set.
            assert len(iot.X_eur) == len(EEIO_SECTORS)
            has_multiindex = False

        if not has_multiindex:
            return func(iot, *args, **kwargs)

        # Store all original labels
        original_labels = {
            'seller': iot.Z_phi.coords['seller'],
            'buyer': iot.Z_phi.coords['buyer'],
            'fd_category': iot.F_phi.coords['fd_category'],
            'impact': iot.ET.coords['impact'],
            'entity': iot.ET.coords['entity'],
            'va_category': iot.V.coords['va_category'],
        }

        # Create flattened IOTable
        iotf = create_flattened_iot(iot)

        # Call the original function
        result = func(iotf, *args, **kwargs)

        # Restore labels to result
        result = restore_result_labels(result, original_labels)

        return result

    return wrapper


def create_flattened_iot(iot):
    """Create a flattened copy of an IOTable."""

    def flatten_all_dims(da):
        """Flatten all dimensions of a DataArray by joining tuple elements with two underscores."""
        da_flat = da.copy()
        for dim in da.dims:
            # Drop old MultiIndex levels first, then assign new flat coordinates.
            assert isinstance(da.coords[dim].to_index(), pd.MultiIndex)
            level_names = da.coords[dim].to_index().names
            da_flat = da_flat.drop_vars([dim] + list(level_names), errors='ignore')
            flat_values = ['__'.join(map(str, idx)) for idx in da.coords[dim].values]
            da_flat = da_flat.assign_coords({dim: flat_values})

        return da_flat

    return IOTable(**{
        field: flatten_all_dims(getattr(iot, field))
        for field in ['Z_phi', 'F_phi', 'ET', 'Z_eur', 'F_eur', 'V']
    })


def restore_result_labels(result, original_labels):
    """Restore MultiIndex labels to FootprintResult."""

    # Mapping: (dimension_to_restore, source_label_key) -> [attributes]
    restore_map = {
        # Both
        ('impact', 'impact'): ['x_p', 'F', 'P', 'x_m', 'V', 'M'],
        # Physical results
        # ('up_direct', 'buyer'): ['x_p', 'F', 'P'],
        ('down_alloc', 'seller'): ['x_p', 'F', 'P'],
        ('buyer', 'buyer'): ['P'],
        ('fd_category', 'fd_category'): ['F'],
        # Monetary results
        # ('down_direct', 'seller'): ['x_m', 'V', 'M'],
        ('up_alloc', 'buyer'): ['x_m', 'V', 'M'],
        ('seller', 'seller'): ['M'],
        ('va_category', 'va_category'): ['V'],
    }

    for (dim_name, source), attrs in restore_map.items():
        multi_idx = original_labels[source].to_index()

        # Create unique level names by prefixing with dimension name
        new_names = [f"{dim_name}_{level}" for level in multi_idx.names]
        multi_idx = multi_idx.rename(new_names)

        for attr in attrs:
            da = getattr(result, attr)
            da = da.drop_vars(dim_name)
            coords = xr.Coordinates.from_pandas_multiindex(multi_idx, dim_name)
            setattr(result, attr, da.assign_coords(coords))

    return result


