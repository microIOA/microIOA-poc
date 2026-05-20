import pandas as pd
import numpy as np

from data.core_data import ALL_UNITS, EEIO_COMPANY_TO_SECTOR_MAPPING, ENTITY_PROCESS_PAIRS


def create_results_df():
    """Simple DataFrame creator."""
    return pd.DataFrame(columns=[
        'entity', 'product_name', 'method', 'direction', 'footprint_abs'
    ])
    # rem: product_name rather than 'product' because panda dataframes have a method product()...!!



def create_muioa_df(footprints, method_name):
    """Create dataframe for µIOA results."""
    df = create_results_df()

    # Downstream
    for idx in footprints.F.indexes['down_alloc']:
        entity, product = idx
        df.loc[len(df)] = [
            entity, product, method_name, 'downstream',
            footprints.F.sel(down_alloc=idx).item()
        ]

    # Upstream (if exists)
    if footprints.V is not None:  # simpler check
        for idx in footprints.V.indexes['up_alloc']:
            entity, product = idx
            df.loc[len(df)] = [
                entity, product, method_name, 'upstream',
                footprints.V.sel(up_alloc=idx).sum(dim='va_category').item()
            ]

    return df


def create_eeio_df(eeio_footprints, iot, baseline_df):
    """Create dataframe for EEIO results using baseline_df as template."""
    df = create_results_df()

    for _, row in baseline_df.iterrows():
        entity = row['entity']
        product = row['product_name']
        direction = row['direction']
        sector = EEIO_COMPANY_TO_SECTOR_MAPPING[entity]

        if direction == 'downstream':
            intensity = eeio_footprints.x_p.sel(down_alloc=sector).item()
            F_eur = iot.F_eur.sel(I=entity, J=product).item()
            abs_footprint = intensity * F_eur
        else:
            intensity = eeio_footprints.x_m.sel(up_alloc=sector).item()
            V = iot.V.sel(K=entity, L=product).sum(dim='va_category').item()
            abs_footprint = intensity * V

        df.loc[len(df)] = [
            entity, product, 'EEIO', direction, abs_footprint
        ]

    return df


def create_lca_df(lca_intensities, iot, baseline_df):
    """Create dataframe for LCA results using baseline_df as template."""
    df = create_results_df()

    # Only car products (already filtered in loop condition)
    for _, row in baseline_df.iterrows():
        if row['product_name'] != 'C':
            continue

        entity = row['entity']
        product = row['product_name']

        # Get intensity directly from lca_intensities dict
        if row['direction'] == 'downstream' and (product, f'Finishing_{entity.split("_")[1]}') in lca_intensities:
            intensity = lca_intensities[(product, f'Finishing_{entity.split("_")[1]}')]

            F_phi = iot.F_phi.sel(I=entity, J=product).item()
            abs_footprint = intensity * F_phi

            df.loc[len(df)] = [
                entity, product, 'LCA', 'downstream', abs_footprint
            ]

    return df


def compute_pe(baseline_df, results_df):
    """Compute PE and APE for all methods against baseline."""
    results = []

    for _, est_row in results_df.iterrows():

        # Find matching baseline row
        mask = (
                (baseline_df.entity == est_row.entity) &
                (baseline_df.product_name == est_row.product_name) &
                (baseline_df.direction == est_row.direction)
        )
        baseline_rows = baseline_df[mask]
        assert len(baseline_rows) == 1
        baseline_row = baseline_rows.iloc[0]

        true_val = baseline_row.footprint_abs
        if true_val == 0.:
            # a few (entity,product) have zero final demand ; don't include them in the comparison
            assert baseline_row.direction == 'downstream'
            continue

        pe = (est_row.footprint_abs - true_val) / abs(true_val) * 100
        ape = abs(pe)

        result = est_row.to_dict()
        result.update({
            'pe': pe,
            'ape': ape,
            'footprint_abs_true': true_val
        })
        results.append(result)

    return pd.DataFrame(results)


def summarize(error_df):
    """Summary by method and direction."""
    summary = []

    for (method, direction), group in error_df.groupby(['method', 'direction']):
        assert len(group) > 0

        # Weighted mean by true footprint
        weights = group['footprint_abs_true'].abs()
        wmean = np.average(group['ape'], weights=weights)

        summary.append({
            'method': method,
            'direction': direction,
            'n': len(group),
            'min_ape': group['ape'].min(),
            'mean_ape': group['ape'].mean(),
            'max_ape': group['ape'].max(),
            'weighted_mean_ape': wmean
        })

    return pd.DataFrame(summary)