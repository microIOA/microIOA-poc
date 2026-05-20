import pickle
from pathlib import Path

import pandas as pd

from src.analyze.benchmark import utils
from src.analyze.benchmark.eeio import calculate_impacts_eeio
from src.analyze.benchmark.lca import calculate_impacts_lca
from src.analyze.mu_ioa.mu_ioa import calculate_impacts_muioa


def benchmark(data_dir='./data', results_dir='./results'):
    # ===== DEBUG CONTROL =====
    RECOMPUTE = True
    # =========================

    if RECOMPUTE:
        print("Computing all methods from scratch...")
        mu_full = calculate_impacts_muioa(data_dir=data_dir, partial_participation=False)
        mu_partial = calculate_impacts_muioa(data_dir=data_dir, partial_participation=True)
        mu_euro = calculate_impacts_muioa(data_dir=data_dir, downstream_monetary=True)
        eeio = calculate_impacts_eeio(results_dir=results_dir)
        lca = calculate_impacts_lca(data_dir=data_dir)

        # Cache raw results
        Path(results_dir).mkdir(exist_ok=True)
        with open(f'{results_dir}/raw_results.pkl', 'wb') as f:
            pickle.dump({
                'mu_full': mu_full,
                'mu_partial': mu_partial,
                'mu_euro': mu_euro,
                'eeio': eeio,
                'lca': lca
            }, f)
        print(f"Results cached to {results_dir}/raw_results.pkl")
    else:
        print("Loading cached results...")
        with open(f'{results_dir}/raw_results.pkl', 'rb') as f:
            cached = pickle.load(f)
            mu_full = cached['mu_full']
            mu_partial = cached['mu_partial']
            mu_euro = cached['mu_euro']
            eeio = cached['eeio']
            lca = cached['lca']

    with open(f'{results_dir}/iot_full.pkl', 'rb') as f:
        iot = pickle.load(f)

    # Create dataframes for each method
    df_mu_full = utils.create_muioa_df(mu_full, 'muIOA-full')
    df_mu_partial = utils.create_muioa_df(mu_partial, 'muIOA-partial')
    df_mu_euro = utils.create_muioa_df(mu_euro, 'muIOA-€')
    df_eeio = utils.create_eeio_df(eeio, iot, df_mu_full)
    df_lca = utils.create_lca_df(lca, iot, df_mu_full)

    # Concatenate all
    results_df = pd.concat([df_mu_full, df_mu_partial, df_mu_euro, df_eeio, df_lca],
                          ignore_index=True)

    # Compute errors against baseline (muIOA-full)
    error_df = utils.compute_pe(df_mu_full, results_df)
    print(error_df.to_string())

    summary_df = utils.summarize(error_df)

    # Print summary
    print("\n" + "=" * 60)
    print("ERROR SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    # Save everything
    results_df.to_csv(f'{results_dir}/all_footprints.csv', index=False)
    error_df.to_csv(f'{results_dir}/errors.csv', index=False)
    summary_df.to_csv(f'{results_dir}/summary.csv', index=False)
    print(f"\nResults saved to {results_dir}/")

    return results_df, error_df, summary_df