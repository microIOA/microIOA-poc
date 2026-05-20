import os

from src.analyze.benchmark.benchmark import benchmark
from src.analyze.benchmark.latex.latex_table import generate_comparison_table
from src.analyze.benchmark.plot import create_ape_plot

if __name__ == '__main__':
    results_df, error_df, summary_df = benchmark(data_dir='./data')

    # tables_dir = '../auto_tables'
    tables_dir = 'results/auto_tables'
    os.makedirs(tables_dir, exist_ok=True)

    generate_comparison_table(summary_df, os.path.join(tables_dir, 'main_comparison.tex'))

    # figures_dir = '../figures'
    figures_dir = 'figures'
    create_ape_plot(error_df, figures_dir)

