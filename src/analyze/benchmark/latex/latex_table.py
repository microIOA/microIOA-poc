def format_value(val):
    """Format value with ~1 significant figure for illustration."""
    if abs(val) < 0.009:  # Round to zero if < 0.009
        return "0"
    if abs(val) < 0.1:  # 0.0343 → "0.03" (keep two decimals for small numbers)
        return f"{val:.2f}"
    if abs(val) < 1:  # 0.156 → "0.2" (round to one decimal)
        return f"{val:.1f}"
    if abs(val) < 10:  # 6.254 → "6.3" (round to one decimal)
        return f"{val:.1f}"
    if abs(val) < 100:  # 34 → "34" (keep as integer)
        return str(int(val))
    if abs(val) < 1000:  # 610 → "610", 537 → "540"
        return str(int(round(val / 10) * 10))
    # 2737 → "2700"
    return str(int(round(val / 100) * 100))


def format_cell(row):
    """Format result row as: min--(bold)weighted_mean--max with thin spacing."""
    min_val = format_value(row['min_ape'])
    wmean = format_value(row['weighted_mean_ape'])
    max_val = format_value(row['max_ape'])

    return f"{min_val}\\,--\\,{{\\bfseries {wmean}}}\\,--\\,{max_val}"


def generate_comparison_table(summary_df, output_file):
    """
    Generate LaTeX comparison table from summary DataFrame.

    Args:
        summary_df: DataFrame from utils.summarize() with columns:
                    method, direction, min_ape, weighted_mean_ape, max_ape
        output_file: Path to output .tex file
    """

    # Create lookup dictionary for quick access
    lookup = {}
    for _, row in summary_df.iterrows():
        lookup[(row['method'], row['direction'])] = row

    # Helper to get formatted cell or "n/a"
    def get_cell(method, direction):
        if (method, direction) in lookup:
            return format_cell(lookup[(method, direction)])
        return "n/a"

    latex = """
    \\begin{tabular}{llcc}
\\toprule
\\textbf{Method} & \\textbf{Effect} 
& \\textbf{Downstr. (F) APE (\\%)} 
& \\textbf{Upstr. (V) APE (\\%)} \\\\
& & \\textit{(min -- weighted mean -- max)} 
  & \\textit{(min -- weighted mean -- max)} \\\\
\\midrule

\\multicolumn{4}{l}{\\textbf{$\\mu$IOA}} \\\\
\\addlinespace[0.3em]

$\\mu$IOA-full 
& Reference 
& """ + get_cell('muIOA-full', 'downstream') + """ 
& """ + get_cell('muIOA-full', 'upstream') + """ \\\\

$\\mu$IOA-partial 
& Some process data missing 
& """ + get_cell('muIOA-partial', 'downstream') + """ 
& """ + get_cell('muIOA-partial', 'upstream') + """ \\\\

\\addlinespace[0.8em]

\\multicolumn{4}{l}{\\textbf{Process-based} \\textit{(product-level, truncated)}} \\\\
\\addlinespace[0.3em]

LCA (cars only) 
& Truncated system 
& """ + get_cell('LCA', 'downstream') + """ 
& n/a \\\\

\\addlinespace[0.8em]

\\multicolumn{4}{l}{\\textbf{EEIO-style} \\textit{(methodological simplifications)}} \\\\
\\addlinespace[0.3em]

$\\mu$IOA-\\euro 
& Monetary units downstream 
& """ + get_cell('muIOA-€', 'downstream') + """ 
& """ + get_cell('muIOA-€', 'upstream') + """ \\\\

EEIO 
& Product and entity aggr. 
& """ + get_cell('EEIO', 'downstream') + """ 
& """ + get_cell('EEIO', 'upstream') + """ \\\\

\\bottomrule
\\end{tabular}
    """

    with open(output_file, 'w') as f:
        f.write(latex)
    print(f"LaTeX table written to {output_file}")
    print("\nPreview of formatted values:")
    for method in ['muIOA-full', 'muIOA-partial', 'LCA', 'muIOA-€', 'EEIO']:
        if (method, 'downstream') in lookup:
            print(f"{method:15} downstream: {format_cell(lookup[(method, 'downstream')])}")
        if (method, 'upstream') in lookup:
            print(f"{method:15} upstream  : {format_cell(lookup[(method, 'upstream')])}")