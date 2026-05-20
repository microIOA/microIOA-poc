import os

import pandas as pd

from data.core_data import ALL_UNITS, ENVIRONMENT


def format_scientific(x, precision=2):
    """Format number in scientific notation with given precision."""
    return f"{x:.{precision}e}"


def display_muio_results(footprints, partial_participation, save_dir: str = "results"):
    """
    Display muIOA footprint results and save them to a file.

    Args:
        footprints: FootprintResult object from compute_simple_footprints()
        save_dir: Directory to save the output file (default: "results")
    """
    os.makedirs(save_dir, exist_ok=True)

    # Get impact name (assuming single impact, e.g., 'CO2')
    impact_name = list(ENVIRONMENT.keys())[0]
    impact_unit = ALL_UNITS.get(impact_name, 'kg CO₂-eq')

    # Prepare output string
    output_lines = []
    output_lines.append("=" * 80)
    output_lines.append("MU-IOA FOOTPRINT RESULTS")
    output_lines.append("=" * 80)
    output_lines.append("")

    # ==================== DOWNSTREAM (PHYSICAL) FOOTPRINTS ====================
    output_lines.append("=" * 80)
    output_lines.append("DOWNSTREAM IMPUTATION (Physical - Leontief)")
    output_lines.append("=" * 80)
    output_lines.append("")

    # x_p: Intensity footprint with units (scientific notation)
    output_lines.append("-" * 60)
    output_lines.append("x_p - Intensity footprint")
    output_lines.append(f"({impact_unit} per unit of product)")
    output_lines.append("-" * 60)

    xp_df = footprints.x_p.to_pandas()
    # Sort index for consistent ordering
    xp_df = xp_df.sort_index()
    xp_with_units = pd.DataFrame(index=xp_df.index)
    for idx in xp_df.index:
        product = idx[1]
        unit = ALL_UNITS.get(product, 'unit')
        xp_with_units.loc[idx, 'value'] = format_scientific(xp_df.loc[idx], 2)
        xp_with_units.loc[idx, 'unit'] = f"{impact_unit}/{unit}"
    output_lines.append(xp_with_units.to_string())
    output_lines.append("")

    # F - Absolute footprint allocated to final demand
    output_lines.append("-" * 60)
    output_lines.append("F - Absolute footprint allocated to final demand")
    output_lines.append(f"({impact_unit})")
    output_lines.append("-" * 60)

    f_df = footprints.F.to_pandas()
    f_df = f_df.sort_index()
    f_formatted = f_df.map(lambda x: f"{x:.1f}")
    output_lines.append(f_formatted.to_string())
    output_lines.append("")

    # P - Absolute footprint associated to the PRODUCTS exchanged at each transaction
    output_lines.append("-" * 60)
    output_lines.append("P - Absolute footprint associated to the PRODUCTS exchanged at each transaction")
    output_lines.append(f"({impact_unit})")
    output_lines.append("-" * 60)

    p_df = footprints.P.to_pandas()
    # Sort both index and columns for consistent ordering
    p_df = p_df.sort_index().sort_index(axis=1)
    p_formatted = p_df.map(lambda x: f"{x:.1f}" if abs(x) > 0.01 else "0.0")
    output_lines.append(p_formatted.to_string())
    output_lines.append("")

    # ==================== UPSTREAM (MONETARY) FOOTPRINTS ====================
    output_lines.append("=" * 80)
    output_lines.append("UPSTREAM IMPUTATION (Monetary - Ghosh)")
    output_lines.append("=" * 80)
    output_lines.append("")

    # x_m: Intensity footprint with units (scientific notation)
    output_lines.append("-" * 60)
    output_lines.append("x_m - Intensity footprint")
    output_lines.append(f"({impact_unit} per unit of monetary flow)")
    output_lines.append("-" * 60)

    xm_df = footprints.x_m.to_pandas()
    xm_df = xm_df.sort_index()
    xm_with_units = pd.DataFrame(index=xm_df.index)
    for idx in xm_df.index:
        product = idx[1]
        unit = ALL_UNITS.get(product, 'unit')
        xm_with_units.loc[idx, 'value'] = format_scientific(xm_df.loc[idx], 2)
        xm_with_units.loc[idx, 'unit'] = f"{impact_unit}/EUR"
    output_lines.append(xm_with_units.to_string())
    output_lines.append("")

    # V - Value-added footprint allocated to primary inputs
    output_lines.append("-" * 60)
    output_lines.append("V - Value-added footprint allocated to primary inputs")
    output_lines.append(f"({impact_unit})")
    output_lines.append("-" * 60)

    v_df = footprints.V.to_pandas()
    v_df = v_df.sort_index().sort_index(axis=1)
    v_formatted = v_df.map(lambda x: f"{x:.1f}")
    output_lines.append(v_formatted.to_string())
    output_lines.append("")

    # M - Absolute footprint associated to the MONETARY FLOW exchanged at each transaction
    output_lines.append("-" * 60)
    output_lines.append("M - Absolute footprint associated to the MONETARY FLOW exchanged at each transaction")
    output_lines.append(f"({impact_unit})")
    output_lines.append("-" * 60)

    m_df = footprints.M.to_pandas()
    m_df = m_df.sort_index().sort_index(axis=1)
    m_formatted = m_df.map(lambda x: f"{x:.1f}" if abs(x) > 0.01 else "0.0")
    output_lines.append(m_formatted.to_string())
    output_lines.append("")

    # ==================== SUMMARY STATISTICS ====================
    output_lines.append("=" * 80)
    output_lines.append("SUMMARY STATISTICS")
    output_lines.append("=" * 80)
    output_lines.append("")

    # Total environmental footprint
    total_footprint = footprints.F.sum().item()
    output_lines.append(f"Total environmental footprint: {total_footprint:.1f} {impact_unit}")

    output_lines.append("")
    output_lines.append("=" * 80)

    # Join all lines
    output_text = "\n".join(output_lines)

    # Print to console
    print(output_text)

    # Save to file
    partial_str = "partial" if partial_participation else "full"
    filepath = os.path.join(save_dir, f"mu_ioa_{partial_str}.txt")
    with open(filepath, 'w') as f:
        f.write(output_text)

    print(f"\nResults saved to {filepath}")