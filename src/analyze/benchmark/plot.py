import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from matplotlib.patches import Patch, Rectangle


def create_ape_plot(error_df, output_dir='./results'):
    """
    Create faceted dot plot of APE by method and direction.
    """

    # ============= PLOT PARAMETERS =============
    # Font sizes
    BASE_FONT_SIZE = 14
    TITLE_FONT_SIZE = 16
    LABEL_FONT_SIZE = 14
    TICK_FONT_SIZE = 12
    LEGEND_TITLE_SIZE = 14
    LEGEND_TEXT_SIZE = 12
    PRODUCT_LETTER_SIZE = 10

    # Circle parameters
    MIN_CIRCLE_SIZE = 60  # Minimum marker size (points^2)
    MAX_CIRCLE_SIZE = 2000  # Maximum marker size (points^2)
    CIRCLE_LINEWIDTH = 1.5
    CIRCLE_ALPHA = 0.9

    # Position parameters
    X_RANGE_PER_METHOD = 0.8  # Total x-range per method (-0.4 to 0.4)
    X_CLIP = 0.4  # Maximum absolute x position
    MIN_SEPARATION_PADDING = 0.02  # Padding between circles
    Y_TOLERANCE = 0.3  # Max log-y difference to consider points overlapping
    JITTER_AMOUNT = 0.05
    SEED_OFFSET = 10

    # Threshold parameters
    MIN_VISIBLE = 0.01
    BELOW_MIN = 0.005

    # Figure parameters
    FIG_WIDTH = 15
    FIG_HEIGHT = 7.8  # 20% increase from 6.5
    BOTTOM_MARGIN = 0.22
    TOP_MARGIN = 0.85
    WSPACE = 0.2

    # y axis limits
    AX_LIM_Y_POS = 9000  # Positive side reference for y-axis limits
    AL_LIM_Y_NEG = -600  # Bottom method labels

    # Label position (log, y axis scale)
    METHOD_LABEL_Y_NEG = -1400
    DIRECTION_LABEL_Y = 15000  # Top direction labels

    # Reference lines
    REFERENCE_LINES = [1, 10, 100, 1000]

    # Colors
    ENTITY_BG_COLORS = {
        'Green/Advanced/EF': '#d5f5e3',
        'Brown/Basic/BF': '#f6e6d9',
        'Other': '#ecf0f1'
    }
    ENTITY_TEXT_COLORS = {
        'Green/Advanced/EF': '#27ae60',
        'Brown/Basic/BF': '#6b3c0f',
        'Other': '#5d6d7e'
    }

    # Legend parameters
    LEGEND1_POS = (0.1, 0.02)
    LEGEND2_POS = (0.5, 0.02)
    LEGEND3_POS = (0.9, 0.02)
    SIZE_EXAMPLES = [100, 1000, 10000]

    # ============= DATA PREPARATION =============
    plt.rcParams.update({'font.size': BASE_FONT_SIZE})

    # Prepare data - exclude baseline (muIOA-full)
    plot_df = error_df[error_df.method != 'muIOA-full'].copy()

    # Replace 'muIOA' with Greek μ for display
    plot_df['method_display'] = plot_df['method'].replace({
        'muIOA-full': 'μIOA-full',
        'muIOA-partial': 'μIOA-partial',
        'muIOA-€': 'μIOA-€'
    })

    # Create color mapping for entity types
    def get_entity_type(entity):
        if 'Green' in entity or 'Advanced' in entity or 'EF' in entity:
            return 'Green/Advanced/EF'
        elif 'Brown' in entity or 'Basic' in entity or 'BF' in entity:
            return 'Brown/Basic/BF'
        else:
            return 'Other'

    plot_df['entity_type'] = plot_df['entity'].apply(get_entity_type)

    # Create product letter codes
    product_codes = {
        'C': 'C',
        'E': 'E',
        'S': 'S',
        'Scrap': 'R',
        'IronOre': 'I',
        'T': 'T'
    }
    plot_df['product_code'] = plot_df['product_name'].map(product_codes)

    # Handle extremely small values
    plot_df['is_below_min'] = abs(plot_df['pe']) < MIN_VISIBLE
    plot_df['error_visible'] = plot_df['pe'].copy()  # Changed from 'ape_visible'
    # For points below threshold, move them to ±BELOW_MIN based on sign
    plot_df.loc[plot_df['is_below_min'] & (plot_df['pe'] >= 0), 'error_visible'] = BELOW_MIN
    plot_df.loc[plot_df['is_below_min'] & (plot_df['pe'] < 0), 'error_visible'] = -BELOW_MIN

    # Scale marker sizes by absolute footprint
    footprint_vals = plot_df['footprint_abs_true'].abs() + 1
    log_footprint = np.log10(footprint_vals)
    log_min, log_max = log_footprint.min(), log_footprint.max()
    plot_df['marker_size'] = MIN_CIRCLE_SIZE + (MAX_CIRCLE_SIZE - MIN_CIRCLE_SIZE) * (log_footprint - log_min) / (
                log_max - log_min)

    # Colors
    plot_df['bg_color'] = plot_df['entity_type'].map(ENTITY_BG_COLORS)
    plot_df['text_color'] = plot_df['entity_type'].map(ENTITY_TEXT_COLORS)
    plot_df['edge_color'] = plot_df['entity_type'].map(ENTITY_TEXT_COLORS)

    # Methods by direction
    downstream_methods = ['EEIO', 'LCA', 'μIOA-partial', 'μIOA-€']
    downstream_methods_raw = ['EEIO', 'LCA', 'muIOA-partial', 'muIOA-€']
    upstream_methods = ['EEIO', 'μIOA-partial']
    upstream_methods_raw = ['EEIO', 'muIOA-partial']

    n_down = len(downstream_methods_raw)
    n_up = len(upstream_methods_raw)

    # ============= FIGURE SETUP =============
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, FIG_HEIGHT),
                             gridspec_kw={'width_ratios': [n_down, n_up]})
    plt.subplots_adjust(bottom=BOTTOM_MARGIN, top=TOP_MARGIN, wspace=WSPACE)

    # ============= POSITION GENERATOR =============
    def get_positions(n_points, y_values, marker_sizes, method_idx, seed=42, max_iterations=100):
        if n_points == 0:
            return np.array([])
        if n_points == 1:
            return np.array([0.0])

        np.random.seed(seed + method_idx * SEED_OFFSET)

        # Convert marker size to radius in x-axis units
        scale_factor = (X_RANGE_PER_METHOD / FIG_WIDTH) * 0.15
        radii = np.sqrt(marker_sizes / np.pi) * scale_factor

        # Handle negative values for log binning by taking absolute values
        abs_y = np.abs(y_values)
        # Add small epsilon to avoid log(0)
        log_abs_y = np.log10(abs_y + 1e-10)

        # Create bins, but handle case where all values are identical
        n_bins = min(8, n_points)
        if n_points > 1 and len(np.unique(log_abs_y)) > 1:
            y_bins = pd.cut(log_abs_y, bins=n_bins, labels=False)
        else:
            # If all values are identical or we have too few unique values, put them in one bin
            y_bins = np.zeros(n_points, dtype=int)

        x_positions = np.zeros(n_points)

        for bin_val in np.unique(y_bins):
            mask = y_bins == bin_val
            bin_count = mask.sum()
            if bin_count == 0:  # Skip empty bins
                continue
            if bin_count == 1:
                x_positions[mask] = 0.0
            else:
                # Get radii for this bin and handle case where all radii are the same
                bin_radii = radii[mask]
                if len(bin_radii) > 0:
                    max_radius = bin_radii.max()
                    total_width = X_RANGE_PER_METHOD - 2 * max_radius
                    if total_width > 0:
                        x_positions[mask] = np.linspace(-total_width / 2, total_width / 2, bin_count)
                    else:
                        # If radii are too large, put them at zero with small jitter
                        x_positions[mask] = np.random.uniform(-0.1, 0.1, bin_count)
                else:
                    x_positions[mask] = np.random.uniform(-0.1, 0.1, bin_count)

        # Add small random jitter
        x_positions += np.random.uniform(-JITTER_AMOUNT, JITTER_AMOUNT, n_points)

        # Clip positions to stay within bounds
        for i in range(n_points):
            x_positions[i] = np.clip(x_positions[i], -X_CLIP + radii[i], X_CLIP - radii[i])

        # Resolve overlaps iteratively
        for iteration in range(max_iterations):
            overlaps_resolved = True

            for i in range(n_points):
                for j in range(i + 1, n_points):
                    x_dist = abs(x_positions[i] - x_positions[j])
                    # Use log scale for y-distance with absolute values
                    y_dist = abs(np.log10(abs(y_values[i]) + 1e-10) - np.log10(abs(y_values[j]) + 1e-10))
                    min_separation = radii[i] + radii[j] + MIN_SEPARATION_PADDING

                    if x_dist < min_separation and y_dist < Y_TOLERANCE:
                        overlaps_resolved = False
                        total_radius = radii[i] + radii[j]
                        if x_positions[i] < x_positions[j]:
                            x_positions[i] = max(-X_CLIP + radii[i],
                                                 x_positions[i] - (min_separation - x_dist) * radii[j] / total_radius)
                            x_positions[j] = min(X_CLIP - radii[j],
                                                 x_positions[j] + (min_separation - x_dist) * radii[i] / total_radius)
                        else:
                            x_positions[j] = max(-X_CLIP + radii[j],
                                                 x_positions[j] - (min_separation - x_dist) * radii[i] / total_radius)
                            x_positions[i] = min(X_CLIP - radii[i],
                                                 x_positions[i] + (min_separation - x_dist) * radii[j] / total_radius)

            if overlaps_resolved:
                break

        return x_positions

    # ============= BACKGROUND BOXES =============
    for ax, methods in zip(axes, [downstream_methods_raw, upstream_methods_raw]):
        for i in range(len(methods)):
            rect = Rectangle((i - X_CLIP - 0.05, BELOW_MIN / 1.5), X_RANGE_PER_METHOD + 0.1, 8000,
                             facecolor='#f8f9fa', edgecolor='none', alpha=0.3, zorder=0)
            ax.add_patch(rect)

    # ============= PLOT DOWNSTREAM =============
    ax = axes[0]
    dir_data = plot_df[plot_df.direction == 'downstream']
    for i, method in enumerate(downstream_methods_raw):
        method_data = dir_data[dir_data.method == method]
        if len(method_data) == 0:
            continue

        # Calculate positions once
        x_positions = get_positions(len(method_data),
                                    method_data['error_visible'].values,
                                    method_data['marker_size'].values,
                                    i) + i
        method_data = method_data.copy()
        method_data['x_pos'] = x_positions

        # Plot ALL circles at once with same zorder
        ax.scatter(method_data['x_pos'], method_data['error_visible'],
                   s=method_data['marker_size'],
                   c=method_data['bg_color'],
                   edgecolors=method_data['edge_color'],
                   linewidth=CIRCLE_LINEWIDTH,
                   alpha=CIRCLE_ALPHA,
                   zorder=3)  # Same zorder for all

        # Plot text
        for j, (idx, row) in enumerate(method_data.iterrows()):
            ax.text(row['x_pos'], row['error_visible'], row['product_code'],
                    fontsize=PRODUCT_LETTER_SIZE,
                    ha='center', va='center',
                    color=row['text_color'],
                    zorder=4)  # Text slightly above circles

    # ============= PLOT UPSTREAM =============
    ax = axes[1]
    dir_data = plot_df[plot_df.direction == 'upstream']
    for i, method in enumerate(upstream_methods_raw):
        method_data = dir_data[dir_data.method == method]
        if len(method_data) == 0:
            continue

        x_positions = get_positions(len(method_data),
                                    method_data['error_visible'].values,
                                    method_data['marker_size'].values,
                                    i + SEED_OFFSET) + i
        method_data = method_data.copy()
        method_data['x_pos'] = x_positions

        # Plot ALL circles at once
        ax.scatter(method_data['x_pos'], method_data['error_visible'],
                   s=method_data['marker_size'],
                   c=method_data['bg_color'],
                   edgecolors=method_data['edge_color'],
                   linewidth=CIRCLE_LINEWIDTH,
                   alpha=CIRCLE_ALPHA,
                   zorder=3)

        for j, (idx, row) in enumerate(method_data.iterrows()):
            ax.text(row['x_pos'], row['error_visible'], row['product_code'],
                    fontsize=PRODUCT_LETTER_SIZE,
                    ha='center', va='center',
                    color=row['text_color'],
                    zorder=4)

    # ============= VERTICAL SEPARATORS =============
    for ax, methods in zip(axes, [downstream_methods_raw, upstream_methods_raw]):
        for i in range(len(methods) - 1):
            ax.axvline(x=i + 0.5, color='gray', linestyle='-', alpha=0.4, linewidth=1, zorder=2)

    # ============= AXES CUSTOMIZATION =============
    for ax, direction, methods_display in zip(axes, ['Downstream', 'Upstream'],
                                              [downstream_methods, upstream_methods]):

        # Use symlog scale instead of log
        ax.set_yscale('symlog', linthresh=0.01, linscale=0.5)
        ax.set_ylabel('Signed Percentage Error (%)' if ax == axes[0] else '',
                      fontsize=LABEL_FONT_SIZE, fontweight='bold')

        ax.set_xticks(range(len(methods_display)))
        ax.set_xticklabels([])
        ax.tick_params(axis='x', length=0)

        # Keep only bottom method labels in black
        for i, method in enumerate(methods_display):
            ax.text(i, METHOD_LABEL_Y_NEG, method, ha='center', va='top',
                    fontsize=LABEL_FONT_SIZE, fontweight='bold', rotation=0, color='black')

        # Direction label at the top
        ax.text(len(methods_display) / 2 - 0.5, DIRECTION_LABEL_Y, direction,
                ha='center', va='bottom', fontsize=TITLE_FONT_SIZE, fontweight='bold',
                style='italic')

        ax.set_xlim(-0.5, len(methods_display) - 0.5)

        # Reference lines (positive and negative)
        for y in REFERENCE_LINES:
            ax.axhline(y=y, color='gray', linestyle='--', alpha=0.3, linewidth=1, zorder=1)
            ax.axhline(y=-y, color='gray', linestyle='--', alpha=0.3, linewidth=1, zorder=1)

        # Zero line
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1, zorder=2)

        # Threshold lines at ±0.01%
        ax.axhline(y=MIN_VISIBLE, color='gray', linestyle=':', alpha=0.5, linewidth=0.8, zorder=1)
        ax.axhline(y=-MIN_VISIBLE, color='gray', linestyle=':', alpha=0.5, linewidth=0.8, zorder=1)

        # Symmetric limits
        ax.set_ylim(AL_LIM_Y_NEG, AX_LIM_Y_POS)

        # Ticks with correct 0.01% threshold - FORCE exact positions
        # Force exact tick positions and labels - including 0.1%
        ax.set_yticks([-100, -10, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10, 100, 1000])
        ax.set_yticklabels(['-100%', '-10%', '-1%', '-0.1%', '>-0.01%', '0%',
                            '<0.01%', '0.1%', '1%', '10%', '100%', '1000%'],
                           fontsize=TICK_FONT_SIZE)

    # ============= LEGENDS =============
    # Legend 1: Entity Types
    entity_patches = []
    for label in ENTITY_BG_COLORS.keys():
        entity_patches.append(Patch(facecolor=ENTITY_BG_COLORS[label],
                                    edgecolor=ENTITY_TEXT_COLORS[label],
                                    linewidth=1.5, label=label))

    legend1 = fig.legend(handles=entity_patches, loc='lower left',
                         bbox_to_anchor=LEGEND1_POS, frameon=True, ncol=2,
                         title='Entity Type', title_fontsize=LEGEND_TITLE_SIZE,
                         fontsize=LEGEND_TEXT_SIZE)

    # Legend 2: Footprint Size
    size_handles = []
    size_labels = []

    for footprint in SIZE_EXAMPLES:
        log_f = np.log10(footprint + 1)
        norm = (log_f - log_min) / (log_max - log_min)
        size = MIN_CIRCLE_SIZE + (MAX_CIRCLE_SIZE - MIN_CIRCLE_SIZE) * max(0, min(1, norm))

        handle = plt.Line2D([0], [0], marker='o', color='w',
                            markerfacecolor='#ecf0f1', markeredgecolor='#5d6d7e',
                            markersize=np.sqrt(size / 2), markeredgewidth=1.5,
                            linestyle='None')
        size_handles.append(handle)
        size_labels.append(f'{footprint // 1000}K' if footprint >= 1000 else str(footprint))

    legend2 = fig.legend(handles=size_handles, labels=size_labels, loc='lower center',
                         bbox_to_anchor=LEGEND2_POS, ncol=len(SIZE_EXAMPLES),
                         frameon=True, title='Footprint (kg CO₂)',
                         title_fontsize=LEGEND_TITLE_SIZE, fontsize=LEGEND_TEXT_SIZE,
                         columnspacing=1.2)

    # Legend 3: Product letters
    product_labels = ['C = Car    E = Electricity    S = Steel',
                      'R = Scrap    I = Iron Ore    T = Services']
    product_handles = [plt.Line2D([0], [0], marker='', color='none') for _ in product_labels]

    legend3 = fig.legend(handles=product_handles, labels=product_labels, loc='lower right',
                         bbox_to_anchor=LEGEND3_POS, frameon=True,
                         title='Product', title_fontsize=LEGEND_TITLE_SIZE,
                         fontsize=LEGEND_TEXT_SIZE, handlelength=0, handletextpad=0)

    fig.add_artist(legend1)
    fig.add_artist(legend2)

    # ============= SAVE =============
    os.makedirs(output_dir, exist_ok=True)
    svg_path = os.path.join(output_dir, 'ape_faceted_dotplot.svg')
    plt.savefig(svg_path, bbox_inches='tight', format='svg')
    plt.close()

    print(f"Plot saved to {svg_path}")