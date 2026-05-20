from data.core_data import TARGET_MARKUPS, TARGET_FINAL_DEMAND_RANGES


def get_target_markup_ranges(entity, fraction=0.9):
    """
    Get markup target range for an entity, optionally scaled to a fraction of the full range.

    Args:
        entity: Entity name
        fraction: Fraction of the full range to return (0.0 to 1.0)
                 1.0 = full range, 0.8 = middle 80% (10% margin on each side)

    Returns:
        (min_markup, max_markup) tuple
    """
    # Find matching pattern
    matching_patterns = [(min_val, max_val) for pattern, (min_val, max_val)
                         in TARGET_MARKUPS.items() if pattern in entity]
    assert len(matching_patterns) == 1
    full_min, full_max = matching_patterns[0]

    return scaled_range(full_min, full_max, fraction)


def get_target_fd_ranges(product, fraction=0.9):
    full_min, full_max = TARGET_FINAL_DEMAND_RANGES[product]
    return scaled_range(full_min, full_max, fraction)


def scaled_range(full_min, full_max, fraction):
    assert 0.0 <= fraction <= 1.0
    range_width = full_max - full_min
    margin = range_width * (1 - fraction) / 2
    scaled_min = full_min + margin
    scaled_max = full_max - margin
    return scaled_min, scaled_max