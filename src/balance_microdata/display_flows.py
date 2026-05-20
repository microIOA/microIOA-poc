import math
from collections import defaultdict

import torch

from data.core_data import ALL_UNITS, TARGET_PREMIUM_RATIOS, LOSS_WEIGHTS, TARGET_PRICE_RANGES, \
    process_recipes, MIN_OP_COST_FACTOR, TARGET_FINAL_DEMAND_RANGES


def _analyze_prices(price_score_vars):
    """
    Simple helper to analyze prices.
    Returns formatted lines for printing.
    """
    # Group prices by product and seller
    prices_by_product_seller = defaultdict(lambda: defaultdict(list))

    for (seller, product, buyer), log_price in price_score_vars.items():
        price = torch.exp(log_price).item()
        prices_by_product_seller[product][seller].append(price)

    lines = []

    for product, seller_prices in sorted(prices_by_product_seller.items()):
        unit = ALL_UNITS.get(product, 'unit')
        price_min, price_max = TARGET_PRICE_RANGES.get(product, (0, float('inf')))
        lines.append(f"\n{product} ({unit}) [Target {price_min:.0f}-{price_max:.0f} EUR/{unit}]:")

        # Calculate standard average for premium comparison
        premium_info = TARGET_PREMIUM_RATIOS.get(product, {})
        standard_sellers = [s for s in seller_prices.keys() if s not in premium_info]

        # Calculate standard average if there are standard sellers
        standard_avg = None
        if standard_sellers:
            std_prices = []
            for seller in standard_sellers:
                std_prices.extend(seller_prices[seller])
            if std_prices:
                standard_avg = sum(std_prices) / len(std_prices)

        for seller, prices in sorted(seller_prices.items()):
            avg_price = sum(prices) / len(prices)
            price_range = f"{min(prices):.1f}-{max(prices):.1f}" if len(prices) > 1 else "1 buyer"

            # Check price range
            in_range = price_min <= avg_price <= price_max
            range_status = "✓" if in_range else "✗"

            line = f"  {seller:20}: {avg_price:7.1f} EUR/{unit:8} ({price_range}) {range_status}"

            # Check if premium expected
            if seller in premium_info:
                expected_ratio = premium_info[seller]
                if standard_avg is not None and standard_avg > 0:
                    actual_ratio = avg_price / standard_avg
                    ratio_diff = (actual_ratio - expected_ratio) / expected_ratio * 100
                    premium_status = "✓" if abs(ratio_diff) < 10 else "✗"
                    line += f" [Premium: {actual_ratio:.2f}x vs {expected_ratio:.2f}x, diff: {ratio_diff:+.1f}% {premium_status}]"
                else:
                    line += f" [Premium expected: {expected_ratio:.2f}x]"

            lines.append(line)

    return lines


def print_state(step, loss, phi_losses, mon_losses, mon_balance_details,
                imbalances_fd_prod, imbalances_fd_prod_norm, imbalances_nfd_prod, imbalances_nfd_prod_norm,
                lr, price_score_vars, op_costs_vars, data_phi, all_scales=None, origin_fractions=None):

    # ========== LOSSES ==========
    print("\n" + "=" * 60)
    print("LOSSES")
    print("=" * 60)

    # Print physical losses (UNWEIGHTED / WEIGHTED)
    print("\nPHYSICAL LOSSES:")
    print(f"  {'Loss Type':30} {'Unweighted':>14} {'Weighted':>14}")
    print(f"  {'-' * 30} {'-' * 14} {'-' * 14}")

    unweighted_nonfd = phi_losses['mat_balance_loss_nonfd'].item() / max(LOSS_WEIGHTS['mat_balance_nfd'], 1e-6)
    unweighted_fd = phi_losses['mat_balance_loss_fd'].item() / max(LOSS_WEIGHTS['mat_balance_fd'], 1e-6)
    unweighted_pref = phi_losses['origin_pref_loss'].item() / max(LOSS_WEIGHTS['origin_pref_loss'], 1e-6)
    unweighted_fd_range = phi_losses['in_range_fd_loss'].item() / max(LOSS_WEIGHTS['in_range_fd_loss'], 1e-6)

    print(f"  Material balance (non-FD)  {unweighted_nonfd:14.6f} {phi_losses['mat_balance_loss_nonfd'].item():14.6f}")
    print(f"  Material balance (FD)      {unweighted_fd:14.6f} {phi_losses['mat_balance_loss_fd'].item():14.6f}")
    print(f"  Preference loss            {unweighted_pref:14.6f} {phi_losses['origin_pref_loss'].item():14.6f}")
    print(f"  FD range loss              {unweighted_fd_range:14.6f} {phi_losses['in_range_fd_loss'].item():14.6f}")

    # Print monetary losses (UNWEIGHTED / WEIGHTED)
    print("\nMONETARY LOSSES:")
    print(f"  {'Loss Type':30} {'Unweighted':>14} {'Weighted':>14}")
    print(f"  {'-' * 30} {'-' * 14} {'-' * 14}")

    unweighted_pos_markup = mon_losses['pos_markup_loss'].item() / max(LOSS_WEIGHTS['pos_markup'], 1e-6)
    unweighted_markup_range = mon_losses['in_range_markup_loss'].item() / max(LOSS_WEIGHTS['in_range_markup'], 1e-6)
    unweighted_consistency = mon_losses['price_consistency_loss'].item() / max(LOSS_WEIGHTS['price_consistency'], 1e-6)
    unweighted_price_range = mon_losses['price_range_loss'].item() / max(LOSS_WEIGHTS['in_range_price'], 1e-6)

    print(f"  Positive markup loss       {unweighted_pos_markup:14.6f} {mon_losses['pos_markup_loss'].item():14.6f}")
    print(
        f"  Markup range loss          {unweighted_markup_range:14.6f} {mon_losses['in_range_markup_loss'].item():14.6f}")
    print(
        f"  Price Consistency loss     {unweighted_consistency:14.6f} {mon_losses['price_consistency_loss'].item():14.6f}")
    print(f"  Price range loss           {unweighted_price_range:14.6f} {mon_losses['price_range_loss'].item():14.6f}")

    # ========== OPERATING COSTS ANALYSIS ==========
    print("\n" + "=" * 60)
    print("OPERATING COSTS PER PROCESS (EUR per unit scale)")
    print("=" * 60)

    # Group by entity for easier reading
    from collections import defaultdict
    entity_processes = defaultdict(list)

    # First, collect all processes per entity
    for (entity, process) in all_scales.keys():
        entity_processes[entity].append(process)

    for entity in sorted(entity_processes.keys()):
        print(f"\n{entity}:")
        for process in sorted(entity_processes[entity]):
            if process in op_costs_vars:
                op_cost = torch.exp(op_costs_vars[process]).item()
                min_cost = process_recipes[process].get('init_operating_costs', 0) / MIN_OP_COST_FACTOR

                # Calculate scale for context
                scale = all_scales[(entity, process)].item()
                total_op_cost = op_cost * scale

                # Check if above minimum
                above_min = op_cost >= min_cost * 0.99  # Small tolerance
                status = "✓" if above_min else "✗"

                print(f"  {process:25}: {op_cost:8.2f} EUR/scale (min: {min_cost:.2f}) "
                      f"× scale {scale:7.3f} = {total_op_cost:8.1f} EUR total {status}")

    # ========== ENTITY MARKUPS ==========
    print("\n" + "=" * 60)
    print("ENTITY MARKUPS")
    print("=" * 60)

    from src.balance_microdata.utils.range import get_target_markup_ranges

    for entity, details in mon_balance_details.items():
        markup_pct = details['markup'] * 100
        target_min, target_max = get_target_markup_ranges(entity, 1.0)
        in_range = target_min <= details['markup'] <= target_max
        range_status = "✓" if in_range else "✗"

        # Status for positive markup (≥0.5%)
        pos_status = "✓" if markup_pct >= 0.5 else "✗"

        print(
            f"  {entity:20}: {markup_pct:6.2f}% (target: {target_min * 100:.1f}-{target_max * 100:.1f}%) {range_status} pos:{pos_status}")

    # ========== PRICE ANALYSIS ==========
    print("\n" + "=" * 60)
    print("PRICE ANALYSIS (EUR/unit)")
    print("=" * 60)

    for line in _analyze_prices(price_score_vars):
        print(line)

    # ========== FINAL DEMAND ANALYSIS ==========
    print("\n" + "=" * 60)
    print("FINAL DEMAND ANALYSIS")
    print("=" * 60)

    # Print FD values summary (positive = supply to FD, negative = forbidden)
    print("\nFINAL DEMAND VALUES (positive = supply to FD customers, negative = forbidden):")
    fd_by_product = defaultdict(float)

    for (seller, product), imb in imbalances_fd_prod.items():
        imb_val = imb.item() if hasattr(imb, 'item') else imb
        imb_norm = imbalances_fd_prod_norm[(seller, product)]
        imb_norm_val = imb_norm.item() if hasattr(imb_norm, 'item') else imb_norm
        fd_by_product[product] += imb_val
        unit = ALL_UNITS.get(product, 'unit')
        print(f"  {seller:15} → {product:10}: {imb_val:8.5f} {unit} (norm: {imb_norm_val:.4f})")


    # Show FD totals by product with range status
    print("\nFD TOTALS BY PRODUCT:")
    print(f"  {'Product':10} {'Total':>12} {'Target Range':>20} {'Status':>6}")
    print(f"  {'-' * 10} {'-' * 12} {'-' * 20} {'-' * 6}")

    for product, total in fd_by_product.items():
        unit = ALL_UNITS.get(product, 'unit')
        if product in TARGET_FINAL_DEMAND_RANGES:
            min_fd, max_fd = TARGET_FINAL_DEMAND_RANGES[product]
            in_range = min_fd <= total <= max_fd
            status = "✓" if in_range else "✗"
            print(f"  {product:10} {total:12.5f} {unit:5}   {min_fd:5.1f}-{max_fd:5.1f} {unit:5}   {status:>4}")
        else:
            print(f"  {product:10} {total:12.5f} {unit:5}   {'(no target)':>20}")

    # ========== NON-FD IMBALANCES ANALYSIS ==========
    print("\n" + "=" * 60)
    print("NON-FD IMBALANCES ANALYSIS")
    print("=" * 60)

    # Print non-FD imbalances summary
    nfd_count = len(imbalances_nfd_prod)
    nfd_abs_total = 0

    # Calculate average with units context
    for (seller, product), imb_norm in imbalances_nfd_prod_norm.items():
        imb_norm_val = imb_norm.item() if hasattr(imb_norm, 'item') else imb_norm
        nfd_abs_total += abs(imb_norm_val)

    avg_nfd_imbalance = nfd_abs_total / max(1, nfd_count)
    status = "✓" if avg_nfd_imbalance < 0.001 else "✗"

    print(f"  Avg |normalized imbalance|: {avg_nfd_imbalance:.8f} {status}")
    print(f"  Total products: {nfd_count}")

    # Show worst imbalances
    if nfd_count > 0:
        print("\n  Imbalances:")
        imbalances_sorted = sorted(imbalances_nfd_prod_norm.items(),
                       key=lambda x: abs(x[1].item() if hasattr(x[1], 'item') else x[1]),
                       reverse=True)
        for (seller, product), imb_norm in imbalances_sorted:
            imb_norm_val = imb_norm.item() if hasattr(imb_norm, 'item') else imb_norm
            imb_abs = imbalances_nfd_prod[(seller, product)]
            imb_abs_val = imb_abs.item() if hasattr(imb_abs, 'item') else imb_abs
            unit = ALL_UNITS.get(product, 'unit')
            print(f"    {seller:15} → {product:10}: {imb_abs_val:8.5f} {unit} (norm: {imb_norm_val:.4f})")

    # ========== ORIGIN FRACTIONS ==========
    if origin_fractions:
        print("\n" + "=" * 60)
        print("ORIGIN FRACTIONS")
        print("=" * 60)

        # Show only key fractions (non-zero, non-trivial)
        for product, buyer_dict in origin_fractions.items():
            for buyer, seller_dict in buyer_dict.items():
                if len(seller_dict) > 1 or list(seller_dict.values())[0] != 1.0:
                    print(f"\n{product} → {buyer}:")
                    for seller, frac in seller_dict.items():
                        print(f"  {seller:20}: {frac:7.4f}")

        # ========== FINAL DEMAND ORIGIN FRACTIONS ==========
        print("\n" + "=" * 60)
        print("FINAL DEMAND ORIGIN FRACTIONS (from FD values)")
        print("=" * 60)

        # Calculate FD origin fractions from FD values
        fd_by_product_seller = defaultdict(lambda: defaultdict(float))

        for (seller, product), imb in imbalances_fd_prod.items():
            if imb > 0:  # Only positive imbalances represent supply to FD
                fd_by_product_seller[product][seller] = imb.item() if hasattr(imb, 'item') else imb

        # Print FD origin fractions
        for product, seller_dict in sorted(fd_by_product_seller.items()):
            if seller_dict and len(seller_dict.values()) > 1:
                total_fd = sum(seller_dict.values())
                if total_fd > 0:
                    print(f"\n{product} → FINAL (Total: {total_fd:.3f} {ALL_UNITS.get(product, 'unit')}):")
                    for seller, quantity in sorted(seller_dict.items()):
                        fraction = quantity / total_fd
                        print(f"  {seller:20}: {fraction:7.4f}")


def print_complete_state(step, loss, phi_losses, mon_losses, mon_balance_details,
                         imbalances_fd_prod, imbalances_fd_prod_norm,
                         imbalances_nfd_prod, imbalances_nfd_prod_norm, lr,
                         price_score_vars, op_costs_vars, data_phi,
                         all_scales=None, origin_fractions=None):
    """Complete state printing including raw data."""

    # 1. First print the regular summary
    print_state(step, loss, phi_losses, mon_losses, mon_balance_details,
                imbalances_fd_prod, imbalances_fd_prod_norm,
                imbalances_nfd_prod, imbalances_nfd_prod_norm, lr,
                price_score_vars, op_costs_vars, data_phi,
                all_scales, origin_fractions)

    # 2. ADD DIRECT EMISSIONS SUMMARY (simple, non-allocated)
    print("\n" + "=" * 60)
    print("DIRECT CO2 EMISSIONS BY ENTITY")
    print("=" * 60)

    # Calculate direct CO2 from production
    entity_co2 = defaultdict(float)
    total_co2 = 0.0

    for (entity, process), scale in all_scales.items():
        if hasattr(scale, 'item'):
            scale_val = scale.item()
        else:
            scale_val = scale

        recipe = process_recipes[process]
        if 'environment' in recipe and 'CO2' in recipe['environment']:
            co2 = scale_val * recipe['environment']['CO2']
            entity_co2[entity] += co2
            total_co2 += co2

    print(f"\nTotal direct CO2 emissions: {total_co2:,.1f} kg CO2-eq")
    print("\nBreakdown by entity:")
    print(f"  {'Entity':20} {'kg CO2-eq':>15} {'Share':>10}")
    print(f"  {'-' * 20} {'-' * 15} {'-' * 10}")

    for entity, co2 in sorted(entity_co2.items(), key=lambda x: x[1], reverse=True):
        share = (co2 / total_co2) * 100 if total_co2 > 0 else 0
        print(f"  {entity:20} {co2:15,.1f} {share:9.1f}%")

    # 2. RAW DATA FOR REPRODUCIBILITY
    print("\n" + "=" * 60)
    print("RAW DATA FOR REPRODUCIBILITY")
    print("=" * 60)

    # A. ALL PROCESS SCALES
    print("\nPROCESS SCALES:")
    for (entity, process), scale in sorted(all_scales.items()):
        scale_val = scale.item() if hasattr(scale, 'item') else scale
        # Show what 1 unit scale produces
        recipe = process_recipes[process]
        outputs_desc = []
        for product, coeff in recipe.get('outputs', {}).items():
            unit = ALL_UNITS.get(product, 'unit')
            total = coeff * scale_val
            outputs_desc.append(f"{total:.2f} {unit} {product}")

        output_str = " + ".join(outputs_desc) if outputs_desc else "no outputs"
        print(f"  {entity:20} - {process:25}: scale {scale_val:8.4f} → {output_str}")

    # B. ALL PHYSICAL TRANSACTIONS
    print("\nPHYSICAL TRANSACTIONS:")
    for (seller, product, buyer), quantity in sorted(data_phi.items()):
        q_val = quantity.item() if hasattr(quantity, 'item') else quantity
        unit = ALL_UNITS.get(product, 'unit')
        print(f"  {seller:15} → {buyer:15} : {product:10} = {q_val:12.6f} {unit}")

    # C. INDIVIDUAL PRICES
    print("\nINDIVIDUAL TRANSACTION PRICES:")
    for (seller, product, buyer), log_price in sorted(price_score_vars.items()):
        price = torch.exp(log_price).item() if hasattr(log_price, 'item') else math.exp(log_price)
        quantity = data_phi.get((seller, product, buyer), 0)
        q_val = quantity.item() if hasattr(quantity, 'item') else quantity
        if q_val > 0:
            unit = ALL_UNITS.get(product, 'unit')
            print(f"  {seller:15} → {buyer:15} : {product:10} = {price:8.2f} EUR/{unit}")

    # D. OPERATING COSTS PER PROCESS WITH CORRECT UNITS
    print("\nOPERATING COSTS PER PROCESS:")
    for process, log_cost in sorted(op_costs_vars.items()):
        cost = torch.exp(log_cost).item() if hasattr(log_cost, 'item') else math.exp(log_cost)
        # Determine the unit: what does 1 unit scale produce?
        recipe = process_recipes[process]
        main_output = next(iter(recipe.get('outputs', {}).keys()), None)
        if main_output:
            unit = ALL_UNITS.get(main_output, 'unit')
            # Get output coefficient
            output_coeff = recipe['outputs'][main_output]
            if output_coeff > 0:
                # Cost per unit of output
                cost_per_output = cost / output_coeff
                print(f"  {process:25}: {cost:8.2f} EUR/scale = {cost_per_output:8.2f} EUR/{unit}")
            else:
                print(f"  {process:25}: {cost:8.2f} EUR/scale")
        else:
            print(f"  {process:25}: {cost:8.2f} EUR/scale")