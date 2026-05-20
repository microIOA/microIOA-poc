from collections import defaultdict

import torch

from data.core_data import PREFERENCE_WEIGHTS, \
    DEFAULT_WEIGHT, CROSS_PRODUCER_TOLERANCE, TARGET_PREMIUM_RATIOS, LOSS_WEIGHTS, \
    ENTITY_SOURCING_PREFERENCES, TARGET_PRICE_RANGES, TARGET_FINAL_DEMAND_RANGES, process_recipes, MIN_OP_COST_FACTOR, \
    FINAL_SOURCING_PREFERENCES, ENTITIES
from src.balance_microdata.utils.range import get_target_markup_ranges, get_target_fd_ranges


def compute_fd_per_product(imbalances_fd_prod):
    fd = {k: 0. for k in TARGET_FINAL_DEMAND_RANGES.keys()}
    # positive imbalances (production>consumption) parameterize supply to final-demand consumers
    # negative imbalances are clamped (final consumers do not sell products) - but will be heavily penalized in loss
    for (_, prod), imb in imbalances_fd_prod:
        fd[prod] = fd[prod] + imb
    return fd


def compute_physical_losses(origin_fractions, omega):
    imbalances_fd_prod_norm = omega.imbalances_fd_prod_norm
    imbalances_nfd_prod_norm = omega.imbalances_nfd_prod_norm
    imbalances_fd_prod = omega.imbalances_fd_prod

    mat_balance_loss_nonfd = torch.tensor(0.0)
    mat_balance_loss_fd = torch.tensor(0.0)
    pref_loss = torch.tensor(0.0)
    in_range_fd_loss = torch.tensor(0.0)

    # Compute material imbalances

    # On FD products, positive imbalance parameterizes 'supply to FD', negative imbalance is forbidden
    for imb in imbalances_fd_prod_norm.values():
        mat_balance_loss_fd = mat_balance_loss_fd + torch.nn.functional.relu(0.001-imb).pow(2)

    # On non-FD products, we want STRICT balance
    for imb in imbalances_nfd_prod_norm.values():
        mat_balance_loss_nonfd = mat_balance_loss_nonfd + torch.abs(imb).pow(1.5)

    # Additionally: FD range loss (less strict, has lower weight)
    # Compute FDs PER-PRODUCT

    fd_by_product = defaultdict(float)
    for (_, product), imb in imbalances_fd_prod.items():
        # during training, we allow imbalances to be <0 (rather than clamping), to penalize even more
        fd_by_product[product] = fd_by_product[product] + imb

    for product, prod_imb in fd_by_product.items():
        scaled_target_min, scaled_target_max = get_target_fd_ranges(product, 0.9)
        range_error = torch.nn.functional.relu(scaled_target_min - prod_imb) + \
                      torch.nn.functional.relu(prod_imb - scaled_target_max)
        in_range_fd_loss += range_error

    # calculate origin fractions for FD
    fd_by_product_seller = defaultdict(lambda: defaultdict(lambda: torch.tensor(0.0)))
    for (seller, product), imb in imbalances_fd_prod.items():
        fd_by_product_seller[product][seller] = torch.abs(imb)

    fd_origin_fractions = defaultdict(lambda: defaultdict(lambda: torch.tensor(0.0)))
    for product, seller_dict in sorted(fd_by_product_seller.items()):
        if seller_dict:  # always true or not ?
            total = sum(seller_dict.values())
            for seller, quantity in seller_dict.items():
                fd_origin_fractions[product][seller] = quantity / total

    # Preference penalty (L2)
    pref_dict = {**ENTITY_SOURCING_PREFERENCES, **{k: {'FINAL': v} for k, v in FINAL_SOURCING_PREFERENCES.items()}}
    for product, buyer_dict in pref_dict.items():
        for buyer, seller_dict in buyer_dict.items():
            if buyer == 'FINAL':
                fractions = fd_origin_fractions[product]
            else:
                fractions = origin_fractions[product][buyer]
            for seller, target_frac in seller_dict.items():
                if seller in fractions:
                    weight = PREFERENCE_WEIGHTS.get((product, buyer), DEFAULT_WEIGHT)
                    pref_loss = pref_loss + weight * (fractions[seller] - target_frac).pow(2)

    return {'mat_balance_loss_nonfd': mat_balance_loss_nonfd * LOSS_WEIGHTS['mat_balance_nfd'],
            'mat_balance_loss_fd': mat_balance_loss_fd * LOSS_WEIGHTS['mat_balance_fd'],
            'origin_pref_loss': pref_loss * LOSS_WEIGHTS['origin_pref_loss'],
            'in_range_fd_loss': in_range_fd_loss * LOSS_WEIGHTS['in_range_fd_loss']}


def get_WA(values, weights):
    return (values * weights).sum() / weights.sum()


def get_loss(prices, quantities, target_price):
    deviation = torch.abs(prices - target_price) / target_price

    excess_deviation = torch.nn.functional.relu(deviation - CROSS_PRODUCER_TOLERANCE)
    return get_WA(excess_deviation.pow(2), quantities)


def compute_monetary_losses(state, omega):
    """
    Balance loss: penalize entities outside their target markup ranges.

    Args:
        price_score_vars: dict of {(seller, product, buyer): price_score_as_tensor}
        omega: OmegaTensor (for get_balances method)
        entity_target_ranges: dict of {entity: (min_markup, max_markup)}

    Returns:
        torch.Tensor: total loss
    """
    price_score_vars = state.price_score_vars
    op_costs_vars = state.op_costs_vars

    # Get current data_eur (torch tensors)
    data_eur_torch = omega.compute_data_eur(price_score_vars, price_transform=torch.exp)

    # Get balances using omega's method
    res = omega.get_entity_balances(data_eur_torch)

    # ==================== 1. MARKUP LOSSES ====================
    # (penalize entities outside target markup range + (separately) penalize <0 markup heavily)
    pos_markup_loss = torch.tensor(0.0)
    in_range_markup_loss = torch.tensor(0.0)
    balance_details = {}

    for entity in ENTITIES:
        markup = res['markups'][entity]
        scaled_target_min, scaled_target_max = get_target_markup_ranges(entity, 0.9)
        range_error = torch.nn.functional.relu(scaled_target_min - markup) + \
                   torch.nn.functional.relu(markup - scaled_target_max)
        in_range_markup_loss = in_range_markup_loss + range_error

        # Heavy penalty for negative markup (or even < 0.5% to make sure it never actually reaches zero)
        pos_error = torch.nn.functional.relu(0.005 - markup)
        pos_markup_loss = pos_markup_loss + pos_error

        balance_details[entity] = {
            'markup': markup.item(),
            'target_min': scaled_target_min,
            'target_max': scaled_target_max,
            'pos_markup_loss': pos_error.item(),
            'in_range_markup_loss': range_error.item()
        }

    # ==================== 2. PRICE CONSISTENCY LOSS ====================
    price_consistency_loss = torch.tensor(0.0)

    # First, we need physical quantities for weighting
    data_phi = omega.data_phi

    # Build transaction structure adapted to calculating loss next
    # Structure: product -> seller -> {'prices': [], 'quantities': []}
    transactions_by_product_seller = defaultdict(lambda: defaultdict(lambda: {
        'prices': [],
        'quantities': []
    }))

    # Build the structure
    for (seller, product, buyer), price_score in price_score_vars.items():
        seller_data = transactions_by_product_seller[product][seller]
        price = torch.exp(price_score)
        seller_data['prices'].append(price)
        seller_data['quantities'].append(data_phi[(seller, product, buyer)])

    for product, transactions_by_seller in transactions_by_product_seller.items():
        all_sellers = set(transactions_by_seller.keys())
        # Get premium info (if any)
        premium_info = TARGET_PREMIUM_RATIOS.get(product, {})
        premium_seller, premium_ratio = next(iter(premium_info.items()), (None, None))
        # Get standard seller
        standard_sellers = all_sellers - {premium_seller} if premium_seller else all_sellers

        # For NON-PRIMARY products of premium/non-premium producers
        # (on which we impose no price premium) there can be two standard sellers.
        # In this case, group them.
        if len(standard_sellers) > 1:
            assert len(standard_sellers) == 2
            d1, d2 = transactions_by_seller.values()
            std_trans = {k: d1[k]+d2[k] for k in d1.keys()}
        else:
            std_trans = transactions_by_seller[next(iter(standard_sellers))]

        std_prices, quantities = torch.stack(std_trans['prices']), torch.stack(std_trans['quantities'])
        std_WA = get_WA(std_prices, quantities)
        loss_std = get_loss(std_prices, quantities, std_WA)
        price_consistency_loss = price_consistency_loss + loss_std

        # calculate loss on premium group (if any)
        if premium_seller:
            premium_trans = transactions_by_seller[premium_seller]
            prem_prices, prem_quantities = torch.stack(premium_trans['prices']), torch.stack(premium_trans['quantities'])
            loss_prem = get_loss(prem_prices, prem_quantities, std_WA * premium_ratio)
            price_consistency_loss = 2.0 * price_consistency_loss + loss_prem

    # ==================== 3. PRICE RANGE LOSS ====================
    price_range_loss = torch.tensor(0.0)

    for (seller, product, buyer), price_score in price_score_vars.items():
        price = torch.exp(price_score)
        min_price, max_price = TARGET_PRICE_RANGES.get(product, (0, float('inf')))

        # Penalize if outside reasonable range
        price_range_error = torch.nn.functional.relu(min_price - price) + \
                      torch.nn.functional.relu(price - max_price)
        price_range_loss = price_range_loss + price_range_error

    # ==================== 3. MIN OPERATING COSTS LOSS ====================
    # For realism, maintain a minimum (positive) operating cost on each process
    # the goal is to avoid negative values are realistically model processes, while allowing
    # more degrees of freedom for financial balance, target markups, and target FDs.
    min_op_cost_loss = torch.tensor(0.0)

    for process, log_op_cost in op_costs_vars.items():
        min_op_cost = process_recipes[process]['init_operating_costs'] / MIN_OP_COST_FACTOR
        min_op_cost_loss = min_op_cost_loss + torch.nn.functional.relu(min_op_cost - torch.exp(log_op_cost))


    return {
        'pos_markup_loss': pos_markup_loss * LOSS_WEIGHTS['pos_markup'],
        'in_range_markup_loss': in_range_markup_loss * LOSS_WEIGHTS['in_range_markup'],
        'price_consistency_loss': price_consistency_loss * LOSS_WEIGHTS['price_consistency'],
        'price_range_loss': price_range_loss * LOSS_WEIGHTS['in_range_price'],
        'min_op_cost_loss': min_op_cost_loss * LOSS_WEIGHTS['min_op_cost']
        }, balance_details