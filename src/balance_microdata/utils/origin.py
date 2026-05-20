import torch
from torch.nn import functional as F

from data.core_data import ENTITY_SOURCING_PREFERENCES, ALL_ENTITIES_WITH_FINAL


def get_origin_fractions_from_torch_var(trans_score_vars):
    return get_origin_fractions(trans_score_vars, **origin_fraction_dict_from_TORCH_VARIABLES)


def get_origin_fractions_from_python_scores(trans_score_vars):
    return get_origin_fractions(trans_score_vars, **origin_fraction_dict_from_PYTHON_RESULTS)


def get_origin_fractions(trans_vars, **fraction_args):
    # Flow fractions (already have string keys)
    origin_fractions = {}
    for product in ENTITY_SOURCING_PREFERENCES:  # does not include FD
        origin_fractions[product] = {}
        for buyer in ALL_ENTITIES_WITH_FINAL:
            fractions = get_fractions(
                trans_vars, product, buyer, **fraction_args
            )
            if fractions:
                origin_fractions[product][buyer] = {
                    seller: frac for seller, frac in fractions.items()
                }
    return origin_fractions


# args to use on get_fractions()
# depending on whether we use it on python values (such as recorded 'best variables')
# or on torch variable values (such as current variables)

origin_fraction_dict_from_PYTHON_RESULTS = {
    'presoftmax_scores_fn': torch.tensor,
    'postsoftmax_fn': lambda a: a.item()
}
origin_fraction_dict_from_TORCH_VARIABLES = {
    'presoftmax_scores_fn': torch.stack,
    'postsoftmax_fn': lambda a: a
}


def get_fractions(trans_vars, product, buyer,
                  presoftmax_scores_fn=torch.stack,
                  postsoftmax_fn=lambda a: a):
    # (****DEFAULT****): if trans_vars values are torch.tensor scalars,
    #                       - pass presoftmax_scores_fn=torch.stack
    # (otherwise):       if trans_vars values are python scalars,
    #                       - pass presoftmax_scores_fn=lambda torch.tensor
    scores = []
    sellers = []
    for (p, b, seller), score in trans_vars.items():
        if p == product and b == buyer:
            scores.append(score)
            sellers.append(seller)

    if not scores:
        return {}

    fractions = F.softmax(presoftmax_scores_fn(scores), dim=0)
    return {seller: postsoftmax_fn(frac_tensor) for seller, frac_tensor in zip(sellers, fractions)}
