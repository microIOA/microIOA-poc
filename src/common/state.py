import math

import torch

from src.common.omega import OmegaTensor
from data.core_data import INITIAL_SCALES, ENTITY_SOURCING_PREFERENCES, ENTITY_PROCESS_PAIRS, \
    process_recipes, TARGET_PRICE_RANGES, FINAL_SOURCING_PREFERENCES
from src.balance_microdata.utils.scale import compute_all_scales, get_op_costs_from_torch_vars
from src.balance_microdata.utils.origin import get_origin_fractions_from_torch_var


class EconomyState:
    def __init__(self):
        # 1. Store ALL learnable parameters
        self.process_score_vars = {}  # log scales
        self.trans_score_vars = {}  # log sourcing scores
        self.op_costs_vars = {} # log operating scores
        self.price_score_vars = {}  # log prices

        # 2. Initialize them (from core_data)
        self._init_parameters()

    def _init_parameters(self):
        # ============  Physical variables ===========================
        self.process_score_vars = {}
        for (entity, process), init_val in INITIAL_SCALES.items():
            self.process_score_vars[(entity, process)] = torch.tensor(math.log(init_val), requires_grad=True)

        self.trans_score_vars = {}
        for product, buyer_dict in ENTITY_SOURCING_PREFERENCES.items():
            for buyer, seller_dict in buyer_dict.items():
                for seller, target_frac in seller_dict.items():
                    self.trans_score_vars[(product, buyer, seller)] = torch.tensor(math.log(target_frac), requires_grad=True)

        # ============ Price variables==== ===============
        # Per-process operation costs
        for process, recipe in process_recipes.items():
            self.op_costs_vars[process] = torch.tensor(
                math.log(recipe['init_operating_costs']), requires_grad=True
            )

        # We need to know all allowed transactions (we use one price param per transaction)
        all_transaction_keys = []
        # Process each entity-process pair (buyers)
        for entity, process in ENTITY_PROCESS_PAIRS:
            recipe = process_recipes[process]
            for input_product in recipe.get('inputs', {}).keys():
                # Get input type (internal vs external) - only external inputs correspond to transactions
                if recipe['input_type'][input_product] == 'external':
                    # allowed sellers are defined in ENTITY_SOURCING_PREFERENCES
                    for seller in ENTITY_SOURCING_PREFERENCES[input_product][entity].keys():
                        all_transaction_keys.append((seller, input_product, entity))
        # also need final demand price params
        for input_product, pref_per_seller in FINAL_SOURCING_PREFERENCES.items():
            for seller in pref_per_seller.keys():
                all_transaction_keys.append((seller, input_product, 'FINAL'))

        self.price_score_vars = {}
        for (seller, product, buyer) in all_transaction_keys:
            # Init with common price
            min_p, max_p = TARGET_PRICE_RANGES[product]
            base_price = (min_p + max_p) / 2.
            self.price_score_vars[(seller, product, buyer)] = torch.tensor(
                math.log(base_price),
                requires_grad=True
            )

    def forward(self):
        # Recompute all derived variables from torch variables
        all_scales = compute_all_scales(self.process_score_vars, transform=lambda a: torch.exp(a))
        origin_fractions = get_origin_fractions_from_torch_var(self.trans_score_vars)
        op_costs = get_op_costs_from_torch_vars(self.op_costs_vars)
        omega = OmegaTensor.from_scales_and_origins(all_scales, origin_fractions, op_costs)

        return all_scales, origin_fractions, omega

    def get_parameters(self):
        """Return all parameters for optimizer"""
        params = []
        params.extend(self.process_score_vars.values())
        params.extend(self.trans_score_vars.values())
        params.extend(self.price_score_vars.values())
        params.extend(self.op_costs_vars.values())
        return params

    def save(self, filepath):
        """
        Save state parameters using torch.save() for maximum compatibility.
        """
        state_dict = {
            'process_score_vars': {k: v.detach().cpu()
                                   for k, v in self.process_score_vars.items()},
            'trans_score_vars': {k: v.detach().cpu()
                                 for k, v in self.trans_score_vars.items()},
            'op_costs_vars': {k: v.detach().cpu()
                              for k, v in self.op_costs_vars.items()},
            'price_score_vars': {k: v.detach().cpu()
                                 for k, v in self.price_score_vars.items()}
        }
        torch.save(state_dict, filepath, _use_new_zipfile_serialization=True)

    @classmethod
    def load(cls, filepath):
        """
        Load state parameters with torch.load().

        Args:
            filepath: Path to saved .pt file
        Returns:
            EconomyState instance with frozen parameters
        """
        # Load with explicit map_location for cross-device compatibility
        torch.serialization.add_safe_globals([dict, tuple, torch.Tensor])
        state_dict = torch.load(filepath, map_location='cpu')

        # Create instance without running __init__
        instance = cls.__new__(cls)

        # Reconstruct with requires_grad=False for analysis
        instance.process_score_vars = {
            k: v.clone().requires_grad_(False)
            for k, v in state_dict['process_score_vars'].items()
        }
        instance.trans_score_vars = {
            k: v.clone().requires_grad_(False)
            for k, v in state_dict['trans_score_vars'].items()
        }
        instance.op_costs_vars = {
            k: v.clone().requires_grad_(False)
            for k, v in state_dict['op_costs_vars'].items()
        }
        instance.price_score_vars = {
            k: v.clone().requires_grad_(False)
            for k, v in state_dict['price_score_vars'].items()
        }

        return instance

