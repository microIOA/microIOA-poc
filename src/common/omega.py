import math
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List, Union
import numpy as np
import xarray as xr
import torch

from data.core_data import process_recipes, ENTITIES
from src.balance_microdata.utils.scale import compute_imbalances


@dataclass
class OmegaTensor:
    """
    Represents the transaction network Ω in μIOA framework.

    Stores both physical and monetary transaction data.
    Core format: sparse dict {(seller, product, buyer): quantity}
    """
    # Core data structures
    data_phi: Dict[Tuple[str, str, str], Union[float, torch.Tensor]]  # Physical quantities, tensor during optim
    data_eur: Dict[Tuple[str, str, str], float]  # Monetary values (EUR), initialized after optim

    # operating costs (cost of primary inputs=compensation+depreciation) = part of value added
    # - NOT part of Ω (normally part of Π: split over entity outputs)
    # But we need it for entity-level monetary balance so we optionally include it here (per entity)
    operating_costs: Dict[str, Union[float, torch.Tensor]] = None  # entity -> quantity
    # input is always 'employees', product is always 'labor'

    imbalances_fd_prod: Dict[Tuple[str, str], Union[float, torch.Tensor]] = None
    imbalances_fd_prod_norm: Dict[Tuple[str, str], Union[float, torch.Tensor]] = None
    imbalances_nfd_prod: Dict[Tuple[str, str], Union[float, torch.Tensor]] = None
    imbalances_nfd_prod_norm: Dict[Tuple[str, str], Union[float, torch.Tensor]] = None

    # Metadata
    traded_products: List[str] = field(default_factory=list)

    # Dense representation
    dense_phi: Optional[xr.DataArray] = None
    dense_eur: Optional[xr.DataArray] = None

    @classmethod
    def from_scales_and_origins(cls,
                                all_scales: Dict[str, Union[float, torch.Tensor]],
                                origin_fractions: Dict[str, Dict[str, Dict[str, Union[float, torch.Tensor]]]],
                                op_costs: Dict[str, Union[float, torch.Tensor]]
                                ) -> 'OmegaTensor':
        """
        Construct Omega tensor from physical optimization results:
        dict values are either python values (after optim) or torch variables (during optimization).

        Args:
            all_scales: {(entity,process): scale} - process operating scales, including children
            origin_fractions: {product: {buyer: {seller: fraction}}} - sourcing fractions
            op_costs: {process: operating_cost} - operating costs

        Returns:
            OmegaTensor with physical transactions (data_phi)
            Monetary transactions (data_eur) will be empty initially
            Value Added per entity (value_added) - not strictly part of Omega
                but required for entity-level monetary balance

        We need it here to create balanced data.
        """
        data_phi = {}
        operating_costs = {}  # Separate from Ω
        traded_products = set()

        # ==================== Helper function ====================
        def add_transactions(buyer: str,
                             product: str,
                             total_quantity: Union[float, torch.Tensor],
                             sellers_dict: Dict[str, float]) -> None:
            """
            Add transactions to data_phi for a given buyer, product, and total quantity.
            Distributes total_quantity among sellers according to fractions in sellers_dict.
            """
            for seller, fraction in sellers_dict.items():
                if fraction > 0.:
                    transaction_quantity = total_quantity * fraction
                    key = (seller, product, buyer)
                    data_phi[key] = data_phi.get(key, 0.0) + transaction_quantity
                    traded_products.add(product)

        # ==================== STEP 1: Build data_phi from transactions ====================
        # Process each entity-process pair (buyers)
        for (entity, process), scale in all_scales.items():

            recipe = process_recipes[process]

            # Check all inputs of this process
            for input_product, input_coeff in recipe.get('inputs', {}).items():
                # Get input type (internal vs external) - only external inputs correspond to transactions
                if recipe['input_type'][input_product] == 'external':
                    total_input_quantity = scale * input_coeff
                    # Get sellers for this product
                    sellers_dict = origin_fractions[input_product][entity]
                    add_transactions(entity, input_product, total_input_quantity, sellers_dict)

            # Process operating costs = labor and capital
            lc_quantity = scale * op_costs[process]
            operating_costs[entity] = operating_costs.get(entity, 0.0) + lc_quantity

        # ==================== STEP 2: Add final demand transactions ====================
        imbalances = compute_imbalances(all_scales, origin_fractions)
        imbalances_fd_prod, imbalances_nfd_prod = imbalances['raw']
        imbalances_fd_prod_norm, imbalances_nfd_prod_norm = imbalances['norm']

        for (seller, product), imb in imbalances_fd_prod.items():
            key = (seller, product, 'FINAL')
            # These are UNCLAMPED imbalances: can be <0 when un-optimized.
            # This is OK for OPTIM - as long as the final solution is all >0.
            # relu = torch.nn.functional.relu if isinstance(imb, torch.Tensor) else lambda a: max(0, a)
            data_phi[key] = data_phi.get(key, 0.0) + imb # + relu(imb)
            traded_products.add(product)

        # ==================== STEP 3: Create OmegaTensor ====================
        return cls(
            data_phi=data_phi,
            data_eur={},  # Empty until pricing
            operating_costs=operating_costs,
            imbalances_fd_prod=imbalances_fd_prod,
            imbalances_fd_prod_norm=imbalances_fd_prod_norm,
            imbalances_nfd_prod=imbalances_nfd_prod,
            imbalances_nfd_prod_norm=imbalances_nfd_prod_norm,
            traded_products=list(traded_products)
        )

    def compute_data_eur(self,
                         prices: Dict[Tuple[str, str, str], Union[float, torch.Tensor]],
                         price_transform=lambda x: x
                         ) -> Dict[Tuple[str, str, str], Union[float, torch.Tensor]]:
        """
        Compute data_eur from prices (doesn't mutate self).
        Can be used either on log_prices (pass exp as price transform) or R+ prices.
        """
        data_eur = {}
        for (seller, product, buyer), quantity in self.data_phi.items():
            price = price_transform(prices[(seller, product, buyer)])
            data_eur[(seller, product, buyer)] = price * quantity

        return data_eur

    def apply_prices_scores(self, prices_scores: Dict[Tuple[str, str, str], float]) -> None:
        """
        Apply price scores to populate data_eur (mutates self).
        """
        self.data_eur = self.compute_data_eur(prices_scores, price_transform=math.exp)

    def get_entity_balances(self, data_eur=None):
        """
        Calculate entity monetary balances and markup percentages.
        Works with either torch.tensor or float values in data_eur

        Balances: Revenue - Purchases - OperatingCosts
        Markup: (Revenue - Purchases) / OperatingCosts - 1
        """
        if data_eur is None:
            data_eur = self.data_eur

        # Initialize dictionaries (exclude 'FINAL')
        revenues = {entity: 0. for entity in ENTITIES}
        purchases = {entity: 0. for entity in ENTITIES}

        # Sum up revenues and purchases
        for (seller, product, buyer), value in data_eur.items():
            assert seller != 'FINAL' and seller in revenues
            revenues[seller] = revenues[seller] + value

            if buyer != 'FINAL':
                assert buyer in purchases
                purchases[buyer] = purchases[buyer] + value

        # Calculate results
        balances = {}
        markups = {}

        for entity in ENTITIES:
            op_cost = self.operating_costs.get(entity)
            assert op_cost != 0

            # Balance = Revenue - Purchases - OperatingCosts
            total_costs = purchases[entity] + op_cost
            balance = revenues[entity] - total_costs
            balances[entity] = balance
            # Markup = (Revenue - Total_Costs) / Total_Costs
            markup = (revenues[entity] - total_costs) / total_costs
            markups[entity] = markup

        return {
            'revenues': revenues,
            'purchases': purchases,
            'operating_costs': self.operating_costs,
            'balances': balances,
            'markups': markups,
        }

    def to_plain_types(self):
        """
        Convert all torch tensors to plain Python types (float, numpy arrays).
        """

        def _convert(value):
            if isinstance(value, torch.Tensor):
                return value.item() if value.numel() == 1 else value.detach().numpy()
            return value

        # Convert core data
        self.data_phi = {k: _convert(v) for k, v in self.data_phi.items()}
        self.data_eur = {k: _convert(v) for k, v in self.data_eur.items()}
        self.operating_costs = {k: _convert(v) for k, v in self.operating_costs.items()}

        # Convert imbalance dicts
        self.imbalances_fd_prod = {k: _convert(v) for k, v in self.imbalances_fd_prod.items()}
        self.imbalances_fd_prod_norm = {k: _convert(v) for k, v in self.imbalances_fd_prod_norm.items()}
        self.imbalances_nfd_prod = {k: _convert(v) for k, v in self.imbalances_nfd_prod.items()}
        self.imbalances_nfd_prod_norm = {k: _convert(v) for k, v in self.imbalances_nfd_prod_norm.items()}

        return self

    def to_dense(self):
        """
        Build dense Omega_{IJK} : seller_entities * products * buyer_entities (including FD).
        Naive implem, sufficient for now.
        """
        assert self.data_eur is not None
        shape = (len(ENTITIES), len(self.traded_products), len(ENTITIES) + 1)

        def init_omega_zeros():
            return xr.DataArray(
            np.zeros(shape),
            dims=['I', 'J', 'K'],
            coords={
                'I': ENTITIES,
                'J': self.traded_products,
                'K': ENTITIES + ['FINAL']
            }
        )

        self.to_plain_types()
        self.dense_phi = init_omega_zeros()
        self.dense_eur = init_omega_zeros()

        # go through all data and fill at adequate index in self.dense_phi and self.dense_eur
        for origin_dict, dest_tensor in zip(
                [self.data_phi, self.data_eur], [self.dense_phi, self.dense_eur]):
            for (seller, product, buyer), quantity in origin_dict.items():
                dest_tensor.loc[{'I': seller, 'J': product, 'K': buyer}] = quantity
