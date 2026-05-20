"""
================================================================================
ECONOMY BALANCING PROBLEM & SOLUTION (PROCESS-LEVEL)
================================================================================

OBJECTIVE:
A/ Generate balanced physical-unit micro-data for μIOA demonstration by determining:
1. PROCESS SCALES: x[entity,proc] ≥ 0 (how much each unit process operates)
2. ENTITY-LEVEL SOURCING FRACTIONS: Λ[product, buyer, seller] ∈ [0,1]

B/ Generate consistent prices for EXTERNAL transactions given validated physical flows.
Transforms physical Ω (data_phi) into monetary Ω (data_eur) by finding prices that
respect economic viability, market patterns, and business constraints.

OPTIMIZED VARIABLES:
A/ Physical:
- log_x[entity, parent_proc] ∈ ℝ: Log of scale for parent processes
- score[product, buyer, seller] ∈ ℝ: Raw sourcing scores at ENTITY level
B/ Monetary:
- log_price[seller, product, buyer] ∈ ℝ: Log prices for inter-entity transactions
- log_op_cost[process] ∈ ℝ: Log operating cost for each process. Helps achieve equal entity margins.

############### PHYSICAL SIDE ###################

DERIVED QUANTITIES:
Physical:
- x[entity, proc] = exp(log_x[entity, proc]) for parent processes
- x[entity, child_proc] = x[entity, parent] × coupling (for child processes)
- Λ[p, b_entity, s] ∈ [0,1]: Entity-level sourcing fractions via SOFTMAX:
    Λ[p, b_entity, s] = exp(score[p,b_entity,s]) / Σ_{s'∈S(p,b_entity)} exp(score[p,b_entity,s'])

PROCESS-LEVEL TRANSACTION FLOWS:
For each possible transaction (seller_entity → process_to, product p):
    quantity[p, proc_to, seller] = Λ[p, entity_of(proc_to), seller] × x[proc_to] × input_coeff[proc_to, p]
Including final demand transactions:
    quantity[p, 'FINAL', seller] = Λ[p, 'FINAL', seller] × FINAL_DEMAND[p]

KEY CONSTRAINTS:
1. HARD: MARKET CLEARING (material balance):
     For each producer process 'proc_from' and product p:
         PRODUCTION[proc_from, p] = Σ_{proc_to} quantity[p, proc_to, entity_of(proc_from)]
                                   + quantity[p, 'FINAL', entity_of(proc_from)]
     where PRODUCTION[proc_from, p] = recipe_outputs[proc_from, p] × x[proc_from]

   Note: CO2 flows to environment are not balanced (environment has infinite capacity).

2. SOFT: SOURCING PREFERENCES:
     (Entity-level) Λ should match target fractions Λ_pref as closely as possible.
     This is enforced via weighted loss:
         L_pref = Σ w[entity_to, p] × (Λ[p, entity_to, s] - Λ_pref[entity_to, s, p])²

############### MONETARY SIDE ###################

MONETARY DEFINITIONS:
    For each entity:
        Revenue = Σ_{buyers, product} price × quantity (where entity is seller)
        Purchases = Σ_{sellers, product} price × quantity (where entity is buyer)
        Total_Costs = Purchases + Operating_Costs
        Markup = (Revenue - Total_Costs) / Total_Costs

MONETARY CONSTRAINTS:
   Loss components:
   - L_balance: Entity markup targets:
       For each entity, markup should be within target range (or middle X% of it). L2 penalty.

   - L_consistency: Price consistency:
    For producers of the same product:
    - If expected quality ratio defined (e.g., Green 15% > Brown):
      Adjust for quality difference, then penalize remaining price difference > ±3%
    - If no expected ratio: Directly penalize price difference > ±3%

   - L_range: Prices within reasonable PRICE_RANGES per product

############## OPTIMIZATION ####################

We simultaneously optimize (by gradient descent) physical and monetary parameters in a single unified framework,
recognizing their interdependence.

PHYSICAL LOSSES:
    L_mat_balance_nfd: Penalizes material imbalances for non-final-demand products
    (must be exactly balanced).
    L_mat_balance_fd: Penalizes negative final demand (forbidden) but allows positive
    imbalances which represent supply to final consumers.
    L_origin_pref: Penalty on deviations from target sourcing preferences.
    L_in_range_fd: Penalizes final demand totals outside target ranges.

MONETARY LOSSES:
    L_pos_markup: Heavy penalty for markups below 0.5% to ensure economic viability.
    L_in_range_markup: Penalizes markups outside target ranges.
    L_price_consistency: Enforces price consistency rules (premium ratios, cross-producer tolerance).
    L_price_range: Penalizes prices outside reasonable absolute ranges.
    L_min_op_cost: Ensures operating costs stay above minimum realistic values.

WEIGHTING SCHEME:
Weights on the different losses prioritize feasibility over preferences (see LOSS_WEIGHTS in core_data.py)
================================================================================
"""
import os

import torch

from src.balance_microdata.utils.io import capture_stdout
from src.balance_microdata.losses import compute_physical_losses, compute_monetary_losses
from src.common.state import EconomyState
from src.balance_microdata.display_flows import print_state, print_complete_state


# ==================== OPTIMIZATION ====================

def optimize_economy(steps, lr, save_dir):
    """Main optimization function - called by generate_toy_data.py"""
    state = EconomyState()
    params = state.get_parameters()
    optimizer = torch.optim.Adam(params, lr=lr)

    # More patient scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=800, min_lr=1e-5
    )

    print("Optimizing...")
    for step in range(steps):
        all_scales, origin_fractions, omega = state.forward()

        phi_losses = compute_physical_losses(origin_fractions, omega)
        mon_losses, mon_balance_details = compute_monetary_losses(state, omega)
        weighted_losses = {**phi_losses, **mon_losses}
        loss = sum(weighted_losses.values())
        current_lr = scheduler.get_last_lr()[0]

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step(loss.detach())

        if step % 1000 == 0:
            print_state(step, loss, phi_losses, mon_losses, mon_balance_details,
                        omega.imbalances_fd_prod, omega.imbalances_fd_prod_norm,
                        omega.imbalances_nfd_prod, omega.imbalances_nfd_prod_norm, current_lr,
                        state.price_score_vars, state.op_costs_vars, omega.data_phi,
                        all_scales, origin_fractions)

    # Capture just the final print_state output
    with capture_stdout() as final_output:
        print_complete_state(steps, loss, phi_losses, mon_losses, mon_balance_details,
                             omega.imbalances_fd_prod, omega.imbalances_fd_prod_norm,
                             omega.imbalances_nfd_prod, omega.imbalances_nfd_prod_norm, current_lr,
                             state.price_score_vars, state.op_costs_vars, omega.data_phi,
                             all_scales, origin_fractions)

    print('Done. ')

    # Save human-readable summary
    os.makedirs(save_dir, exist_ok=True)
    human_readable_path = os.path.join(save_dir, "state.txt")
    with open(human_readable_path, 'w') as f:
        f.write("=" * 110 + "\n")
        f.write(f"FINAL OPTIMIZED STATE - μIOA Toy Economy\n")
        f.write("=" * 110 + "\n\n")
        f.write(final_output.getvalue())

    # Save parameters
    torch_save_path = os.path.join(save_dir, "state.pt")
    state.save(torch_save_path)
