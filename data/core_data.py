#######################################################################################
#               COMPONENTS and CONNECTIONS
#######################################################################################

process_recipes = {
    # --- Power Generation ---
    'PowerGen_Green': {
        'outputs': {'E': 1.0},
        'output_type': {'E': 'external'},
        'environment': {'CO2': 50},  # Low-carbon: 50 kg CO2 per MWh
        # for this simple example we monitor only 1 env impact, but could easily extend
        'init_operating_costs': 80  # compensation of employees (wages, benefits)
        # for this simple example we keep labor vs capital together, but could easily separate them in a real application.
    },
    'PowerGen_Brown': {
        'outputs': {'E': 1.0},
        'output_type': {'E': 'external'},
        'environment': {'CO2': 800},  # High-carbon: 800 kg CO2 per MWh
        'init_operating_costs': 40
    },

    # --- Mining ---
    'IronOreExtraction': {
        'outputs': {'IronOre': 1.0},
        'output_type': {'IronOre': 'external'},
        'inputs': {'E': 0.1},  # 0.1 MWh per ton ore
        'input_type': {'E': 'external'},
        'environment': {'CO2': 100},  # 100 kg CO2 per ton ore
        'init_operating_costs': 30
    },

    # --- Steel Production ---
    'SteelMake_BF': {  # Blast furnace (ore-based)
        'outputs': {'S': 1.0},
        'output_type': {'S': 'external'},
        'inputs': {'E': 0.5, 'IronOre': 1.5},
        'input_type': {'E': 'external', 'IronOre': 'external'},
        'environment': {'CO2': 1950},  # High direct environment: 1950 kg CO2 per ton
        'init_operating_costs': 150
    },
    'SteelMake_EF': {  # Electric arc furnace (scrap-based)
        'outputs': {'S': 1.0},
        'output_type': {'S': 'external'},
        'inputs': {'E': 4.0, 'Scrap': 1.05},  # More electricity, less environment
        'input_type': {'E': 'external', 'Scrap': 'external'},
        'environment': {'CO2': 50},  # Low direct environment: 50 kg CO2 per ton
        'init_operating_costs': 200
    },

    # --- Manufacturing (Advanced) ---
    'Stamping_Advanced': {
        'outputs': {'C_Unfinished': 1.0, 'Scrap': 0.7},
        'output_type': {'C_Unfinished': 'internal', 'Scrap': 'both'},  # C_Unfinished is internal
        'theta': {'C_Unfinished': 0.99, 'Scrap': 0.01},
        # Note: allocation ratios are the same for all inputs.
        # If the maker entity has technological knowledge that allows differentiating them per input,
        # then the process is not elementary => split it according to technology
        'inputs': {'E': 10.0, 'S': 8 / 6},
        'input_type': {'E': 'external', 'S': 'external'},
        'environment': {'CO2': 100 / 6},  # ~16.7 kg CO2 per C_Unfinished
        'init_operating_costs': 2000,
    },
    'Finishing_Advanced': {
        'parent': 'Stamping_Advanced',
        'parent_coupling': 1.0,  # 1 Finishing per 1 Stamping
        'outputs': {'C': 0.833},  # Yield: 5 cars from 6 C_Unfinished
        'output_type': {'C': 'external'},
        'inputs': {'C_Unfinished': 1.0, 'Scrap': 0.5 / 6, 'T': 40 / 6},
        'input_type': {'C_Unfinished': 'internal', 'Scrap': 'internal', 'T': 'external'},
        'environment': {'CO2': 50 / 6},  # ~8.3 kg CO2 per C_Unfinished processed
        'init_operating_costs': 4000,
    },

    # --- Manufacturing (Basic) ---
    'Stamping_Basic': {
        'outputs': {'C_Unfinished': 1.0, 'Scrap': 1.0},
        'output_type': {'C_Unfinished': 'internal', 'Scrap': 'both'},  # C_Unfinished is internal
        'theta': {'C_Unfinished': 0.96, 'Scrap': 0.04},
        # vs advanced: we use a different allocation rule here to simulate a different allocation rule
        # (mixed of physical, monetary, and other...)
        'inputs': {'E': 16.0, 'S': 2.0, 'C': 0.05},
        # REM: Stamping_Basic uses a bit of 'basic cars C' from 'Finishing_Basic' to transport parts...
        # This is useful to show an internal loop ((I-a)^{-1} computation with non-zero a in internal alloc)
        'input_type': {'E': 'external', 'S': 'external', 'C': 'internal'},
        'environment': {'CO2': 100},
        'init_operating_costs': 1000
    },
    'Finishing_Basic': {
        'parent': 'Stamping_Basic',
        'parent_coupling': 1.0,  # 1 Finishing per 1 Stamping
        'outputs': {'C': 0.8},  # Yield: 4 cars from 5 C_Unfinished
        'output_type': {'C': 'both'},
        'inputs': {'C_Unfinished': 1.0, 'Scrap': 0.8 / 5, 'T': 30 / 5},
        'input_type': {'C_Unfinished': 'internal', 'Scrap': 'internal', 'T': 'external'},
        'environment': {'CO2': 80 / 5},
        'init_operating_costs': 2000,
    },

    # --- Services ---
    'ServiceProvision': {
        'outputs': {'T': 1.0},
        'output_type': {'T': 'external'},
        'inputs': {'E': 0.27},  # 0.27 MWh per service-hour
        'input_type': {'E': 'external'},
        'environment': {'CO2': 200 / 170},  # ~1.18 kg CO2 per service-hour
        'init_operating_costs': 120
    }
}

# ==================== ENTITY-PROCESS MAPPING ====================
# List of (entity, process) pairs - defines both entities and their processes
# In this simple example each process is operated by max 1 entity ;
# but it would be no problem to relax
ENTITY_PROCESS_PAIRS = [
    ('PowerCo_Green', 'PowerGen_Green'),
    ('PowerCo_Brown', 'PowerGen_Brown'),
    ('MiningCo', 'IronOreExtraction'),
    ('SteelCo_BF', 'SteelMake_BF'),
    ('SteelCo_EF', 'SteelMake_EF'),
    ('ManuCo_Advanced', 'Stamping_Advanced'),
    ('ManuCo_Advanced', 'Finishing_Advanced'),
    ('ManuCo_Basic', 'Stamping_Basic'),
    ('ManuCo_Basic', 'Finishing_Basic'),
    ('ServiceCo', 'ServiceProvision'),
]

ENTITIES = sorted({entity for entity, _ in ENTITY_PROCESS_PAIRS})
ALL_ENTITIES_WITH_FINAL = ENTITIES + ['FINAL']

EEIO_SECTORS = {
    'Energy': ['PowerCo_Green', 'PowerCo_Brown'],
    'Materials': ['MiningCo', 'SteelCo_BF', 'SteelCo_EF'],
    'Manufacturing': ['ManuCo_Advanced', 'ManuCo_Basic'],
    'Services': ['ServiceCo']
}
EEIO_COMPANY_TO_SECTOR_MAPPING = {company: sector for sector, companies in EEIO_SECTORS.items() for company in companies}


# ==================== PRODUCT DEFINITIONS ====================
ALL_PRODUCTS = {
    'E': 'Electricity',  # (produced by Green AND Brown)
    'S': 'Steel',  # (produced by BF AND EF)
    'IronOre': 'Iron Ore',
    'C': 'Finished Car Body',
    'T': 'Transport & Design Service',
    'Scrap': 'Scrap Metal',  # (traded + internal)
    'C_Unfinished': 'Unfinished Car Body',  # Purely internal intermediate
}

ENVIRONMENT = {
    'CO2': 'Carbon Dioxide'
}

ALL_UNITS = {
    'E': 'MWh',
    'S': 'ton',
    'IronOre': 'ton',
    'Scrap': 'ton',
    'C': 'unit',
    'C_Unfinished': 'unit',
    'T': 'serv-h',
    'CO2': 'kg CO2-eq',
    'labor_capital': 'euro'
}

#######################################################################################
#               INITIAL VALUES
#######################################################################################

# ==================== INITIAL PROCESS SCALES ====================
# Reasonable starting guesses for optimization
INITIAL_SCALES = {
    ('PowerCo_Green', 'PowerGen_Green'): 60.0,
    ('PowerCo_Brown', 'PowerGen_Brown'): 40.0,
    ('MiningCo', 'IronOreExtraction'): 15.0,
    ('SteelCo_BF', 'SteelMake_BF'): 8.0,
    ('SteelCo_EF', 'SteelMake_EF'): 8.0,
    ('ManuCo_Advanced', 'Stamping_Advanced'): 6.0,
    ('ManuCo_Basic', 'Stamping_Basic'): 5.0,
    ('ServiceCo', 'ServiceProvision'): 100.0,
}

# ==================== INITIAL OPERATING COSTS ====================
# defined directly in process_recipes

# ==================== INITIAL PRICES =============================
# determined dynamically: middle of price target ranges


#######################################################################################
#               CONSTRAINTS
#######################################################################################

# ==================== SOURCING PREFERENCES ====================
# TARGET fractions at ENTITY LEVEL
# format: {product: {buyer_entity: {seller_entity: target_fraction Λ_pref[p][b][s]}}}

# Underlying hypothesis so far: each entity has max 1 process that makes any output (never 2)
# => origin mapping can be per entity, and we know process origin

# REMARK: ENTITY_SOURCING_PREFERENCES also defines allowed transactions:
# e.g. if we set {'E': 'MiningCo': {'PowerCo_Brown': 1.0}}, there will be
# no PowerCo_Green to MiningCo connection in the graph.

ENTITY_SOURCING_PREFERENCES = {
    'E': {  # Electricity preferences
        'SteelCo_BF': {'PowerCo_Brown': 0.7, 'PowerCo_Green': 0.3},
        'SteelCo_EF': {'PowerCo_Green': 0.6, 'PowerCo_Brown': 0.4},
        'ManuCo_Advanced': {'PowerCo_Green': 0.9, 'PowerCo_Brown': 0.1},
        'ManuCo_Basic': {'PowerCo_Brown': 0.9, 'PowerCo_Green': 0.1},
        'ServiceCo': {'PowerCo_Green': 0.6, 'PowerCo_Brown': 0.4},
        'MiningCo': {'PowerCo_Brown': 1.0, 'PowerCo_Green': 1e-6},
    },
    'S': {  # Steel preferences (KEY technological matching)
        'ManuCo_Advanced': {'SteelCo_EF': 1.0, 'SteelCo_BF': 1e-6},  # Advanced wants EF steel
        'ManuCo_Basic': {'SteelCo_BF': 1.0, 'SteelCo_EF': 1e-6},  # Basic wants BF steel
    },
    'Scrap': {  # Scrap recycling preferences
        'SteelCo_EF': {'ManuCo_Advanced': 0.6, 'ManuCo_Basic': 0.4}
    },
    'T': {  # Services
        'ManuCo_Advanced': {'ServiceCo': 1.0},
        'ManuCo_Basic': {'ServiceCo': 1.0},
    },
    'IronOre': {  # Iron ore
        'SteelCo_BF': {'MiningCo': 1.0}
    },
}

FINAL_SOURCING_PREFERENCES = {
    'E': {'PowerCo_Green': 0.6, 'PowerCo_Brown': 0.4},
    'S': {'SteelCo_BF': 0.5, 'SteelCo_EF': 0.5},
    'T': {'ServiceCo': 1.0},
    'C': {'ManuCo_Advanced': 0.6, 'ManuCo_Basic': 0.4}
}
# (also serves for defining which sourcings are allowed in FD)

# ==================== MARKUP RANGES BY ENTITY TYPE ================

# TARGET_MARKUPS on TOTAL COSTS (Purchases + Operating_Costs)
# Format: {entity_pattern: (min_markup, max_markup)}
TARGET_MARKUPS = {
    'PowerCo': (0.05, 0.08),        # Utilities: narrow range, regulated
    'MiningCo': (0.12, 0.18),       # Commodity: moderate range
    'SteelCo': (0.08, 0.15),        # Cyclical: medium range
    'ManuCo_Advanced': (0.10, 0.18), # Specialized: moderate range
    'ManuCo_Basic': (0.06, 0.12),    # Basic: narrow range
    'ServiceCo': (0.12, 0.20),       # Services: moderate range
}

# ==================== FINAL DEMAND CONSTRAINTS ========================

TARGET_FINAL_DEMAND_RANGES = {
    'E': (50, 80),      # 50-80 MWh electricity
    'S': (2, 5),        # 2-5 tons steel
    'C': (8, 10),       # 8-10 cars
    'T': (80, 120),     # 80-120 service-hours
}
# This also defines which products are 'allowed' to have final demand

# ==================== PRICE CONSTRAINTS ========================

# Reasonable absolute price bounds (per product)
TARGET_PRICE_RANGES = {
    'E': (50, 150),  # Electricity: 50-150 EUR/MWh
    'S': (500, 1500),  # Steel: 500-1500 EUR/ton
    'IronOre': (80, 200),  # Iron ore: 80-200 EUR/ton
    'C': (15000, 35000),  # Cars: 15k-35k EUR/unit
    'T': (100, 250),  # Services: 100-250 EUR/hour
    'Scrap': (100, 400),  # Scrap: 200-400 EUR/ton
}
# This also defines price init values (init to middle-of-range values)

# ---- SYSTEMATIC/EXPECTED DIFFERENCES: PREMIUM ratios ----
# Some producers are expected to have a premium on the price of (one of) their product
TARGET_PREMIUM_RATIOS = {
    # Green electricity expected to be 15% more expensive than Brown
    'E': {'PowerCo_Green': 1.15},
    # EF steel expected to be 10% more expensive than BF
    'S': {'SteelCo_EF': 1.10},
    # Advanced cars expected to be 50% more expensive than Basic
    'C': {'ManuCo_Advanced': 1.50}
}

# ---- RANDOM/UNEXPLAINED VARIATION (market imperfections) ----
# After adjusting prices for expected differences (PRODUCER_COMPARISON_RATIOS),
# remaining price differences should be ≤ this tolerance
CROSS_PRODUCER_TOLERANCE = 0.03

# ---- MIN OPERATING COSTS ----------------
# Factor by which we allow operating costs to be below their init value
# (defined in recipes) before penalizing
MIN_OP_COST_FACTOR = 3.

################################################################
#            WEIGHTS USED FOR OPTIM                            #
################################################################

# ==================== PREFERENCE WEIGHTS ====================
# How strongly to enforce sourcing preferences for each (buyer_entity, product) pair
# Format: (product, buyer_entity): weight
PREFERENCE_WEIGHTS = {
    # CRITICAL: Steel technological preferences
    ('S', 'ManuCo_Advanced'): 1.0,
    ('S', 'ManuCo_Basic'): 1.0,

    # IMPORTANT: Manufacturers' electricity preferences
    ('E', 'ManuCo_Advanced'): 0.5,
    ('E', 'ManuCo_Basic'): 0.5,

    # IMPORTANT: Scrap recycling
    ('Scrap', 'SteelCo_EF'): 0.3,

    # Final demand sourcing
    ('E', 'FINAL'): 0.1,
    ('S', 'FINAL'): 0.1,
    ('C', 'FINAL'): 0.5,
    ('T', 'FINAL'): 0.1,

    # MEDIUM: Other electricity preferences
    ('E', 'SteelCo_BF'): 0.1,
    ('E', 'SteelCo_EF'): 0.1,
    ('E', 'ServiceCo'): 0.1,
    ('E', 'MiningCo'): 0.1,
}

DEFAULT_WEIGHT = 0.1  # For unspecified (buyer_entity, product) pairs

# ========== LOSS WEIGHTS (optimization priorities) ==========
LOSS_WEIGHTS = {
    # physical
    'mat_balance_fd': 100000.,  # both for FD (<0 penalty) and non-FD (!=0 penalty) products
    'mat_balance_nfd': 100000.,
    'origin_pref_loss': 100.,
    'in_range_fd_loss': 1000.,
    # monetary
    'pos_markup': 1000.,
    'in_range_markup': 100.,
    'price_consistency': 1000.,
    'in_range_price': 100.,
    'min_op_cost': 100.
}

# ==================== REMARKS ABOUT PROCESS RECIPES ====================
# Simple version:
# - processes get their inputs either totally from inside, or totally from outside
# - but process outputs can be simultaneously internal and external
#     (=partially, but not totally used by another internal process)

# In a more advanced version, we could:
# * have more advanced child/parent relationships (with soft couplings)
# * compute dynamically which outputs are tradable (not fully used by children) or not
# * compute dynamically which inputs are internal vs external
# But for this simple example, let's just hard-code these.

# Note: in a real-world system, recipes could be static (fixed physical process)
# or dynamic (steel can use any proportion of new vs recycled)

