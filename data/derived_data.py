from data.core_data import process_recipes

# All unit processes in the economy
ALL_PROCESSES = list(process_recipes.keys())

# Helper: Parent-child relationships
PROCESS_COUPLINGS = {}
for child, recipe in process_recipes.items():
    if 'parent' in recipe:
        PROCESS_COUPLINGS[child] = (recipe['parent'], recipe.get('parent_coupling', 1.0))

CHILD_PROCESSES = list(PROCESS_COUPLINGS.keys())
