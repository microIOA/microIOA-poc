# Toy-economy description  

### Predefined data

#### Firms (=entities) and processes they operate

A specified in [core_data.py](data/core_data.py), `process_recipes` defines for each process: 

```python
'Finishing_Advanced': {
        'parent': 'Stamping_Advanced', 
        'parent_coupling': 1.0,  # 1 Finishing per 1 Stamping
        'outputs': {'C': 0.833},  # Yield: 5 cars from 6 C_Unfinished
        'output_type': {'C': True},
        'inputs': {'C_Unfinished': 1.0, 'Scrap': 0.5 / 6, 'T': 40 / 6},
        'input_type': {'C_Unfinished': 'internal', 'Scrap': 'internal', 'T': 'external'},
        'environment': {'CO2': 100},
        'init_operating_costs': 1000
    }
```

(some keys are not always present)

```python
ENTITY_PROCESS_PAIRS = [
    ('PowerCo_Green', 'PowerGen_Green'),
    ...
]
```
defines entities and which processes they run. 

#### Connections

Processes get inputs from other processes (within a same entity or from other entities) and supply outputs to other processes (within same entity, to other entity, or to final customers).
If a process (resp. final demand) requires an entity-external input which is made by more than one other entity,  
`ENTITY_SOURCING_PREFERENCES` (resp. `FINAL_SOURCING_PREFERENCES`) *who it can get it from*, 
i.e. defines *possible* sourcings (allowed suppliers) for each product and each *buyer*:

```python
ENTITY_SOURCING_PREFERENCES = {
    'E': {  # Electricity preferences
        'SteelCo_BF': {'PowerCo_Brown': 0.7, 'PowerCo_Green': 0.3},
        # ...
    }, 
    # ...
}
```

Those concern *entity-to-entity* transactions: defined at the *entity* level (all processes of an entity use same preference).
This defines which entries in $\Omega$ are non-zero. 

### Parameters

*Scales*: Each process is operated at a given scale (except child processes whose amounts are determined by parent processes). Initialized with `INITIAL_SCALES`. 

*Origin fractions*: Defines the proportion of a product that each buyer entity sources from each possible supplier. Initialized with `ENTITY_SOURCING_PREFERENCES`. 

*Product prices*: each product by each maker has a specific price. Initialized with 'middle prices' from `TARGET_PRICE_RANGES`. 

*Process operating costs*: these are also taken as parameters (with a minimum value) - this greatly helps obtaining equal monetary margins. 
Initialized according to `init_operating_costs` from process recipes. 


### Balancing 

The goal of the optimization process is to find parameter values that satisfy *balance of the economy*: 
- physical balance: total production of each product by each process is *exactly* consumed by other processes - there is no creation or evaporation of material
- monetary balance: every firm makes profit - within defined markup ranges. 

Mode details can be found in [balance.py](src/balance_microdata/balance.py). 


