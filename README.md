# μIOA Toy Economy Example

# TODO exact python + lib versions incl pytest + fix seeds

## Installation

Create a Conda environment with the required dependencies:

```bash
conda create -n muioa python=3.10
conda activate muioa
cd toy_example

# Install CPU-only PyTorch (lighter, and enough)
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
pip install -r requirements.txt
```

## Generating a balanced micro-scale economy

(skip to use pre-generated data from ```./data/```)

```src/generate_microdata```: Code for generating balanced micro-scale economic data for μIOA framework demonstration.

**Data, Parameterization, Optimization**: See [description.md](./description.md). Program designed to run on CPU. 

**Usage**

```bash
cd toy_example
python -m scripts.generate_toy_economy      # Generate economy
```


**Output**: Balanced physical and monetary economy data saved to ```./data/```


## Benchmarking footprinting methods

```src/analyze```: Code for running each method on the generated micro-data. 

**Usage**

```bash
cd toy_example
python -m scripts.benchmark_methods
```

**Output**: results saved in ```./results/``` dir: all footprints (```all_footprints.csv```) and errors compared to microIOA (```errors.csv```), summary per method/direction: ```summary.csv```, 
detailed metrics ```mu_ioa_full.txt```. 

Also generates comparison table and plot. 
