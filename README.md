# MLP – Breast Cancer

## Installation

Clone the project, enter the project directory, then run:

```bash
./init.sh
```

This installs the required dependencies.

## Mandatory

The mandatory implementation is located in the `mandatory/` directory:

* `mlp.py`
* `mlp_core.py`
* `utils.py`

Run the MLP from the project root with:

```bash
python mandatory/mlp.py
```

The dataset used is `data.csv`.

## Bonus

Two additional implementations are provided in the `bonuses/` directory:

* **Adam optimizer** (`bonuses/ADAM/`)

  * `adammlp.py`
  * `adammlp_core.py`
  * `adamutils.py`

* **Adam + Early Stopping** (`bonuses/ADAM_early_stopping/`)

  * `adammlp_es.py`
  * `adammlp_core_es.py`
  * `adamutils_es.py`

The project also includes the corresponding training and validation workflow.
