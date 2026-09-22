# Installation

A two-stage install is necessary because `PyTDC` pins rigid, outdated
version requirements (numpy<2, pandas<3, rdkit<2024.3.1) that have no
prebuilt wheels for newer Python versions (3.12+) and try to compile from
scratch, which fails. We work around this by installing the modern stack
first, and PyTDC separately with `--no-deps`.

## Requirements

Python 3.10+ (tested on 3.13).

## Step by step

```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

# 1. Modern stack -- has prebuilt wheels, installs without issues
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest jupyter

# 2. setuptools<81 -- PyTDC needs pkg_resources, removed in setuptools>=81
python -m pip install "setuptools<81"

# 3. PyTDC without its (outdated) dependencies
python -m pip install "PyTDC==0.4.17" --no-deps

# 4. PyTDC's actual dependencies, in newer, compatible versions
python -m pip install biopython huggingface_hub openpyxl \
    fuzzywuzzy python-Levenshtein dataclasses-json mygene
```

## Verification

```bash
python -c "import tdc; import rdkit; import pandas; import sklearn; import xgboost; import admet_reliability; print('Everything works!')"
pytest tests/ -v
```

## Common installation errors

**`ModuleNotFoundError: No module named 'pkg_resources'`**
→ you have `setuptools>=81`, which removed this module. Install
`setuptools<81`.

**`ModuleNotFoundError` for some other module during `import tdc`**
→ PyTDC eagerly loads a lot of optional modules at startup (e.g. for
protein work), even if you don't use them. Just install the missing
package (`pip install <name>`) and try again -- this can happen several
times in a row, that's normal.

**`ERROR: pip's dependency resolver...` with a list of PyTDC version
conflicts**
→ this is just a warning, not a blocking error. PyTDC "wants" older
versions, but newer ones also work for the functionality used in this
project (loading ADME datasets). Safe to ignore.

**Anaconda interferes with `venv` (prompt shows `(venv) (base)`)**
→ make sure `which python` points to the project folder
(`.../admet-reliability/venv/bin/python`), not to `anaconda3`. If not,
`conda deactivate` and `source venv/bin/activate` again.
