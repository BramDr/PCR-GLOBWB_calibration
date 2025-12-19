import pathlib as pl
import numpy as np
import pandas as pd
import pickle as pkl

from setup.transfer.utils.lin_fn import lin_fn
from setup.transfer.utils.ilin_fn import ilin_fn
from setup.transfer.utils.pow_fn import pow_fn
from setup.transfer.utils.ipow_fn import ipow_fn
from setup.transfer.utils.root_fn import root_fn
from setup.transfer.utils.iroot_fn import iroot_fn
from setup.transfer.utils.combined_fn import combined_fn
from utils.data.AMData import AMData


functions_dir = pl.Path("functions")
parameter = "recessionCoeff"


functions = [d.stem for d in functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    functions_function_dir = functions_dir / function
    instance_file = functions_function_dir / f"{parameter}_func.pkl"
    with open(instance_file, "rb") as f:
        instance = pkl.load(f)

    print(instance)
