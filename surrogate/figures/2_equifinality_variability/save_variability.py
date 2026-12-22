import itertools
import pathlib as pl

import pandas as pd

experiments = ["exp2c", "exp3c"]
nrepeats = 8
repeats = ["base"] + [str(r) for r in range(nrepeats)]
setup_dir = pl.Path("../../evaluate/setup/worldwide/transfer/saves/test/functions")
predict_dir = pl.Path("../../evaluate/predict")
out_dir = pl.Path("saves")

variabilities = {}
for experiment in experiments:
    functions_dir = predict_dir / f"{experiment}_equifinality" / "saves/test/functions"
    base_functions_dir = predict_dir / experiment / "saves/test/functions"
    function_dirs = sorted(d for d in functions_dir.iterdir() if d.is_dir())
    assert len(function_dirs) == 9, functions_dir

    for function_dir in function_dirs:
        function = function_dir.name
        print(f"experiment: {experiment}, function: {function}")
        for setup_file in sorted((setup_dir / function / "output").glob("*_hi.csv")):
            feature = setup_file.name.replace("_hi.csv", "")
            true = pd.read_csv(setup_file, index_col="sample")["value"]
            repeat_dirs = {
                r: function_dir / "repeats" / r for r in repeats if r != "base"
            }
            repeat_dirs["base"] = base_functions_dir / function
            values = pd.DataFrame(
                {
                    r: pd.read_csv(
                        repeat_dirs[r] / "output" / setup_file.name,
                        index_col="sample",
                    )["value"]
                    for r in repeats
                }
            )
            assert values.index.sort_values().equals(true.index.sort_values())
            assert not values.isna().any().any()
            reference = (true.max() - true.min()) / 100

            pairs = list(itertools.combinations(repeats, 2))
            difference = sum((values[a] - values[b]).abs() for a, b in pairs)
            result = pd.DataFrame(
                {
                    "variability": values.std(axis=1) / values.mean(axis=1) * 100,
                    "difference": difference / len(pairs) / reference,
                }
            )
            for r in repeats:
                result[f"error_{r}"] = (values[r] - true).abs() / reference
            variabilities[(experiment, function, feature)] = result
variability = pd.concat(
    variabilities, names=["experiment", "function", "feature", "sample"]
)
out_dir.mkdir(parents=True, exist_ok=True)
variability.to_parquet(out_dir / "variability.parquet")
