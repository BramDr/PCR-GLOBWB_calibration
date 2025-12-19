import pandas as pd

facet_names = {
    "total": "Total",
    "function": "Transfer functions",
    "repetition": "Model instance",
    "size": "Surrogate size",
    "feature": "Calibration parameters",
    "subset": "Subsets",
}

function_names = {
    "lin_lin": "linear",
    "lin_ilin": "inv-linear",
    "lin_pow": "power",
    "lin_ipow": "inv-power",
    "lin_root": "root",
    "lin_iroot": "inv-root",
    "lin_lin_ilin": "linear + inv-linear",
    "lin_pow_ipow": "power + inv-power",
    "lin_root_iroot": "root + inv-root",
    "None": "",
}

feature_names = {
    "KSat1": "upper sat. cond.",
    "KSat2": "lower sat. cond.",
    "arnoBeta": "arno Beta",
    "baseflow_exponent": "groundwater recession exp.",
    "degreeDayFactor": "degree day factor",
    "manningsN": "manning N",
    "poreSizeBeta1": "upper cond. exp.",
    "poreSizeBeta2": "lower cond. exp.",
    "recessionCoeff": "groundwater recession coeff.",
    # "refreezingCoeff": "refreezing coeff.",
    # "snowWaterHoldingCap": "snow water holding capacity",
    "None": "",
}

size_names = {
    128: "small (128)",
    256: "medium (256)",
    512: "large (512)",
    "None": "",
}

repetition_names = {i: f"model instance {i}" for i in range(1, 10)}

uncertainty_names = {
    "function": "transfer function form",
    "repetition": "model instance",
    "size": "surrogate size",
    "feature": "calibration parameter",
}

experiment_names = {
    "exp1a": "1-A",
    "exp1b": "1-B",
    "exp2a": "2-A",
    "exp2b": "2-B",
    "exp2c": "2-C",
    "exp3a": "3-A",
    "exp3b": "3-B",
    "exp3c": "3-C",
}


def _replace_column_names(df, name, names_dict):
    if name in df.columns:
        df[name] = df[name].replace(names_dict)
        unames = df[name].unique()
        categories = [n for n in names_dict.values() if n in unames]
        df[name] = pd.Categorical(
            df[name], categories=categories, ordered=True
        )
    return df


def replace_column_names(df):
    if "facet" in df.columns:
        df = _replace_column_names(df, "facet", facet_names)

    if "function" in df.columns:
        df = _replace_column_names(df, "function", function_names)

    if "feature" in df.columns:
        df = _replace_column_names(df, "feature", feature_names)

    if "size" in df.columns:
        df = _replace_column_names(df, "size", size_names)

    if "repetition" in df.columns:
        df = _replace_column_names(df, "repetition", repetition_names)

    if "uncertainty" in df.columns:
        df = _replace_column_names(df, "uncertainty", uncertainty_names)

    if "experiment" in df.columns:
        df = _replace_column_names(df, "experiment", experiment_names)

    return df
