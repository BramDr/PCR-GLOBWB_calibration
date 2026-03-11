import pathlib as pl

import numpy as np

from utils.data.AMData import AMData

save_dirs = {
    pl.Path(
        "../../../../../surrogate/predict/subbasins/surrogate/landsurface/saves/{subset}/functions/{function}/{dataset}"
    ): pl.Path("saves/{subset}/functions/{function}/{dataset}"),
}
datasets = ["output"]
stations = {
    "test": [3587, 2465],
    "train": [908, 703],
    "validate": [1009, 1603],
}

template_dir = next(iter(save_dirs.keys())).parent.parent.parent.parent
subsets = [d.stem for d in template_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)
template_dir = template_dir / subsets[0] / "functions"
functions = [d.stem for d in template_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

save_dir, out_dir = list(save_dirs.items())[0]
for save_dir, out_dir in save_dirs.items():
    print(f"save_dir: {save_dir}")

    sd_subsets = [None]
    if "{subset}" in str(save_dir):
        sd_subsets = subsets
    sd_datasets = [None]
    if "{dataset}" in str(save_dir):
        sd_datasets = datasets
    sd_functions = [None]
    if "{function}" in str(save_dir):
        sd_functions = functions
    fill_options = [
        (s, d, f)
        for s in sd_subsets
        for d in sd_datasets
        for f in sd_functions
    ]

    # subset, dataset, function = fill_options[2]
    for subset, dataset, function in fill_options:
        print(f"subset: {subset}, dataset: {dataset}, function: {function}")

        save_fill_dir = str(save_dir)
        out_fill_dir = str(out_dir)
        save_fill_dir = save_fill_dir.format_map(
            dict(subset=subset, dataset=dataset, function=function)
        )
        out_fill_dir = out_fill_dir.format_map(
            dict(subset=subset, dataset=dataset, function=function)
        )
        save_fill_dir = pl.Path(save_fill_dir)
        out_fill_dir = pl.Path(out_fill_dir)

        features = [f.stem for f in pl.Path(save_fill_dir).rglob("*.npz")]
        features = sorted(set(features))

        feature = features[0]
        # feature = features[-11]
        for feature in features:
            print(f"feature: {feature}")

            for station in stations[subset]:

                array_out = out_fill_dir / f"{feature}.npz"
                meta_out = out_fill_dir / f"{feature}_meta.json"
                if array_out.exists() and meta_out.exists():
                    with np.load(array_out) as z:
                        if str(station) in z:
                            continue

                data = AMData().load(
                    directories=[save_fill_dir],
                    features=[feature],
                    name=str(station),
                )
                array = data.array
                meta = data.meta

                data = AMData(meta=meta, array=array)
                data.save(directory=out_fill_dir, name=str(station))
