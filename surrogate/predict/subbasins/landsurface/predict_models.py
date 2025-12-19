import pathlib as pl

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from predict.utils.SequentialModelPredicter import SequentialModelPredicter
from utils.load_data.load_station_ancillary import load_station_ancillary
from utils.load_data.load_station_tensors import load_station_tensors

prepare_dir = pl.Path("../../../prepare/subbasins/saves")
setup_dir = pl.Path("../../../setup/subbasins/landsurface/saves")
train_dir = pl.Path("../../../train/landsurface/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
gpu = 0

sample_size = 128
sequence_size = 256

subsets = [d.stem for d in setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)

# Load surrogate models
model = SurrogateModel.load(
    save_dir=train_dir,
    gpu=gpu,
)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    setup_subset_dir = setup_dir / subset
    setup_functions_dir = setup_subset_dir / functions_subdir
    functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
    functions = sorted(functions)

    # Load details
    stations, nsamples, _ = load_station_ancillary(
        prepare_dir=prepare_dir,
        subsets=[subset],
    )
    stations = stations[subset]
    nsamples = nsamples[subset]

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        all_exist = True
        out_subset_dir = out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"
        for feature in model.output_features:
            array_file = out_dataset_dir / f"{feature}.npy"
            meta_file = out_dataset_dir / f"{feature}_meta.json"
            if not array_file.exists() or not meta_file.exists():
                all_exist = False
                break
        if all_exist:
            print("exists, skipping")
            continue

        # Load x data
        x, x_meta = load_station_tensors(
            setup_dir=setup_dir,
            dataset="input",
            features=model.input_features,
            transformers=model.input_transformers,
            subsets=[subset],
            function=function,
            stationss={subset: stations},
        )
        x = x[subset]
        x_meta = x_meta[subset]

        # Setup predicter
        predicter = SequentialModelPredicter(
            model=model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            gpu=gpu,
        )

        # Predict
        yss = predicter.run(
            x=x,
            verbose=2,
        )

        for i, station in enumerate(stations):
            start = sum([nsamples[i] for i in range(i)])
            end = start + nsamples[i]

            ys = {k: v[..., start:end, :] for k, v in yss.items()}
            y = ys["y"]
            hidden = ys["hidden"]
            cell = ys["cell"]
            y_meta = x_meta.copy()
            y_meta["samples"] = y_meta["samples"][start:end]
            y_meta["features"] = model.output_features

            # Detransform data
            for feature_index, transformer in enumerate(
                model.output_transformers.values()
            ):
                tensor = y[..., [feature_index]]
                tensor = transformer.detransform(data=tensor)
                y[..., [feature_index]] = tensor

            # Store
            out_subset_dir = out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / "output"

            data = AMData(meta=y_meta, array=y)
            data.save(directory=out_dataset_dir, name=station)

            # Delete
            del ys
            del y
            del hidden
            del cell
            del y_meta
            del data
        del yss
