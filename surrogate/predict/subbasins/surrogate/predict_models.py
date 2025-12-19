import pathlib as pl

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from predict.utils.SRModelPredicter import SRModelPredicter
from utils.load_data.load_station_ancillary import load_station_ancillary
from utils.load_data.load_station_tensors import load_station_tensors

prepare_dir = pl.Path("../../../prepare/subbasins/saves")
landsurface_setup_dir = pl.Path("../../../setup/subbasins/landsurface/saves")
routing_setup_dir = pl.Path("../../../setup/subbasins/routing/saves")
landsurface_train_dir = pl.Path("../../../train/landsurface/saves")
routing_train_dir = pl.Path("../../../train/routing/saves")
landsurface_out_dir = pl.Path("landsurface/saves")
routing_out_dir = pl.Path("routing/saves")
functions_subdir = pl.Path("functions")
gpu = 0

sample_size = 128
sequence_size = 256

subsets = [d.stem for d in landsurface_setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)

# Load surrogate models
landsurface_model = SurrogateModel.load(
    save_dir=landsurface_train_dir,
    gpu=gpu,
)
routing_model = SurrogateModel.load(
    save_dir=routing_train_dir,
    gpu=gpu,
)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    setup_subset_dir = landsurface_setup_dir / subset
    setup_functions_dir = setup_subset_dir / functions_subdir
    functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
    functions = sorted(functions)

    # Load details
    stations, nsamples, details = load_station_ancillary(
        prepare_dir=prepare_dir,
        subsets=[subset],
    )
    stations = stations[subset]
    nsamples = nsamples[subset]
    details = details[subset]

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        all_exist = True
        out_subset_dir = landsurface_out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"
        for feature in landsurface_model.output_features:
            array_file = out_dataset_dir / f"{feature}.npz"
            meta_file = out_dataset_dir / f"{feature}_meta.json"
            if not array_file.exists() or not meta_file.exists():
                all_exist = False
                break
        out_subset_dir = routing_out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"
        for feature in routing_model.output_features:
            array_file = out_dataset_dir / f"{feature}.npz"
            meta_file = out_dataset_dir / f"{feature}_meta.json"
            if not array_file.exists() or not meta_file.exists():
                all_exist = False
                break
        if all_exist:
            print("exists, skipping")
            continue

        # Load landsurface x data
        landsurface_x, landsurface_x_meta = load_station_tensors(
            setup_dir=landsurface_setup_dir,
            dataset="input",
            features=landsurface_model.input_features,
            transformers=landsurface_model.input_transformers,
            subsets=[subset],
            function=function,
            stationss={subset: stations},
        )
        landsurface_x = landsurface_x[subset]
        landsurface_x_meta = landsurface_x_meta[subset]

        # Load routing x data
        routing_x, routing_x_meta = load_station_tensors(
            setup_dir=routing_setup_dir,
            dataset="input",
            features=routing_model.input_features,
            transformers=routing_model.input_transformers,
            subsets=[subset],
            function=function,
            stationss={subset: stations},
        )
        routing_x = routing_x[subset]
        routing_x_meta = routing_x_meta[subset]

        # Setup predicter
        predicter = SRModelPredicter(
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            integrate_surrogate=True,
            derive_discharge=True,
            gpu=gpu,
        )

        # Predict
        yss = predicter.run(
            landsurface_x=landsurface_x,
            routing_x=routing_x,
            details=details,
            verbose=2,
        )

        for i, station in enumerate(stations):
            start = sum([nsamples[i] for i in range(i)])
            end = start + nsamples[i]

            ys = {k: v[..., start:end, :] for k, v in yss.items()}
            landsurface_y = ys["landsurface_y"]
            landsurface_hidden = ys["landsurface_hidden"]
            landsurface_cell = ys["landsurface_cell"]
            routing_y = ys["routing_y"]
            routing_hidden = ys["routing_hidden"]
            routing_cell = ys["routing_cell"]
            landsurface_y_meta = landsurface_x_meta.copy()
            landsurface_y_meta["samples"] = landsurface_y_meta["samples"][
                start:end
            ]
            landsurface_y_meta["features"] = landsurface_model.output_features
            routing_y_meta = routing_x_meta.copy()
            routing_y_meta["samples"] = routing_y_meta["samples"][start:end]
            routing_y_meta["features"] = routing_model.output_features

            # Detransform landsurface data
            for feature_index, transformer in enumerate(
                landsurface_model.output_transformers.values()
            ):
                tensor = landsurface_y[..., [feature_index]]
                tensor = transformer.detransform(data=tensor)
                landsurface_y[..., [feature_index]] = tensor

            # Detransform routing data
            for feature_index, transformer in enumerate(
                routing_model.output_transformers.values()
            ):
                tensor = routing_y[..., [feature_index]]
                tensor = transformer.detransform(data=tensor)
                routing_y[..., [feature_index]] = tensor

            # Store landsurface
            out_subset_dir = landsurface_out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / "output"

            data = AMData(meta=landsurface_y_meta, array=landsurface_y)
            data.save(directory=out_dataset_dir, name=station)

            # Store routing
            out_subset_dir = routing_out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / "output"

            data = AMData(meta=routing_y_meta, array=routing_y)
            data.save(directory=out_dataset_dir, name=station)

            # Delete
            del ys
            del landsurface_y
            del landsurface_hidden
            del landsurface_cell
            del routing_y
            del routing_hidden
            del routing_cell
            del landsurface_y_meta
            del routing_y_meta
            del data
        del yss
