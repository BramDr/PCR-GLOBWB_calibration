import pathlib as pl

from nn.SurrogateModel import SurrogateModel
from nn.TransferModel import TransferModel
from utils.data.AMData import AMData
from predict.utils.TSRModelPredicter import TSRModelPredicter
from utils.load_data.load_ancillary import load_ancillary
from utils.load_data.load_tensors import load_tensors

prepare_dir = pl.Path("../../../prepare/worldwide/saves")
transfer_setup_dir = pl.Path("../../../setup/worldwide/transfer/saves")
landsurface_setup_dir = pl.Path("../../../setup/worldwide/landsurface/saves")
routing_setup_dir = pl.Path("../../../setup/worldwide/routing/saves")
transfer_train_dir = pl.Path("../../../train/exp3b/saves")
landsurface_train_dir = pl.Path("../../../train/landsurface/saves")
routing_train_dir = pl.Path("../../../train/routing/saves")
transfer_out_dir = pl.Path("transfer/saves")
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
    if subset != "test":
        continue
    print(f"subset: {subset}")

    setup_subset_dir = landsurface_setup_dir / subset
    setup_functions_dir = setup_subset_dir / functions_subdir
    functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
    functions = sorted(functions)

    # Load details
    details = load_ancillary(
        prepare_dir=prepare_dir,
        subsets=[subset],
    )
    details = details[subset]

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        # Load transfer model
        train_functions_dir = transfer_train_dir / functions_subdir
        train_function_dir = train_functions_dir / function
        transfer_model = TransferModel.load(
            save_dir=train_function_dir,
            gpu=gpu,
        )

        all_exist = True
        out_subset_dir = transfer_out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"
        for feature in transfer_model.output_features:
            array_file = out_dataset_dir / f"{feature}.npy"
            meta_file = out_dataset_dir / f"{feature}_meta.json"
            if not array_file.exists() or not meta_file.exists():
                all_exist = False
                break
        out_subset_dir = landsurface_out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"
        for feature in landsurface_model.output_features:
            array_file = out_dataset_dir / f"{feature}.npy"
            meta_file = out_dataset_dir / f"{feature}_meta.json"
            if not array_file.exists() or not meta_file.exists():
                all_exist = False
                break
        out_subset_dir = routing_out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"
        for feature in routing_model.output_features:
            array_file = out_dataset_dir / f"{feature}.npy"
            meta_file = out_dataset_dir / f"{feature}_meta.json"
            if not array_file.exists() or not meta_file.exists():
                all_exist = False
                break
        if all_exist:
            print("exists, skipping")
            continue

        # Load transfer x data
        transfer_x, transfer_x_meta = load_tensors(
            setup_dir=transfer_setup_dir,
            dataset="input",
            features=transfer_model.input_features,
            transformers=transfer_model.input_transformers,
            subsets=[subset],
            function=function,
        )
        transfer_x = transfer_x[subset]
        transfer_x_meta = transfer_x_meta[subset]

        # Load landsurface x data
        landsurface_x, landsurface_x_meta = load_tensors(
            setup_dir=landsurface_setup_dir,
            dataset="input",
            features=landsurface_model.input_features,
            transformers=landsurface_model.input_transformers,
            subsets=[subset],
            function=function,
        )
        landsurface_x = landsurface_x[subset]
        landsurface_x_meta = landsurface_x_meta[subset]

        # Load routing x data
        routing_x, routing_x_meta = load_tensors(
            setup_dir=routing_setup_dir,
            dataset="input",
            features=routing_model.input_features,
            transformers=routing_model.input_transformers,
            subsets=[subset],
            function=function,
        )
        routing_x = routing_x[subset]
        routing_x_meta = routing_x_meta[subset]

        # Setup predicter
        predicter = TSRModelPredicter(
            transfer_model=transfer_model,
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            integrate_transfer=True,
            integrate_surrogate=True,
            derive_discharge=True,
            gpu=gpu,
        )

        # Predict
        ys = predicter.run(
            transfer_x=transfer_x,
            landsurface_x=landsurface_x,
            routing_x=routing_x,
            details=details,
            verbose=2,
        )
        transfer_y = ys["transfer_y"]
        landsurface_y = ys["transfee_landsurface_y"]
        landsurface_hidden = ys["transfee_landsurface_hidden"]
        landsurface_cell = ys["transfee_landsurface_cell"]
        routing_y = ys["transfee_routing_y"]
        routing_hidden = ys["transfee_routing_hidden"]
        routing_cell = ys["transfee_routing_cell"]
        transfer_y_meta = transfer_x_meta.copy()
        transfer_y_meta["features"] = transfer_model.output_features
        landsurface_y_meta = landsurface_x_meta.copy()
        landsurface_y_meta["features"] = landsurface_model.output_features
        routing_y_meta = routing_x_meta.copy()
        routing_y_meta["features"] = routing_model.output_features

        # Detransform transfer data
        for feature_index, transformer in enumerate(
            transfer_model.output_transformers.values()
        ):
            tensor = transfer_y[..., [feature_index]]
            tensor = transformer.detransform(data=tensor)
            transfer_y[..., [feature_index]] = tensor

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

        # Store transfer
        out_subset_dir = transfer_out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"

        data = AMData(meta=transfer_y_meta, array=transfer_y)
        data.save(directory=out_dataset_dir)

        # Store landsurface
        out_subset_dir = landsurface_out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"

        data = AMData(meta=landsurface_y_meta, array=landsurface_y)
        data.save(directory=out_dataset_dir)

        # Store routing
        out_subset_dir = routing_out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"

        data = AMData(meta=routing_y_meta, array=routing_y)
        data.save(directory=out_dataset_dir)

        # Delete
        del ys
        del transfer_y
        del transfer_y_meta
        del landsurface_y
        del landsurface_hidden
        del landsurface_cell
        del routing_y
        del routing_hidden
        del routing_cell
        del landsurface_y_meta
        del routing_y_meta
        del data
