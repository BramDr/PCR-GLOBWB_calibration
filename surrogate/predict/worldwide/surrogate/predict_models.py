import pathlib as pl

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from predict.utils.SRModelDataPredicter import SRModelDataPredicter
from predict.utils.load_directories import load_directories
from predict.worldwide.utils.load_ancillary import load_ancillary

prepare_dir = pl.Path("../../../prepare/worldwide/saves")
landsurface_setup_dir = pl.Path("../../../setup/worldwide/landsurface/saves")
routing_setup_dir = pl.Path("../../../setup/worldwide/routing/saves")
landsurface_train_dir = pl.Path("../../../train/landsurface/saves")
routing_train_dir = pl.Path("../../../train/routing/saves")
landsurface_out_dir = pl.Path("landsurface/saves")
routing_out_dir = pl.Path("routing/saves")
functions_subdir = pl.Path("functions")
gpu = 0
nslices = 10

sample_size = 32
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
    details = load_ancillary(
        prepare_dir=prepare_dir,
        subsets=[subset],
    )
    details = details[subset]

    # Load slices
    samples_slices = []
    nsamples = len(details["samples"])
    nsamples_per_slice = nsamples // (nslices - 1)
    for s in range(0, nsamples, nsamples_per_slice):
        samples_slice = slice(s, s + nsamples_per_slice)
        samples_slices.append(samples_slice)

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        if subset == "test":
            continue
        if subset == "train" and function == "lin_ilin":
            continue

        # Load landsurface data
        landsurface_x_directory = load_directories(
            setup_dir=landsurface_setup_dir,
            dataset="input",
            subsets=[subset],
            function=function,
        )
        landsurface_x_directory = landsurface_x_directory[subset]

        # Load routing data
        routing_x_directory = load_directories(
            setup_dir=routing_setup_dir,
            dataset="input",
            subsets=[subset],
            function=function,
        )
        routing_x_directory = routing_x_directory[subset]

        # Load landsurface meta
        data = AMData().load(
            directories=[landsurface_x_directory],
            features=[landsurface_model.input_features[0]],
        )
        landsurface_x_meta = data.meta
        del data

        # Load routing meta
        data = AMData().load(
            directories=[routing_x_directory],
            features=[routing_model.input_features[0]],
        )
        routing_x_meta = data.meta
        del data

        # Setup predicter
        predicter = SRModelDataPredicter(
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            integrate_surrogate=True,
            derive_discharge=True,
            gpu=gpu,
        )

        # Predict
        ys = predicter.run(
            landsurface_x_features=landsurface_model.input_features,
            landsurface_x_transformers=landsurface_model.input_transformers.values(),
            landsurface_x_directory=landsurface_x_directory,
            routing_x_features=routing_model.input_features,
            routing_x_transformers=routing_model.input_transformers.values(),
            routing_x_directory=routing_x_directory,
            details=details,
            samples_slices=samples_slices,
            verbose=2,
        )
        landsurface_y = ys["landsurface_y"]
        landsurface_hidden = ys["landsurface_hidden"]
        landsurface_cell = ys["landsurface_cell"]
        routing_y = ys["routing_y"]
        routing_hidden = ys["routing_hidden"]
        routing_cell = ys["routing_cell"]
        landsurface_y_meta = landsurface_x_meta.copy()
        landsurface_y_meta["features"] = landsurface_model.output_features
        routing_y_meta = routing_x_meta.copy()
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
        del landsurface_y
        del landsurface_hidden
        del landsurface_cell
        del routing_y
        del routing_hidden
        del routing_cell
        del landsurface_y_meta
        del routing_y_meta
