import pathlib as pl
import numpy as np
import numpy.testing as npt

from utils.data.AMData import AMData

transfer_dir = pl.Path("transfer")
landsurface_dir = pl.Path("landsurface")
routing_dir = pl.Path("routing")
transfer_dataset = "output"
landsurface_dataset = "input"
routing_dataset = "input"

landsurface_features = {
    "arnoBeta": "forest_arno_beta",
    "baseflow_exponent": "groundwater_baseflow_exponent",
    "degreeDayFactor": "forest_degree_day_factor",
    "KSat1": "landSurface_upper_saturated_conductivity",
    "KSat2": "landSurface_lower_saturated_conductivity",
    "poreSizeBeta1": "landSurface_upper_poresize_beta",
    "poreSizeBeta2": "landSurface_lower_poresize_beta",
    "manningsN": "routing_mannings_n",
    "recessionCoeff": "groundwater_recession_coefficient",
}
routing_features = {
    "manningsN": "routing_mannings_n_agg",
}

transfer_dataset_dirs = transfer_dir.rglob(f"{transfer_dataset}/")
transfer_dataset_dirs = sorted(transfer_dataset_dirs)

transfer_dataset_dir = transfer_dataset_dirs[0]
for transfer_dataset_dir in transfer_dataset_dirs:
    subdir = transfer_dataset_dir.relative_to(transfer_dir).parent

    landsurface_dataset_dir = landsurface_dir / subdir / landsurface_dataset
    routing_dataset_dir = routing_dir / subdir / routing_dataset
    if not landsurface_dataset_dir.exists():
        continue
    if not routing_dataset_dir.exists():
        continue

    print(f"subdir: {subdir}")

    transfer_feature, landsurface_feature = list(landsurface_features.items())[0]
    for transfer_feature, landsurface_feature in landsurface_features.items():
        print(f"landsurface_feature: {landsurface_feature}")

        transfer_data = AMData().load(
            directories=[transfer_dataset_dir],
            features=[transfer_feature],
        )
        transfer_array = transfer_data.array[..., 0]

        landsurface_data = AMData().load(
            directories=[landsurface_dataset_dir],
            features=[landsurface_feature],
        )
        landsurface_array = landsurface_data.array[..., 0]

        landsurface_array_min = np.min(landsurface_array, axis=0)
        landsurface_array_max = np.max(landsurface_array, axis=0)

        npt.assert_allclose(
            actual=landsurface_array_min,
            desired=transfer_array,
        )
        npt.assert_allclose(
            actual=landsurface_array_max,
            desired=transfer_array,
        )

    # Routing should not always match due to waterbody aggregation
    # Mismatches should, however, be minimal

    transfer_feature, routing_feature = list(routing_features.items())[0]
    for transfer_feature, routing_feature in routing_features.items():
        print(f"routing_feature: {routing_feature}")

        transfer_data = AMData().load(
            directories=[transfer_dataset_dir],
            features=[transfer_feature],
        )
        transfer_array = transfer_data.array[..., 0]

        routing_data = AMData().load(
            directories=[routing_dataset_dir],
            features=[routing_feature],
        )
        routing_array = routing_data.array[..., 0]

        routing_array_min = np.min(routing_array, axis=0)
        routing_array_max = np.max(routing_array, axis=0)

        try:
            npt.assert_allclose(
                actual=routing_array_min,
                desired=transfer_array,
            )
            npt.assert_allclose(
                actual=routing_array_max,
                desired=transfer_array,
            )
        except AssertionError as e:
            print("Values do not match closely enough. ", e)
