import pathlib as pl
import configparser as cp

import pandas as pd
import numpy as np

from setup.utils.SubsetMetadata import SubsetMetadata
from setup.utils.store_configuration_data import store_configuration_data
from setup.utils.store_pcrglobwb_data import store_pcrglobwb_data


def store_subset_data(
    prepare_base_dir: pl.Path,
    out_dir: pl.Path,
    subset_subsets: list[str],
    subset_cellss: list[pd.DataFrame],
    subset_datess: list[np.ndarray],
    features: pd.DataFrame,
    configuration: cp.RawConfigParser,
    dataset: str,
    subset_names: list[str] | None = None,
    out_postfix: pl.Path = pl.Path("."),
    store_input: bool = True,
    store_output: bool = True,
    verbose: int = 1,
) -> None:

    input_prefix = configuration["globalOptions"]["inputDir"]
    input_prefix = pl.Path(input_prefix)
    output_prefix = configuration["globalOptions"]["outputDir"]
    output_prefix = pl.Path(output_prefix) / "netcdf"

    waterbody_ids_file = prepare_base_dir / "waterbody_ids.map"
    area_file = prepare_base_dir / "area.map"

    if subset_names is None:
        subset_names = [None for _ in subset_subsets]

    subset_metas = []

    for subset, cells, dates, name in zip(
        subset_subsets,
        subset_cellss,
        subset_datess,
        subset_names,
    ):
        out_subset_dir = out_dir / subset / out_postfix

        samples = cells.index.to_numpy()
        lons = cells["lon"].to_numpy()
        lats = cells["lat"].to_numpy()

        subset_meta = SubsetMetadata(
            samples=samples,
            lons=lons,
            lats=lats,
            dates=dates,
            name=name,
            out=out_subset_dir / dataset,
        )
        subset_metas.append(subset_meta)

    if store_input:
        store_configuration_data(
            features_df=features.loc[features["source"] == "input"],
            configuration=configuration,
            input_prefix=input_prefix,
            subset_metas=subset_metas,
            waterbody_ids_file=waterbody_ids_file,
            area_file=area_file,
            verbose=verbose - 1,
        )

    total_cells = []
    for cells in subset_cellss:
        total_cells.append(cells)
    total_cells = pd.concat(total_cells)

    domains = total_cells["domain"].unique()
    domains = sorted(domains)

    for domain in domains:
        if verbose > 0:
            print(f"domain: {domain}")

        prepare_base_domain_dir = prepare_base_dir / domain

        domain_waterbody_ids_file = (
            prepare_base_domain_dir / "waterbody_ids.map"
        )
        domain_area_file = prepare_base_domain_dir / "area.map"

        domain_output_prefix = pl.Path(
            str(output_prefix).format(domain=domain)
        )

        subset_metas = []

        for subset, cells, dates, name in zip(
            subset_subsets,
            subset_cellss,
            subset_datess,
            subset_names,
        ):
            out_subset_dir = out_dir / subset / out_postfix

            cells = cells.loc[cells["domain"] == domain]
            if cells.empty:
                continue

            samples = cells.index.to_numpy()
            lons = cells["lon"].to_numpy()
            lats = cells["lat"].to_numpy()

            subset_meta = SubsetMetadata(
                samples=samples,
                lons=lons,
                lats=lats,
                dates=dates,
                name=name,
                out=out_subset_dir / dataset / domain,
            )
            subset_metas.append(subset_meta)

        if store_output:
            store_pcrglobwb_data(
                features_df=features.loc[features["source"] == "output"],
                output_prefix=domain_output_prefix,
                subset_metas=subset_metas,
                waterbody_ids_file=domain_waterbody_ids_file,
                area_file=domain_area_file,
                verbose=verbose - 1,
            )
