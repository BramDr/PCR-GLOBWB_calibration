import pathlib as pl

from utils.data.AMData import AMData

setup_dirs = {
    "river": pl.Path("../river/saves"),
    "lake": pl.Path("../lake/saves"),
    "reservoir": pl.Path("../reservoir/saves"),
}
dir_out = pl.Path("saves")
datasets = ["input", "output"]

dataset = datasets[0]
for dataset in datasets:
    print(f"dataset: {dataset}")

    routing_type = list(setup_dirs.keys())[0]
    setup_dir = setup_dirs[routing_type]
    setup_dataset_dirs = setup_dir.rglob(f"{dataset}/")
    setup_dataset_dirs = sorted(setup_dataset_dirs)

    setup_dataset_dir = setup_dataset_dirs[0]
    for setup_dataset_dir in setup_dataset_dirs:
        dataset_dir = setup_dataset_dir.relative_to(setup_dir)
        print(f"dataset_dir: {dataset_dir}")

        features = [f.stem for f in setup_dataset_dir.rglob("*.npy")]
        features = sorted(set(features))

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            arrays = []
            metas = []

            routing_type, routing_dir = list(setup_dirs.items())[0]
            for routing_type, routing_dir in setup_dirs.items():

                routing_dataset_dir = routing_dir / dataset_dir

                data = AMData().load(
                    directories=[routing_dataset_dir], features=[feature]
                )
                array = data.array
                meta = data.meta
                arrays.append(array)
                metas.append(meta)

            meta, array = AMData.concatenate(
                direction="sample",
                metas=metas,
                arrays=arrays,
            )
            data = AMData(array=array, meta=meta)

            out_dataset_dir = dir_out / dataset_dir
            data.save(directory=out_dataset_dir)
