import matplotlib.pyplot as plt
import pathlib as pl
import pandas as pd

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")
seed = 19920223

base_fraction = 1 / 8
test_fraction = 1 / 3
validate_fraction = 1 / 4

stations_file = save_dir / "all_stations.parquet"
stations = pd.read_parquet(stations_file)

stations = stations.loc[stations["area"] > 2500]
print(f"stations.index.size: {stations.index.size}")

stations = stations.loc[stations["area"] < 200000]
print(f"stations.index.size: {stations.index.size}")

plt.scatter(stations["long"], stations["lat"], s=1)
plt.show()

subset_nsamples = int(stations.index.size * base_fraction)
test_nsamples = int(subset_nsamples * test_fraction)
train_nsamples = subset_nsamples - test_nsamples
train_validate_nsamples = int(train_nsamples * validate_fraction)
train_train_nsamples = train_nsamples - train_validate_nsamples

subset_stations = stations.sample(n=subset_nsamples, random_state=seed, axis=0)

train_stations = subset_stations.sample(
    n=train_train_nsamples, random_state=seed, axis=0
)
subset_stations = subset_stations.drop(train_stations.index, axis=0)
train_stations = train_stations.sort_values(by="area")
train_stations = train_stations.iloc[[0, -1]]
train_stations = train_stations.sort_index()

validate_stations = subset_stations.sample(
    n=train_validate_nsamples, random_state=seed, axis=0
)
subset_stations = subset_stations.drop(validate_stations.index, axis=0)
validate_stations = validate_stations.sort_values(by="area")
validate_stations = validate_stations.iloc[[0, -1]]
validate_stations = validate_stations.sort_index()

test_stations = subset_stations.sample(
    n=test_nsamples, random_state=seed, axis=0
)
subset_stations = subset_stations.drop(test_stations.index, axis=0)
test_stations = test_stations.sort_values(by="area")
test_stations = test_stations.iloc[[0, -1]]
test_stations = test_stations.sort_index()

print(
    "samples {}: train {}, validate {} and test {}".format(
        subset_nsamples,
        train_stations.index.size,
        validate_stations.index.size,
        test_stations.index.size,
    )
)

# train_stations_out = out_dir / 'train' / 'stations.parquet'
# train_stations_out.parent.mkdir(parents=True, exist_ok=True)
# train_stations.to_parquet(train_stations_out)

# validate_stations_out = out_dir / 'validate' / 'stations.parquet'
# validate_stations_out.parent.mkdir(parents=True, exist_ok=True)
# validate_stations.to_parquet(validate_stations_out)

# test_stations_out = out_dir / 'test' / 'stations.parquet'
# test_stations_out.parent.mkdir(parents=True, exist_ok=True)
# test_stations.to_parquet(test_stations_out)

train_stations["subset"] = "train"
validate_stations["subset"] = "validate"
test_stations["subset"] = "test"
subset_stations = pd.concat([train_stations, validate_stations, test_stations])
subset_stations = subset_stations.sort_index()

subset_stations_out = out_dir / "stations.parquet"
subset_stations_out.parent.mkdir(parents=True, exist_ok=True)
subset_stations.to_parquet(subset_stations_out)
