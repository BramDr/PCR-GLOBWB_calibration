import pathlib as pl

import pandas as pd

save_dir = pl.Path("saves")

importance_files = save_dir.rglob("importance.csv")
importance_files = sorted(importance_files)

importance_file = importance_files[0]
for importance_file in importance_files:
    print(f"importance_file: {importance_file}")

    importance = pd.read_csv(importance_file)

    features = importance["in_feature"].unique()

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        importance_out = importance_file.parent / f"{feature}_importance.csv"
        if importance_out.exists():
            print("Exists, skipping")
            continue

        importance_feature = importance[importance["in_feature"] == feature]

        importance_out.parent.mkdir(parents=True, exist_ok=True)
        importance_feature.to_csv(importance_out, index=False)

    importance_file.unlink()
