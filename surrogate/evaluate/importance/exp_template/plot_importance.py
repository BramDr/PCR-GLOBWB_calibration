import pathlib as pl
import pickle as pkl

import pandas as pd
import plotnine as pn

functions_dir = pl.Path("../../../setup/transfer/functions")
save_dir = pl.Path("../../../importance/{train_subdir}/saves")
out_dir = pl.Path("saves")
dataset = "output"

save_dataset_dirs = save_dir.rglob(f"{dataset}/")
save_dataset_dirs = sorted(save_dataset_dirs)

save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)
    print(f"dataset_dir: {dataset_dir}")

    function = dataset_dir.parent.name
    functions_function_dir = functions_dir / function

    out_dataset_dir = out_dir / dataset_dir

    importance_files = save_dataset_dir.rglob("*_importance.csv")
    importance_files = sorted(importance_files)

    importances = []
    for importance_file in importance_files:
        importance = pd.read_csv(importance_file)
        importances.append(importance)
    importance = pd.concat(importances)

    importance = importance.groupby(["in_feature", "out_feature"])
    importance = importance.agg({"mse": "mean"})
    importance = importance.reset_index()

    features = importance["out_feature"].unique()

    ggplts = []

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        function_file = functions_function_dir / f"{feature}_func.pkl"
        with open(function_file, "rb") as f:
            instance = pkl.load(f)
        correct_features = instance.features

        importance_feature = importance[importance["out_feature"] == feature]
        importance_feature = importance_feature.sort_values(
            by="mse", ascending=False
        )

        input_features = importance_feature["in_feature"].values
        input_features = input_features[:15]  # limit to top 15 features
        input_features_labels = [
            f if f not in correct_features else f"**{f.upper()}**"
            for f in input_features
        ]

        ggplt = pn.ggplot()
        ggplt += pn.geom_bar(
            data=importance_feature,
            mapping=pn.aes(x="in_feature", y="mse"),
            stat="identity",
            position="dodge",
        )
        ggplt += pn.ggtitle(
            f"{feature}",
        )
        ggplt += pn.scale_x_discrete(
            name="input feature",
            limits=input_features,
            labels=input_features_labels,
        )
        ggplt += pn.scale_y_continuous(name="importance")
        ggplt += pn.theme(
            panel_background=pn.element_blank(),
            panel_grid_major=pn.element_blank(),
            panel_grid_minor=pn.element_blank(),
            axis_text_x=pn.element_text(rotation=45, hjust=1),
        )

        ggplts.append(ggplt)

    plot_out = out_dataset_dir.parent / (out_dataset_dir.stem + "_imp.pdf")
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    pn.save_as_pdf_pages(ggplts, plot_out)
