import pathlib as pl
import optuna as op
import optuna.visualization as vis
import pandas as pd

tune_dir = pl.Path("../../../tune/transfer/saves")

database_files = tune_dir.rglob("optimization.db")
database_files = sorted(database_files)

database_file = database_files[0]
for database_file in database_files:
    print(f"database_file: {database_file}")

    storage = op.storages.RDBStorage(
        url=f"sqlite:///{database_file.as_posix()}"
    )
    studies = storage.get_all_studies()
    study_names = [study.study_name for study in studies]

    paramss = []

    study_name = study_names[0]
    for study_name in study_names:
        print(f"study_name: {study_name}")

        study = op.load_study(study_name=study_name, storage=storage)

        trails = study.trials_dataframe()
        trails = trails.sort_values(by="value", ascending=True)

        param_columns = [c for c in trails.columns if c.startswith("params_")]
        best_trials = trails[param_columns].iloc[:10]

        best_trials = best_trials[param_columns]
        best_trials = best_trials.rename(
            columns={
                "params_transformer_type": "transformer_type",
                "params_dropout_rate": "dropout_rate",
                "params_hidden_size": "hidden_size",
                "params_learning_rate": "learning_rate",
                "params_n_linear": "n_linear",
                "params_sample_size": "sample_size",
            }
        )
        best_trials = best_trials.astype(
            {
                "dropout_rate": "float32",
                "hidden_size": "int32",
                "learning_rate": "float32",
                "n_linear": "int32",
                "sample_size": "float32",
                "transformer_type": "category",
            }
        )

        params1 = best_trials.aggregate(
            {
                "dropout_rate": "mean",
                "hidden_size": "mean",
                "learning_rate": "mean",
                "n_linear": "mean",
                "sample_size": "mean",
            }
        )
        params2 = best_trials.aggregate({"transformer_type": "mode"})

        params = params1.to_dict()
        params["transformer_type"] = params2["transformer_type"].values[0]
        params = pd.DataFrame(params, index=[0])

        params["study_name"] = study_name
        paramss.append(params)

    params = pd.concat(paramss, axis=0)

    for key, value in params.items():
        print(f"{key}: {value}")

    fig = vis.plot_param_importances(study)
    fig.show()

    fig = op.visualization.plot_contour(
        study,
        params=["transformer_type", "dropout_rate"],
    )
    fig.show()
