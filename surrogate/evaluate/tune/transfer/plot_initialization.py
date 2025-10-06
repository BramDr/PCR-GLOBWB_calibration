import pathlib as pl
import optuna as op
import optuna.visualization as vis

tune_dir = pl.Path("../../../tune/transfer/saves")

database_files = tune_dir.rglob("initialization.db")
database_files = sorted(database_files)

database_file = database_files[0]
for database_file in database_files:
    print(f"database_file: {database_file}")

    storage = op.storages.RDBStorage(
        url=f"sqlite:///{database_file.as_posix()}"
    )
    studies = storage.get_all_studies()
    study_names = [study.study_name for study in studies]

    study_name = study_names[0]
    for study_name in study_names:
        print(f"study_name: {study_name}")

        study = op.load_study(study_name=study_name, storage=storage)
        print(study.best_params)

        fig = vis.plot_param_importances(study)
        fig.show()

        fig = op.visualization.plot_contour(
            study,
            params=["transformer_type", "dropout_rate"],
        )
        fig.show()
