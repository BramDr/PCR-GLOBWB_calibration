import pathlib as pl
import os

save_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
out_dir = pl.Path("saves")
datasets = ["input", "output"]

subsets = [d.stem for d in save_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    dataset = datasets[0]
    for dataset in datasets:
        print(f"dataset: {dataset}")

        save_subset_dir = save_dir / subset
        save_dataset_dir = save_subset_dir / dataset
        save_files = [f for f in save_dataset_dir.rglob("*") if f.is_file()]
        save_files = sorted(save_files)

        if len(save_files) == 0:
            continue

        save_subset_dir = save_dir / subset
        save_functions_dir = save_subset_dir / functions_subdir
        functions = [
            d.stem for d in save_functions_dir.iterdir() if d.is_dir()
        ]
        functions = sorted(functions)

        function = functions[0]
        for function in functions:
            print(f"function: {function}")

            out_subset_dir = out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / dataset

            # create simlinks between save_files and out_files
            # save_file = save_files[0]
            for save_file in save_files:
                subdir = save_file.relative_to(save_dataset_dir).parent
                out_subdir_dir = out_dataset_dir / subdir
                save_out = out_subdir_dir / save_file.name
                if save_out.exists():
                    if save_out.is_symlink():
                        os.unlink(save_out)
                    else:
                        raise FileExistsError(
                            f"File exists and is not a symlink: {save_out}"
                        )
                save_out.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(save_file.resolve(), save_out.resolve())
