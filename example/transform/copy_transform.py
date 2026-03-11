import pathlib as pl
import shutil as sh

save_dirs = {
    pl.Path("../../surrogate/transform/landsurface/saves"): pl.Path(
        "landsurface/saves"
    ),
    pl.Path("../../surrogate/transform/routing/saves"): pl.Path(
        "routing/saves"
    ),
    pl.Path("../../surrogate/transform/transfer/saves"): pl.Path(
        "transfer/saves"
    ),
}

save_dir, out_dir = list(save_dirs.items())[0]
for save_dir, out_dir in save_dirs.items():
    print(f"save_dir: {save_dir}")

    transformer_files = save_dir.rglob("*_transformer.pkl")
    transformer_files = sorted(transformer_files)

    for transformer_file in transformer_files:
        transformer_relative = transformer_file.relative_to(save_dir)
        transformer_out = out_dir / transformer_relative
        transformer_out.parent.mkdir(parents=True, exist_ok=True)
        sh.copy(transformer_file, transformer_out)
