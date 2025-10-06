import pathlib as pl
import subprocess as sp

scripts = [
    pl.Path("compare_data_transfer.py"),
    pl.Path("compare_data_landsurface.py"),
    pl.Path("compare_data_routing.py"),
]
for script in scripts:
    print(f"script: {script}")
    script_path = pl.Path(__file__).parent / script
    sp.run(
        ["python", str(script_path)],
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
        text=True,
    )
