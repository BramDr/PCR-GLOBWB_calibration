import pathlib as pl
import subprocess as sp

scripts = [
    pl.Path("compare_data.py"),
    pl.Path("compare_data_river.py"),
    pl.Path("compare_data_lake.py"),
    pl.Path("compare_data_reservoir.py"),
]
for script in scripts:
    print(f"script: {script}")
    script_path = pl.Path(__file__).parent / script
    sp.run(["python", str(script_path)], capture_output=True, text=True)
