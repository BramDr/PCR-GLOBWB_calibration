import pathlib as pl
import subprocess as sp

scripts = [
    pl.Path("save_anomaly.py"),
    pl.Path("save_anomaly_river.py"),
    pl.Path("save_anomaly_lake.py"),
    pl.Path("save_anomaly_reservoir.py"),
]
for script in scripts:
    print(f"script: {script}")
    script_path = pl.Path(__file__).parent / script
    sp.run(["python", str(script_path)], capture_output=True, text=True)
