import pathlib as pl
import subprocess

from finished import finished

job_dir = pl.Path("job/05min_artificial")

job_files = job_dir.rglob(f"*.sh")
job_files = sorted(job_files)

assert len(job_files) == 53

for job_file in job_files:
    job_relative = job_file.relative_to(job_dir)
    print(f"job_relative: {job_relative}")

    if finished(job_file):
        print("Simulation already finished, skipping")
        continue

    subprocess.run(["sbatch", str(job_file)])
