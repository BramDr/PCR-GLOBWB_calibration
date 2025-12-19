import pathlib as pl

from finished import finished

job_dir = pl.Path("job/05min_synthetic")
function = "lin_ipow"

job_files = job_dir.rglob(f"*/{function}/*.sh")
job_files = sorted(job_files)

assert len(job_files) == 53

unfinished = []

for job_file in job_files:
    job_relative = job_file.relative_to(job_dir)
    if finished(job_file):
        continue
    unfinished.append(job_relative)

print(f"{len(unfinished)} unfinished found")
for job_file in unfinished:
    print(f"unfinished: {job_file.parent}")
