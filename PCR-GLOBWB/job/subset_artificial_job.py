import pathlib as pl
import sys
import re

domains = [f"M{d:02d}" for d in range(1, 54)]

# Optionally pass the file(s) to subset, e.g. the independent parameter run
job_files = [pl.Path(f) for f in sys.argv[1:]] or [pl.Path("05min_artificial.sh")]

job_file = job_files[0]
for job_file in job_files:
    print(f"job_file: {job_file}")

    domain = domains[0]
    for domain in domains:
        print(f"domain: {domain}")

        job_out = pl.Path(job_file.stem) / "domains" / domain
        job_out = job_out / job_file.name

        # replace patterns in job file
        with open(job_file, "r") as file:
            job = file.read().format(domain=domain)

        job_out.parent.mkdir(parents=True, exist_ok=True)
        with open(job_out, "w") as file:
            file.write(job)

        log_file = re.search(r"--output\s+(.*)", job).group(1)
        log_file = pl.Path(log_file)
        log_file = ".." / log_file
        log_file.parent.mkdir(parents=True, exist_ok=True)
