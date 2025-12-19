import pathlib as pl
import re

domains = [f"M{d:02d}" for d in range(1, 54)]
functions = [
    "lin_lin",
    "lin_ilin",
    "lin_pow",
    "lin_ipow",
    "lin_root",
    "lin_iroot",
    "lin_lin_ilin",
    "lin_pow_ipow",
    "lin_root_iroot",
]

job_files = [pl.Path("05min_synthetic.sh")]

job_file = job_files[0]
for job_file in job_files:
    print(f"job_file: {job_file}")

    domain = domains[0]
    for domain in domains:
        print(f"domain: {domain}")

        function = functions[0]
        for function in functions:
            print(f"function: {function}")

            job_out = (
                pl.Path(job_file.stem)
                / "domains"
                / domain
                / "functions"
                / function
            )
            job_out = job_out / job_file.name

            # replace patterns in job file
            with open(job_file, "r") as file:
                job = file.read().format(domain=domain, function=function)

            job_out.parent.mkdir(parents=True, exist_ok=True)
            with open(job_out, "w") as file:
                file.write(job)

            log_file = re.search(r"--output\s+(.*)", job).group(1)
            log_file = pl.Path(log_file)
            log_file = ".." / log_file
            log_file.parent.mkdir(parents=True, exist_ok=True)
