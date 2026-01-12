import pathlib as pl

upstream_dir = pl.Path("domains")
# function = "lin_ilin"
# function = "lin_ipow"
# function = "lin_iroot"
# function = "lin_lin"
# function = "lin_lin_ilin"
# function = "lin_pow"
# function = "lin_pow_ipow"
# function = "lin_root"
# function = "lin_root_iroot"

upstream_files = upstream_dir.rglob(
    f"*/{function}/*/upstreamDischargeAgg_dailyTot_output.nc"
)
upstream_files = sorted(upstream_files)

unfinished = [f"M{i:02d}" for i in range(1, 54)]

for upstream_file in upstream_files:
    upstream_relative = upstream_file.relative_to(upstream_dir)
    domain = upstream_relative.parts[0]
    unfinished.remove(domain)

print(f"Found {len(upstream_files)} upstream files in {upstream_dir}")
print(f"{len(unfinished)} unfinished found")
for domain in unfinished:
    print(f"unfinished: {domain}")
