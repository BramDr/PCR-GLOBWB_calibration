import pathlib as pl
import pstats

profile_file = pl.Path("profile_stats.txt")

stats = pstats.Stats(str(profile_file))
stats.sort_stats(pstats.SortKey.TIME)
stats.print_stats(0.1)
stats.sort_stats(pstats.SortKey.CUMULATIVE)
stats.print_stats(0.1)
