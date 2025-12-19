import pathlib as pl

import pcraster as pcr
import numpy as np
import matplotlib.pyplot as plt

arno_dir = pl.Path("arnoBeta")

arno_files = arno_dir.rglob("*.map")
arno_files = sorted(arno_files)

arno_file = arno_files[0]
for arno_file in arno_files:
    print(f"arno_file: {arno_file}")

    pcr.setclone(str(arno_file))
    arno = pcr.readmap(str(arno_file))
    values = pcr.pcr2numpy(arno, np.nan)
    print(
        "arnoBeta",
        f"{np.nanpercentile(values, 2):.4f}",
        f"{np.nanpercentile(values, 50):.4f}",
        f"{np.nanpercentile(values, 98):.4f}",
    )
    # plt.hist(values.flatten(), bins=32)
    # plt.title(f"arnoBeta")
    # plt.show()
