import pandas as pd
import numpy as np


def get_id_sequence(
    index: int,
    ldd: pd.DataFrame,
    max_tries: int = 100000,
) -> list[np.ndarray]:

    ldd = ldd.loc[~ldd["pit"]]
    ldd_downstream = ldd["downstream"].to_numpy()
    ldd_index = ldd.index.to_numpy()

    sequence = []

    indices = np.array([index])
    sequence.append(indices)

    iteration = 0
    for iteration in range(max_tries):

        upstream_sel = np.isin(ldd_downstream, indices)
        if not upstream_sel.any():
            break

        indices = ldd_index[upstream_sel]
        sequence.append(indices)

    if iteration == max_tries - 1:
        print(len(sequence))
        print(sequence[-1])
        print(sequence[-2])
        print(ldd.loc[upstream_sel])
        raise ValueError("iteration reached max tries")

    return sequence
