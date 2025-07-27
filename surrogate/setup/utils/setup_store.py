import numpy as np


def setup_store_meta(
    array: np.ndarray,
    samples: np.ndarray,  # int
    s_mapping: np.ndarray,  # int
    original_lons: np.ndarray | None = None,  # float
    original_lats: np.ndarray | None = None,  # float
    dates: np.ndarray | None = None,  # dt.date
    original_dates: np.ndarray | None = None,  # dt.date
    d_mapping: np.ndarray | None = None,  # int
) -> dict:

    # remove unnecessary information
    if original_lons is not None:
        if original_lons.size == samples.size:
            original_lons = None
    if original_lats is not None:
        if original_lats.size == samples.size:
            original_lats = None
    if original_dates is not None:
        if original_dates.size == dates.size:
            original_dates = None
    if np.equal(s_mapping, np.arange(samples.size)).all():
        s_mapping = None
    if np.equal(s_mapping, np.zeros(samples.size)).all():
        s_mapping = None
    if np.equal(d_mapping, np.arange(dates.size)).all():
        d_mapping = None
    if np.equal(d_mapping, np.zeros(dates.size)).all():
        d_mapping = None

    samples = samples.tolist()
    dates = dates.tolist()
    if s_mapping is not None:
        s_mapping = s_mapping.tolist()
    if d_mapping is not None:
        d_mapping = d_mapping.tolist()
    if original_lons is not None:
        original_lons = original_lons.tolist()
    if original_lats is not None:
        original_lats = original_lats.tolist()
    if original_dates is not None:
        original_dates = original_dates.tolist()

    meta = {
        "samples": samples,
        "dates": dates,
        "spatial_mapping": s_mapping,
        "date_mapping": d_mapping,
        "original_lons": original_lons,
        "original_lats": original_lats,
        "original_dates": original_dates,
    }

    # Sanity check
    if meta["spatial_mapping"] is not None:
        assert array.shape[1] > max(meta["spatial_mapping"])
        assert len(meta["samples"]) == len(meta["spatial_mapping"])
    else:
        assert array.shape[1] == len(meta["samples"]) or array.shape[1] == 1
    if meta["date_mapping"] is not None:
        assert array.shape[0] > max(meta["date_mapping"])
        assert len(meta["dates"]) == len(meta["date_mapping"])
    else:
        assert array.shape[0] == len(meta["dates"]) or array.shape[0] == 1
    if meta["original_lons"] is not None:
        assert array.shape[1] == len(meta["original_lons"])
    if meta["original_lats"] is not None:
        assert array.shape[1] == len(meta["original_lats"])
    if meta["original_dates"] is not None:
        assert array.shape[0] == len(meta["original_dates"])

    return meta
