def subset_rank_list(
    rank: int,
    world_size: int,
    values: list,
) -> list:
    return [v for i, v in enumerate(values) if i % world_size == rank]


def subset_rank_dict(
    rank: int,
    world_size: int,
    values: dict,
) -> dict:
    return {
        k: v
        for i, (k, v) in enumerate(values.items())
        if i % world_size == rank
    }


def subset_rank_stations(
    rank: int,
    world_size: int,
    stationss: dict[str, list],
) -> dict:

    return {
        k: subset_rank_list(rank, world_size, v) for k, v in stationss.items()
    }


def subset_rank_detailsss(
    rank: int,
    world_size: int,
    detailsss: dict[str, dict],
) -> dict:
    return {
        k: {k: subset_rank_dict(rank, world_size, v) for k, v in d.items()}
        for k, d in detailsss.items()
    }
