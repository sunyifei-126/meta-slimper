"""Convert locally downloaded MovieLens 1M into chronological rating requests.

Public source: https://grouplens.org/datasets/movielens/1m/
The task predicts rating >= 4 among observed ratings. Histories contain only
strictly earlier ratings. Earlier evaluation events become available online.
"""

import argparse
import json
from collections import defaultdict, deque
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

from meta_slimper import FeatureSchema, SlimPerConfig, SparseFeature


def prepare(source, output, max_history=128):
    if max_history < 1:
        raise ValueError("max_history must be positive")
    source, output = Path(source), Path(output)
    movies = {}
    for line in (source / "movies.dat").read_text(encoding="latin-1").splitlines():
        movie_id, _, genres = line.split("::")
        movies[int(movie_id)] = genres.split("|")
    genre_ids = {
        name: index + 2
        for index, name in enumerate(
            sorted({genre for genres in movies.values() for genre in genres})
        )
    }
    ratings = [
        tuple(map(int, line.split("::")))
        for line in (source / "ratings.dat").read_text().splitlines()
    ]
    if len(ratings) < 10 or any(not 1 <= rating <= 5 for _, _, rating, _ in ratings):
        raise ValueError("Expected at least ten ratings with integer values from 1 to 5")
    ratings.sort(key=lambda row: (row[3], row[0], row[1]))
    train_end = ratings[int(len(ratings) * 0.8) - 1][3]
    valid_end = ratings[int(len(ratings) * 0.9) - 1][3]
    counts = {"train": 0, "valid": 0, "test": 0}
    output.mkdir(parents=True, exist_ok=True)
    histories = defaultdict(lambda: deque(maxlen=max_history))
    with ExitStack() as stack:
        files = {name: stack.enter_context((output / f"{name}.jsonl").open("w")) for name in counts}
        for timestamp, concurrent in groupby(ratings, key=lambda row: row[3]):
            concurrent = list(concurrent)
            split = (
                "train" if timestamp <= train_end else "valid" if timestamp <= valid_end else "test"
            )
            for user, movie, rating, _ in concurrent:

                def item_features(item):
                    return {"item_id": item + 1, "genres": [genre_ids[g] for g in movies[item]]}

                history = [
                    {
                        "sparse": item_features(item),
                        "action": score,
                        "delta_seconds": timestamp - event_time,
                        "watch_seconds": 0.0,
                    }
                    for item, score, event_time in histories[user]
                ]
                record = {
                    "request_id": f"rating-{user}-{movie}-{timestamp}",
                    "timestamp": timestamp,
                    "user": {
                        "sparse": {"user_id": user + 1},
                        "dense": [len(history) / max_history],
                    },
                    "history": history,
                    "candidates": [
                        {
                            "id": str(movie),
                            "sparse": item_features(movie),
                            "labels": {"liked": int(rating >= 4)},
                        }
                    ],
                }
                files[split].write(json.dumps(record) + "\n")
                counts[split] += 1
            # Equal-time events are appended together, preventing tie-order leakage.
            for user, movie, rating, _ in concurrent:
                histories[user].append((movie, rating, timestamp))
    if min(counts.values()) == 0:
        raise ValueError("Timestamp ties produced an empty split; use a larger input sample")
    item_feature = SparseFeature("item_id", max(movies) + 2)
    genre_feature = SparseFeature("genres", len(genre_ids) + 2)
    schema = FeatureSchema(
        user_sparse=(SparseFeature("user_id", max(row[0] for row in ratings) + 2),),
        candidate_sparse=(item_feature, genre_feature),
        event_sparse=(item_feature, genre_feature),
        user_dense_dim=1,
        tasks=("liked",),
        num_actions=6,
    )
    metadata = {
        "dataset": "MovieLens 1M",
        "source": "https://grouplens.org/datasets/movielens/1m/",
        "train_end_timestamp": train_end,
        "valid_end_timestamp": valid_end,
        "counts": counts,
        "genres": genre_ids,
        "task": "rating >= 4 among observed ratings",
        "history_protocol": "rolling, strictly earlier",
    }
    for name, value in (
        ("schema", schema.to_dict()),
        ("config", SlimPerConfig(max_history=max_history).to_dict()),
        ("preprocessing", metadata),
    ):
        (output / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, help="Directory containing movies.dat and ratings.dat"
    )
    parser.add_argument("--output", default="data/movielens")
    parser.add_argument("--max-history", type=int, default=128)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.max_history), indent=2))
