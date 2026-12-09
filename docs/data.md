# Request data contract

One UTF-8 JSON object per line represents one ranking request. A small complete input is available in `examples/requests.jsonl`, with its schema in `examples/schema.json`.

| Field | Meaning |
| --- | --- |
| `request_id` | Opaque string carried into predictions |
| `user.sparse` | Named integer IDs or lists of IDs |
| `user.dense` | Fixed-width normalized float list |
| `history` | Events in ascending time order, all available at request time |
| `history[].sparse` | Named event content fields |
| `history[].action` | Categorical event action, in `[0, num_actions)` |
| `history[].delta_seconds` | Nonnegative age relative to the request |
| `history[].watch_seconds` | Nonnegative dwell time, zero when unavailable |
| `candidates[].id` | Opaque candidate identifier carried into predictions |
| `candidates[].sparse` | Candidate and candidate-dependent context features |
| `candidates[].dense` | Candidate-dependent normalized float list |
| `candidates[].labels` | Task-name mapping, each target in `[0,1]` or null |

Every request needs at least one candidate. Histories may be empty. Missing sparse fields become empty bags, missing dense groups become zero vectors, and missing labels are masked. If dense values are provided, their width must match the schema. Invalid IDs, nonfinite numbers and negative times raise errors during collation.

## Vocabulary and sharing

Each sparse vocabulary reserves `0` for padding and `1` for unknown values. All real values start at `2`. Fit vocabularies on training data, preserve the mapping for prediction, and map unseen values to `1`. Cardinality includes the reserved IDs. The loader validates already encoded IDs.

`SparseFeature("item_id", 1002)` names an embedding table. Set `embedding_name` to share a table across differently named fields. Shared tables must use identical vocabulary sizes and the same ID semantics. Mean pooling excludes padding from its denominator. Sum pooling is also available.

Each feature group requires at least one sparse feature. Represent an unavailable sparse group with an empty bag under a placeholder feature in the schema. Models support zero dense input dimensions.

## Temporal and task semantics

The collator keeps the last `max_history` events and right-pads the batch. It preserves caller order. Build histories using information available before the prediction timestamp, and omit the candidate's current outcome from history. Precomputed statistics and normalization parameters also need time-aware construction.

Tasks are independent binary objectives. A conditional conversion target can be populated only for eligible clicked impressions and set to null otherwise. Its probability then has that conditional interpretation. The two synthetic tasks, `click` and `engage`, are independently generated demonstration labels.

## MovieLens protocol

The adapter reads `movies.dat` and `ratings.dat` from an extracted MovieLens 1M download. It uses anonymized user IDs, movie IDs and public genre metadata. The output task `liked` is one when the observed rating is at least four. Each record contains one rated candidate, so within-request ranking metrics are undefined for this adapter.

Splits use global timestamp cutoffs at approximately 80% and 90% of ratings. Timestamp ties stay in the same split. Same-time events enter history only after the entire timestamp group has been emitted. The evaluation protocol is rolling history, with model weights fixed during evaluation. Public catalog IDs are allocated in advance, so held-out-only items can have untrained embeddings. When comparing models, keep the same cutoffs, catalog policy and history protocol.

The synthetic demo provides multiple candidates for testing request sharing and ranking metrics. Public dataset downloads and derived data stay under the ignored `data/` directory. Consult the dataset's redistribution and commercial-use terms before sharing derived artifacts. [MovieLens 1M terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)
