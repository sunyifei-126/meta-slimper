"""Serializable feature contracts and architecture settings."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SparseFeature:
    name: str
    vocabulary_size: int
    embedding_name: str | None = None
    pooling: str = "mean"

    def __post_init__(self):
        for name in (self.name, self.table_name):
            if not name.isidentifier():
                raise ValueError("Feature and embedding names must be Python identifiers")
        if self.vocabulary_size < 2:
            raise ValueError("Vocabulary must include padding ID 0 and unknown ID 1")
        if self.pooling not in ("mean", "sum"):
            raise ValueError("pooling must be mean or sum")

    @property
    def table_name(self):
        return self.embedding_name or self.name


@dataclass(frozen=True)
class FeatureSchema:
    user_sparse: tuple[SparseFeature, ...]
    candidate_sparse: tuple[SparseFeature, ...]
    event_sparse: tuple[SparseFeature, ...]
    user_dense_dim: int = 0
    candidate_dense_dim: int = 0
    tasks: tuple[str, ...] = ("click",)
    num_actions: int = 4

    def __post_init__(self):
        tables = {}
        for group in (self.user_sparse, self.candidate_sparse, self.event_sparse):
            if not group or len({feature.name for feature in group}) != len(group):
                raise ValueError("Each sparse group needs at least one uniquely named feature")
            for feature in group:
                previous = tables.setdefault(feature.table_name, feature.vocabulary_size)
                if previous != feature.vocabulary_size:
                    raise ValueError("Shared embedding tables must have identical vocabulary sizes")
        if min(self.user_dense_dim, self.candidate_dense_dim) < 0:
            raise ValueError("Dense dimensions must be nonnegative")
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("At least one uniquely named task is required")
        if any(not name.isidentifier() for name in self.tasks) or self.num_actions < 2:
            raise ValueError("Invalid task name or action vocabulary size")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ("user_sparse", "candidate_sparse", "event_sparse"):
            values[key] = tuple(SparseFeature(**feature) for feature in values[key])
        values["tasks"] = tuple(values.get("tasks", ("click",)))
        return cls(**values)


@dataclass(frozen=True)
class SlimPerConfig:
    embedding_dim: int = 32
    num_heads: int = 2
    num_layers: int = 3
    kb_slots: int = 8
    query_slots: int = 2
    template_slots: int = 4
    compressed_slots: int = 2
    hidden_dim: int = 128
    dense_dim: int = 16
    task_dim: int = 16
    max_history: int = 128
    context_window: int = 3
    time_buckets: int = 32
    watch_buckets: int = 32
    dropout: float = 0.0
    layerwise_readout: bool = True
    use_matching: bool = True
    use_context: bool = True
    use_history: bool = True

    def __post_init__(self):
        for name in (
            "embedding_dim",
            "num_heads",
            "num_layers",
            "kb_slots",
            "query_slots",
            "template_slots",
            "compressed_slots",
            "hidden_dim",
            "dense_dim",
            "task_dim",
            "max_history",
            "context_window",
            "time_buckets",
            "watch_buckets",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self):
        return asdict(self)
