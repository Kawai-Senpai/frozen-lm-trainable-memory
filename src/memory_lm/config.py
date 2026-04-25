from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B"
    insert_layer: int = 8
    num_slots: int = 20_000
    key_dim: int = 128
    top_k: int = 4


@dataclass
class TrainConfig:
    # data
    train_facts: int = 100
    data_mode: str = "short_code"   # word | short_code | full_code
    max_length: int = 96
    seed: int = 1234

    # optimisation
    steps: int = 3_000
    batch_size: int = 16
    lr_dense: float = 3e-4
    lr_sparse: float = 1e-2

    # logging / output
    log_every: int = 10
    run_name: str = ""


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
