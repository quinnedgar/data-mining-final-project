"""
Configuration management for A7 Hybrid Molecule Identification System.
Single source of truth for all paths, tunables, and runtime settings.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import json


@dataclass
class PathConfig:
    raw_train: str = "data/raw/train.parquet"
    raw_test: str = "data/raw/test.parquet"
    sample_submission: str = "data/raw/sample_submission.csv"
    spectrum_summaries: str = "data/processed/spectrum_summaries.parquet"
    structure_aggregates: str = "data/processed/structure_aggregates.parquet"
    structure_props: str = "data/processed/structure_props.parquet"
    coconut_candidates: str = "data/competition_data/coconut_pubchem_candidates/coconut_candidates.parquet"
    pubchem_candidates: str = "data/competition_data/coconut_pubchem_candidates/pubchem_candidates.parquet"
    artifact_root: str = "attempt1/artifacts"


@dataclass
class FeatureConfig:
    bin_width_da: float = 0.01
    loss_bin_width_da: float = 0.02
    max_peaks: int = 80
    min_relative_intensity: float = 1e-3
    sqrt_intensity: bool = True


@dataclass
class MassConfig:
    gate_ppm: float = 10.0
    wide_gate_ppm: float = 25.0
    cluster_ppm: float = 10.0
    min_mass: float = 50.0
    max_mass: float = 2000.0
    mass_sigma_ppm: float = 8.0
    max_hypotheses: int = 2


@dataclass
class CandidateConfig:
    max_candidates_per_tier: int = 5000
    max_ref_spectra_per_structure: int = 40


@dataclass
class FPConfig:
    radius: int = 2
    n_bits: int = 2048
    train_bits: int = 512
    hash_dim: int = 8192
    alpha: float = 1.0
    min_bit_freq: float = 0.01
    max_bit_freq: float = 0.99
    min_set_bits: int = 5
    max_spectra_per_structure: int = 20
    min_precision: float = 0.5


@dataclass
class FusionConfig:
    w_t1: float = 0.35
    w_t2: float = 0.50
    w_mass: float = 0.10
    w_prior: float = 0.05
    w_t3: float = 0.0
    score_normalization: str = "rank"
    mode: str = "rank"
    tier1_floor: float = 0.95
    tier1_ceiling: float = 1.0
    tier2_floor: float = 0.30
    tier2_ceiling: float = 0.55
    w_fp: float = 0.0  # TASK 10: spectrum->fingerprint MLP channel (rank-based)


@dataclass
class FPMLPConfig:
    """TASK 10 spectrum->fingerprint MLP channel (``features/fp_mlp.py``)."""

    model_path: str = "fp_mlp/model.npz"  # relative to artifact_root
    score: str = "loglik"  # loglik | tanimoto | cosine


@dataclass
class Tier2Config:
    """Analog-transfer tunables (Tier 2a) and learned channel (Tier 2b)."""

    analog_top_k: int = 20
    tau: float = 0.1
    beta: float = 0.5
    gamma: float = 0.05
    delta: float = 0.15
    activation_gate: float = 0.99
    learned_beta: float = 0.5


@dataclass
class RuntimeConfig:
    seed: int = 42
    n_jobs: int = -1
    batch_size: int = 1000
    sample_size: Optional[int] = None


@dataclass
class TierConfig:
    tier1: bool = True
    tier2_analog: bool = False
    tier2_learned: bool = False
    tier3: bool = False
    tier3_budget: int = 0
    fp_mlp: bool = False


@dataclass
class Config:
    paths: PathConfig = field(default_factory=PathConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    mass: MassConfig = field(default_factory=MassConfig)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    fp: FPConfig = field(default_factory=FPConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    tier2: Tier2Config = field(default_factory=Tier2Config)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    tiers: TierConfig = field(default_factory=TierConfig)
    fp_mlp: FPMLPConfig = field(default_factory=FPMLPConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path, "r") as f:
            data = json.load(f)
        return cls(
            paths=PathConfig(**data.get("paths", {})),
            features=FeatureConfig(**data.get("features", {})),
            mass=MassConfig(**data.get("mass", {})),
            candidates=CandidateConfig(**data.get("candidates", {})),
            fp=FPConfig(**data.get("fp", {})),
            fusion=FusionConfig(**data.get("fusion", {})),
            tier2=Tier2Config(**data.get("tier2", {})),
            runtime=RuntimeConfig(**data.get("runtime", {})),
            tiers=TierConfig(**data.get("tiers", {})),
            fp_mlp=FPMLPConfig(**data.get("fp_mlp", {})),
        )

    @classmethod
    def load(cls, path: Optional[str] = None) -> "Config":
        if path and Path(path).exists():
            return cls.from_json(path)
        return cls()


DEFAULT_CONFIG = Config()


def load_config(path: Optional[str] = None) -> Config:
    """Load a ``Config`` from JSON, or return defaults when ``path`` is absent."""
    return Config.load(path)


def save_config(config: Config, path: str) -> None:
    """Serialise ``config`` to JSON, creating parent directories."""
    config.to_json(path)