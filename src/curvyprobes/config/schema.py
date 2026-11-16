"""Frozen configuration (spec 5.3): one value object per concern; each command's top-level config (step 10) combines
them. Containers are tuples, no dataclass ever reaches json.dumps (rows stay dict literals in today's key order), and
every default is read from the pre-registration modules, so there is one source for each value.

Persistence semantics of the old global mutations are reproduced where a command builds its config (spec 5.3):
--fit-seed/--hidden only for physics refits, --alpha for every reader, tf's per-seed init seed for one fit.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

from curvyprobes.config import prereg_labels, prereg_stats


MULTISCALE_KS: Tuple[int, ...] = (16, 64, 256, 1024, 2048)
"""The multi-scale radius control (runners/09_physics_probe_facing_run.py MULTISCALE_KS)."""


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """prereg_stats.TRAIN_CFG; early_stop_patience is the literal MAX_EPOCHS + 1 evaluated once at import (pcp:108)."""

    lr: float = prereg_stats.TRAIN_CFG["lr"]
    weight_decay: float = prereg_stats.TRAIN_CFG["weight_decay"]
    batch: int = int(prereg_stats.TRAIN_CFG["batch"])
    lip_weight: float = prereg_stats.TRAIN_CFG["lip_weight"]
    fps_pretrain_epochs: int = int(prereg_stats.TRAIN_CFG["fps_pretrain_epochs"])
    early_stop_patience: int = int(prereg_stats.TRAIN_CFG["early_stop_patience"])
    early_stop_min_delta: float = prereg_stats.TRAIN_CFG["early_stop_min_delta"]
    wallclock_ceiling_s: float = prereg_stats.TRAIN_CFG["wallclock_ceiling_s"]

    def as_cfg(self, max_epochs: int) -> Dict[str, Any]:
        """The dict train_plain_ae reads, with the key order and value types of `cfg = dict(pcp.TRAIN_CFG);
        cfg["max_epochs"] = max_epochs` (ppf:110, runner:130-131)."""
        return {
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch": self.batch,
            "lip_weight": self.lip_weight,
            "fps_pretrain_epochs": self.fps_pretrain_epochs,
            "early_stop_patience": self.early_stop_patience,
            "early_stop_min_delta": self.early_stop_min_delta,
            "wallclock_ceiling_s": self.wallclock_ceiling_s,
            "max_epochs": max_epochs,
        }


@dataclass(frozen=True, slots=True)
class AEConfig:
    hidden: Tuple[int, ...] = prereg_stats.AE_HIDDEN
    activation: str = prereg_stats.AE_ACTIVATION
    max_epochs: int = prereg_stats.MAX_EPOCHS
    torch_init_seed: int = prereg_stats.TORCH_INIT_SEED
    train: TrainConfig = field(default_factory=TrainConfig)


@dataclass(frozen=True, slots=True)
class SplitConfig:
    split_seed: int = prereg_stats.SPLIT_SEED
    holdout_fraction: float = prereg_stats.HOLDOUT_FRACTION


@dataclass(frozen=True, slots=True)
class AnchorConfig:
    n_anchors: int = prereg_stats.N_ANCHORS
    anchor_seed: int = prereg_stats.ANCHOR_DRAW_SEED
    k: int = prereg_stats.K_NEIGHBOURS
    multiscale_ks: Tuple[int, ...] = MULTISCALE_KS


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    alpha: float = prereg_stats.ALPHA_RIDGE
    n_folds: int = prereg_stats.N_OOF_FOLDS
    fold_seed: int = prereg_stats.OOF_FOLD_SEED
    min_finite: int = prereg_stats.MIN_FINITE_NEIGHBOURS


@dataclass(frozen=True, slots=True)
class NullConfig:
    n_permutations: int
    permutation_seed: int = prereg_stats.PERMUTATION_SEED


@dataclass(frozen=True, slots=True)
class GeometryConfig:
    projection: str = prereg_stats.DECODER_IMAGE_PROJECTION
    min_image_norm: float = prereg_stats.MIN_IMAGE_NORM


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    threads: int
    device: str = "cpu"
    deterministic: bool = False


@dataclass(frozen=True, slots=True)
class EmbeddingSource:
    """Which embeddings reader a command uses: the sealed HF loader with its npz cache, or one of the two parquet shims
    (pfs and ns print a [shim] line; rr's does not), spec 5.2 principle 3."""

    reader: Literal["hf_cached", "parquet_shim_pfs_ns", "parquet_shim_rr"]
    parquet_path: Optional[str] = None
    column: Optional[str] = None
    expected_rows: Optional[int] = None
    normalize: bool = True


@dataclass(frozen=True, slots=True)
class LabelSource:
    """Which label reader: the sharded HF read, a local table read at install time (pfs) or at call time (ns, rr)."""

    reader: Literal["hf_sharded", "local_install_time", "local_call_time"]
    label_table: Optional[str] = None
    column_map: Tuple[Tuple[str, str], ...] = tuple(prereg_labels.LABEL_COLUMN_MAP.items())
    sentinels: Tuple[float, ...] = prereg_labels.SENTINEL_VALUES
    repo: str = prereg_labels.LABEL_REPO
    revision: str = prereg_labels.LABEL_REVISION
    split: str = prereg_labels.LABEL_SPLIT
    n_shards: int = prereg_labels.LABEL_N_SHARDS
    expected_rows: Optional[int] = None


@dataclass(frozen=True, slots=True)
class DomainFlags:
    expected_rows: Optional[int] = None
    label_map: Literal["galaxy", "identity"] = "galaxy"
    d_file_sha256: Optional[str] = None


@dataclass(frozen=True, slots=True)
class DataConfig:
    embeddings: EmbeddingSource
    labels: LabelSource
    label_names: Tuple[str, ...]
    assumed_offset: int = prereg_labels.ALIGNMENT_ASSUMED_OFFSET
    domain: DomainFlags = field(default_factory=DomainFlags)


@dataclass(frozen=True, slots=True)
class RecordTarget:
    path: Path
    production_stems: Tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NormalScalingConfig:
    """normal-scaling: its flags as parsed (the names run reads, ns:128-142) and what the global assignments set."""

    mode: str
    d: int
    labels: str
    geometry_npz: Optional[str]
    parquet_path: Optional[str]
    embedding_column: Optional[str]
    label_table: Optional[str]
    record_path: str
    arrays_out: Optional[str]
    threads: int
    seed: int
    expected_rows: Optional[int]
    label_map: str
    d_file_sha256: Optional[str]
    data: DataConfig
    runtime: RuntimeConfig
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    ae: AEConfig = field(default_factory=AEConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    alpha_table: Optional[str] = (
        None  # a committed alpha-select record: per-label alpha* (probes/alpha_star.py)
    )
    controls: bool = False  # --controls: the rows of experiments/normal_scaling_controls.py


def data_config(
    labels: str,
    parquet_path: Optional[str],
    embedding_column: Optional[str],
    label_table: Optional[str],
    expected_rows: Optional[int],
    label_map: Literal["galaxy", "identity"],
    d_file_sha256: Optional[str],
    label_reader: Literal["local_install_time", "local_call_time"],
) -> DataConfig:
    """What apply_domain_flags and the pfs/ns loader shims set in physics_labels before any load (pfs:84-90, 248-285;
    ns:156-186), as values: the expected row count (--expected-rows, else the frozen count), the identity label map
    without sentinels (--label-map identity), the parquet shim when a parquet path is given (its column is
    --embedding-column only when that is given too, else the frozen column), the local label table when one is given.
    The caller passes parquet_path and label_table only where the runner installed the shim (ns: physics mode only;
    pfs: any mode)."""
    expected = int(expected_rows) if expected_rows is not None else prereg_labels.EXPECTED_N_PHYSICS_ROWS
    names = tuple(labels.split(","))
    identity = label_map == "identity"
    column_map = tuple((n, n) for n in names) if identity else tuple(prereg_labels.LABEL_COLUMN_MAP.items())
    sentinels: Tuple[float, ...] = () if identity else prereg_labels.SENTINEL_VALUES
    if parquet_path:
        emb = EmbeddingSource(
            "parquet_shim_pfs_ns", parquet_path, embedding_column or prereg_labels.PHYSICS_COLUMN, expected
        )
    else:
        emb = EmbeddingSource("hf_cached", prereg_labels.PHYSICS_PARQUET_PATH, prereg_labels.PHYSICS_COLUMN, expected)
    if label_table:
        lab = LabelSource(label_reader, label_table, column_map, sentinels, expected_rows=expected)
    else:
        lab = LabelSource("hf_sharded", None, column_map, sentinels, expected_rows=expected)
    return DataConfig(emb, lab, names, domain=DomainFlags(expected_rows, label_map, d_file_sha256))


@dataclass(frozen=True, slots=True)
class ThinConfig:
    """normal-scaling-thin: its flags as parsed (thin:54-59)."""

    parquet_path: str
    embedding_column: str
    arrays_npz: str
    out: str
    threads: int
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    split: SplitConfig = field(default_factory=SplitConfig)


@dataclass(frozen=True, slots=True)
class RobustnessConfig:
    """review-robustness: its flags as parsed (rr:353-370) and what the global assignments set."""

    encoder: str
    geometry_npz: Optional[str]
    geometry_sha256: Optional[str]
    parquet_path: Optional[str]
    embedding_column: Optional[str]
    label_table: Optional[str]
    label_table_sha256: Optional[str]
    published_split: Optional[str]
    published_cf: Optional[str]
    published_cf_record: Optional[str]
    guard: str
    threads: int
    record_path: str
    n_perm: int
    n_boot: int
    smoke: bool
    labels: str
    d: int
    expected_rows: Optional[int]
    label_map: str
    d_file_sha256: Optional[str]
    data: DataConfig
    runtime: RuntimeConfig
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    ae: AEConfig = field(default_factory=AEConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    alpha_table: Optional[str] = (
        None  # a committed alpha-select record: per-label alpha* (probes/alpha_star.py)
    )


@dataclass(frozen=True, slots=True)
class TensorFidelityConfig:
    """tensor-fidelity: its flags as parsed (tf:260-271)."""

    mode: str
    n: Optional[int]
    noise: float
    seed: int
    threads: int
    device: str
    deterministic: bool
    max_epochs: Optional[int]
    record_path: str
    runtime: RuntimeConfig
    ae: AEConfig = field(default_factory=AEConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)


@dataclass(frozen=True, slots=True)
class AdjudicationConfig:
    """adjudicate: its flags as parsed (adj:448-458)."""

    mode: str
    noise: str
    record_path: str
    threads: int
    device: str
    seed: int
    max_epochs: Optional[int]
    runtime: RuntimeConfig
    ae: AEConfig = field(default_factory=AEConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)


@dataclass(frozen=True, slots=True)
class FixtureDecodabilityConfig:
    """fixture-decodability: its flags as parsed (fx:291-303)."""

    mode: str
    gammas: str
    pool_multiple: int
    skip_decoder: bool
    record_path: str
    threads: int
    device: str
    seed: int
    max_epochs: Optional[int]
    n_permutations: Optional[int]
    runtime: RuntimeConfig
    ae: AEConfig = field(default_factory=AEConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)


@dataclass(frozen=True, slots=True)
class FixtureProbeFacingConfig:
    """fixture-probe-facing: its flags as parsed (fpf:234-244)."""

    mode: str
    gammas: str
    labels: str
    pool_multiple: int
    record_path: str
    threads: int
    seed: int
    n_permutations: Optional[int]
    runtime: RuntimeConfig
    split: SplitConfig = field(default_factory=SplitConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)


@dataclass(frozen=True, slots=True)
class FixtureProbeFacingSplitConfig:
    """fixture-probe-facing-split: its flags as parsed (fpfs:167-180)."""

    mode: str
    gammas: str
    labels: str
    pool_multiple: int
    record_path: str
    threads: int
    seed: int
    n_permutations: Optional[int]
    scale_mult: float
    amp_mult: float
    width_mult: float
    runtime: RuntimeConfig
    split: SplitConfig = field(default_factory=SplitConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)


@dataclass(frozen=True, slots=True)
class ProbeFacingConfig:
    """probe-facing: its flags as parsed (ppf:207-217)."""

    mode: str
    d_values: str
    labels: str
    record_path: str
    threads: int
    device: str
    seed: int
    max_epochs: Optional[int]
    n_permutations: Optional[int]
    data: DataConfig
    runtime: RuntimeConfig
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    ae: AEConfig = field(default_factory=AEConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)


@dataclass(frozen=True, slots=True)
class SplitRunConfig:
    """probe-facing-split: its flags as parsed (pfs:212-235, 75-81) and what its global assignments set."""

    mode: str
    d_values: str
    labels: str
    geometry_root: Optional[str]
    record_path: str
    threads: int
    device: str
    deterministic: bool
    seed: int
    n_permutations: Optional[int]
    fit_seed: Optional[int]
    hidden: Optional[str]
    geometry_out: Optional[str]
    parquet_path: Optional[str]
    embedding_column: Optional[str]
    alpha: Optional[float]
    hessian_xfit: bool
    label_table: Optional[str]
    expected_rows: Optional[int]
    label_map: str
    d_file_sha256: Optional[str]
    data: DataConfig
    runtime: RuntimeConfig
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    ae: AEConfig = field(default_factory=AEConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    alpha_table: Optional[str] = (
        None  # a committed alpha-select record: per-label alpha* (probes/alpha_star.py)
    )
    xfit_product: bool = False  # cross-fit product <Hess_A y, Hess_B y>_g (experiments/hessian_denoise.py)
    phi_hessian: bool = False  # Hessian of a smooth predictor phi of the label (experiments/hessian_denoise.py)
    floor_correction: bool = False  # analytic noise-floor correction of ||Hess_M y||^2 (experiments/hessian_floor.py)
