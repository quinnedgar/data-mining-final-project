"""
Orchestrator for the Tier 1 path (C13).

One code path is shared by evaluation and (later) submission.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import numpy as np
import pandas as pd

from ..candidates.generator import CandidateGenerator
from ..config import Config
from ..contracts import EncodedSpectrum, MoleculeQuery, RankedCandidate
from ..corpus.build_spectra import _parse_collision_energy
from ..corpus.mass_index import MassIndex
from ..features.fp_mlp import FPMLP, default_model_path
from ..features.spectrum import SpectrumEncoder
from ..ranking.fusion import fuse_and_rank
from ..tiers.tier1_train import ReferenceIndex, Tier1Artifacts, Tier1Scorer
from ..models.fp_predictor import FPPredictor
from ..tiers.fp_channel import FPChannelScorer
from ..tiers.tier2_external import (
    Tier2Artifacts,
    Tier2Scorer,
    tier1_is_decisive,
)
from .mass import resolve_mass_hypotheses


@dataclass
class Artifacts:
    config: Config
    catalog: pd.DataFrame
    mass_index: MassIndex
    ref_index: ReferenceIndex
    tier1: Tier1Artifacts
    generator: CandidateGenerator
    tier1_scorer: Tier1Scorer
    tier2: Optional[Tier2Artifacts] = None
    tier2_scorer: Optional[Tier2Scorer] = None
    fp_model: Optional[FPPredictor] = None
    fp_channel: Optional[FPChannelScorer] = None


def load_artifacts(config: Config, exclude_keys: Optional[set] = None) -> Artifacts:
    """Load catalog, mass index, reference map, and corpus memmaps."""
    root = Path(config.paths.artifact_root)
    catalog_path = root / "catalogs" / "candidates.parquet"
    indices_dir = root / "indices"
    ref_path = indices_dir / "train_spectra_by_struct.npz"

    missing = [
        str(p)
        for p in (catalog_path, indices_dir / "mass.npy", ref_path)
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing M1 artifacts: " + ", ".join(missing) + ". "
            "Run attempt1/scripts/02_build_catalogs.py first."
        )

    catalog = pd.read_parquet(catalog_path)
    catalog = catalog.set_index("candidate_id", drop=False)
    catalog["in_train"] = catalog["in_train"].astype(bool)
    catalog["in_coconut"] = catalog["in_coconut"].astype(bool)
    catalog["in_pubchem"] = catalog["in_pubchem"].astype(bool)

    mass_index = MassIndex.load(str(indices_dir))
    ref_index = ReferenceIndex.load(str(ref_path), exclude_keys=exclude_keys)
    tier1 = Tier1Artifacts.load(str(root / "spectra"), ref_index)
    generator = CandidateGenerator(
        config,
        mass_index,
        catalog,
        train_keys_with_refs=ref_index.keys_with_refs(),
    )
    tier2 = None
    tier2_scorer = None
    fp_model = None
    fp_channel = None
    if config.tiers.tier2_analog or config.tiers.tier2_learned or config.tiers.fp_mlp:
        tier2 = Tier2Artifacts.load(str(root / "fingerprints"), catalog)
    if config.tiers.fp_mlp:
        model_path = default_model_path(str(root), config.fp_mlp.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"fp_mlp model not found at {model_path}. "
                "Run attempt1/scripts/08_train_fp_mlp.py first."
            )
        fp_channel = FPChannelScorer(FPMLP.load(str(model_path)), config.fp_mlp.score)
    if config.tiers.tier2_analog or config.tiers.tier2_learned:
        tier2_scorer = Tier2Scorer(config=config.tier2, fp_config=config.fp)
        if config.tiers.tier2_learned:
            model_path = root / "models" / "fp_model.joblib"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Tier 2b model not found at {model_path}. "
                    "Run attempt1/scripts/06_train_fp.py first."
                )
            fp_model = FPPredictor.load(str(model_path))
            tier2_scorer.fp_model = fp_model

    return Artifacts(
        config=config,
        catalog=catalog,
        mass_index=mass_index,
        ref_index=ref_index,
        tier1=tier1,
        generator=generator,
        tier1_scorer=Tier1Scorer(
            max_refs=config.candidates.max_ref_spectra_per_structure
        ),
        tier2=tier2,
        tier2_scorer=tier2_scorer,
        fp_model=fp_model,
        fp_channel=fp_channel,
    )


def _first_collision_energy(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return None
        value = value[0]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def make_query(
    molecule_id: str,
    rows: pd.DataFrame,
    encoder: SpectrumEncoder,
) -> MoleculeQuery:
    """Encode raw test rows (one molecule's spectra) into a MoleculeQuery."""
    spectra: list[EncodedSpectrum] = []
    adducts: list[str] = []
    modes: list[str] = []
    ces: list[Optional[float]] = []

    for pos, (_, row) in enumerate(rows.iterrows()):
        ce = _first_collision_energy(row.get("collision_energy_ev"))
        if ce is None:
            ce = _parse_collision_energy(row.get("collision_energy_orig"))
        enc = encoder.encode_spectrum(
            mz=np.asarray(row["ms2_mzs"], dtype=np.float64),
            intensity=np.asarray(row["ms2_normalized_intensities"], dtype=np.float64),
            precursor_mz=float(row["precursor_mz"]),
            adduct=str(row["adduct"]),
            ion_mode=str(row["ionization_mode"]),
            collision_energy=ce,
            spectrum_id=str(row.get("spectrum_id", f"{molecule_id}_{pos}")),
        )
        spectra.append(enc)
        adducts.append(str(row["adduct"]))
        modes.append(str(row["ionization_mode"]))
        ces.append(ce)

    return MoleculeQuery(
        molecule_id=str(molecule_id),
        spectra=tuple(spectra),
        adducts=tuple(adducts),
        ion_modes=tuple(modes),
        collision_energies=tuple(ces),
        num_spectra=len(spectra),
    )


def build_query_from_corpus(
    molecule_id: str,
    spectrum_indices: Sequence[int],
    tier1: Tier1Artifacts,
) -> MoleculeQuery:
    """Build a MoleculeQuery directly from the encoded corpus (evaluation)."""
    spectra: list[EncodedSpectrum] = []
    adducts: list[str] = []
    modes: list[str] = []
    ces: list[Optional[float]] = []

    for idx in spectrum_indices:
        pb, pi, lb, li = tier1.get_ref_arrays(int(idx))
        ce = tier1.collision_energy[int(idx)]
        ce = float(ce) if np.isfinite(ce) else None
        adduct = str(tier1.adduct[int(idx)])
        mode = str(tier1.ionization_mode[int(idx)])
        spectra.append(
            EncodedSpectrum(
                spectrum_id=f"corpus_{int(idx)}",
                peak_bins=pb.astype(np.uint32, copy=False),
                peak_intens=pi.astype(np.float32, copy=False),
                loss_bins=lb.astype(np.uint32, copy=False),
                loss_intens=li.astype(np.float32, copy=False),
                precursor_mz=float(tier1.precursor_mz[int(idx)]),
                adduct=adduct,
                ion_mode=mode,
                collision_energy=ce,
            )
        )
        adducts.append(adduct)
        modes.append(mode)
        ces.append(ce)

    return MoleculeQuery(
        molecule_id=str(molecule_id),
        spectra=tuple(spectra),
        adducts=tuple(adducts),
        ion_modes=tuple(modes),
        collision_energies=tuple(ces),
        num_spectra=len(spectra),
    )


def infer_molecule_with_state(
    query: MoleculeQuery,
    artifacts: Artifacts,
    config: Config,
):
    """Return ``(hypotheses, candidates, ranked)`` with a single inference path."""
    if config.tiers.tier3:
        raise NotImplementedError(
            "Tier 3 is outside the M3 scope; disable it in the config"
        )
    if (config.tiers.tier2_analog or config.tiers.tier2_learned) and artifacts.tier2 is None:
        raise RuntimeError(
            "Tier 2 is enabled but fingerprint artifacts are not loaded; "
            "run attempt1/scripts/03_build_fingerprints.py first"
        )
    if config.tiers.tier2_learned and artifacts.fp_model is None:
        raise RuntimeError(
            "Tier 2b is enabled but fp_model is not loaded; "
            "run attempt1/scripts/06_train_fp.py first."
        )

    hypotheses = resolve_mass_hypotheses(query, config)
    candidates = artifacts.generator.generate(hypotheses)

    results = []
    tier1_result = None
    if config.tiers.tier1 and len(candidates.train_view):
        tier1_result = artifacts.tier1_scorer.score(
            query, candidates.train_view, artifacts.tier1
        )
        results.append(tier1_result)

    tier2_active = (
        (config.tiers.tier2_analog or config.tiers.tier2_learned)
        and len(candidates.external_view)
        and not tier1_is_decisive(tier1_result, config.tier2.activation_gate)
    )
    if tier2_active:
        results.append(
            artifacts.tier2_scorer.score(
                query,
                candidates.external_view,
                tier1_result,
                artifacts.tier2,
            )
        )

    if config.tiers.fp_mlp and artifacts.fp_channel is not None and len(candidates):
        results.append(
            artifacts.fp_channel.score(
                query, candidates, artifacts.tier2.packed, artifacts.tier2.mask
            )
        )

    ranked = fuse_and_rank(results, candidates, config.fusion, top_k=25)
    return hypotheses, candidates, ranked


def infer_molecule(
    query: MoleculeQuery,
    artifacts: Artifacts,
    config: Config,
) -> list[RankedCandidate]:
    """Run the enabled tiers and fuse to a deterministic top-25 list."""
    return infer_molecule_with_state(query, artifacts, config)[2]


def iter_test_queries(
    config: Config,
    limit_molecules: int = 0,
) -> Iterator[MoleculeQuery]:
    """Yield MoleculeQuery objects from ``test.parquet`` grouped by molecule_id."""
    columns = [
        "molecule_id",
        "spectrum_id",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "precursor_mz",
        "adduct",
        "ionization_mode",
        "collision_energy_ev",
        "collision_energy_orig",
    ]
    df = pd.read_parquet(config.paths.raw_test, columns=columns)
    encoder = SpectrumEncoder(config.features)
    order = df["molecule_id"].drop_duplicates().tolist()
    if limit_molecules and limit_molecules > 0:
        order = order[:limit_molecules]

    for molecule_id in order:
        rows = df[df["molecule_id"] == molecule_id]
        yield make_query(molecule_id, rows, encoder)


def infer_queries(
    queries: Iterable[MoleculeQuery],
    artifacts: Artifacts,
    config: Config,
) -> Iterator[list[RankedCandidate]]:
    for query in queries:
        yield infer_molecule(query, artifacts, config)
