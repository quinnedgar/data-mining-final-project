"""
Evaluation harness: fold-specific pools, leakage guards, and metrics (C12).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ..candidates.generator import CandidateGenerator
from ..config import Config, FusionConfig
from ..contracts import CandidateSet, TierResult
from ..corpus.mass_index import MassIndex
from ..models.fp_predictor import FPPredictor
from ..pipeline.infer import (
    Artifacts,
    build_query_from_corpus,
    load_artifacts,
)
from ..pipeline.mass import resolve_mass_hypotheses
from ..ranking.fusion import fuse_and_rank, mass_rank_scores, tier_rank_scores
from ..tiers.tier1_train import ReferenceIndex, Tier1Scorer
from ..tiers.tier2_external import tier1_is_decisive
from .metrics import gold_rank, summarize_ranks
from .splits import heldout_keys, sample_keys, stable_int

LOO_SCOPES = ("spectrum", "library")
DEFAULT_LOO_QUERY_SPECTRA = 4


class QueryMaskedRefIndex:
    """Reference index view that hides some spectra of one structure.

    Used by ``known_loo``: the gold keeps its other reference spectra, but the
    query spectra themselves (and duplicates / same-library spectra) are hidden
    so Tier 1 cannot self-match.
    """

    def __init__(self, base, key: str, drop_spectra: np.ndarray):
        self._base = base
        self._key = str(key)
        self._drop = np.asarray(drop_spectra, dtype=np.int64)

    def has(self, key: str) -> bool:
        if str(key) == self._key:
            return len(self.get(key)[0]) > 0
        return self._base.has(key)

    def get(self, key: str):
        idx, reliable = self._base.get(key)
        if str(key) != self._key or len(idx) == 0:
            return idx, reliable
        keep = ~np.isin(idx, self._drop)
        return idx[keep], reliable[keep]

    def keys_with_refs(self) -> set:
        return self._base.keys_with_refs()

    def __getattr__(self, name):
        return getattr(self._base, name)


_SPECTRUM_LIBRARY_CACHE: dict[str, np.ndarray] = {}


def spectrum_libraries(config: Config) -> np.ndarray:
    """``ingest_lib`` for every corpus ``spectrum_idx`` (cached per artifact root)."""
    path = str(Path(config.paths.artifact_root) / "spectra" / "meta.parquet")
    cached = _SPECTRUM_LIBRARY_CACHE.get(path)
    if cached is not None:
        return cached
    meta = pd.read_parquet(path, columns=["spectrum_idx", "ingest_lib"])
    n = int(meta["spectrum_idx"].max()) + 1
    libs = np.full(n, "", dtype=object)
    libs[meta["spectrum_idx"].to_numpy(dtype=np.int64)] = (
        meta["ingest_lib"].astype(str).to_numpy()
    )
    _SPECTRUM_LIBRARY_CACHE[path] = libs
    return libs


def _spectrum_signature(tier1, idx: int) -> tuple:
    pb, pi, _, _ = tier1.get_ref_arrays(int(idx))
    order = np.argsort(pb, kind="mergesort")
    return (
        round(float(tier1.precursor_mz[int(idx)]), 3),
        np.asarray(pb)[order].tobytes(),
        np.round(np.asarray(pi)[order], 3).tobytes(),
    )


def plan_query(
    key: str,
    qidx: np.ndarray,
    mode: str,
    tier1,
    spec_libs: Optional[np.ndarray] = None,
    query_libraries: Optional[Sequence[str]] = None,
    max_query_spectra: int = 0,
    loo_scope: str = "library",
    seed: int = 42,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Choose query spectra and (for ``known_loo``) reference spectra to hide.

    Returns ``(query_idx, drop_idx)`` or ``None`` when the structure cannot
    serve as a query under this mode (no spectra in the query libraries, or no
    references left after leave-out).
    """
    qidx = np.asarray(qidx, dtype=np.int64)
    if len(qidx) == 0:
        return None
    query = qidx
    single_library = bool(query_libraries) or mode == "known_loo"
    query_lib = None
    if spec_libs is not None and single_library:
        libs = spec_libs[query]
        if query_libraries:
            preference = [lib for lib in query_libraries if lib in set(libs)]
        else:
            uniq, counts = np.unique(libs, return_counts=True)
            preference = [str(uniq[i]) for i in np.lexsort((uniq, -counts))]
        if not preference:
            return None
        query_lib = preference[0]
        query = query[libs == query_lib]

    cap = int(max_query_spectra or 0)
    if mode == "known_loo" and loo_scope == "spectrum" and cap <= 0:
        cap = DEFAULT_LOO_QUERY_SPECTRA
    if cap > 0 and len(query) > cap:
        order = sorted(query.tolist(), key=lambda i: stable_int(f"{key}:{i}", seed))
        query = np.array(sorted(order[:cap]), dtype=np.int64)

    if mode != "known_loo":
        return query, np.array([], dtype=np.int64)

    if loo_scope not in LOO_SCOPES:
        raise ValueError(f"unknown loo_scope {loo_scope}; choose from {LOO_SCOPES}")
    drop = set(query.tolist())
    if loo_scope == "library" and query_lib is not None:
        drop |= set(qidx[spec_libs[qidx] == query_lib].tolist())
    # Exact duplicates of a query spectrum (re-deposited copies) are also hidden.
    query_sigs = {_spectrum_signature(tier1, i) for i in query}
    for i in qidx:
        if int(i) not in drop and _spectrum_signature(tier1, i) in query_sigs:
            drop.add(int(i))
    drop_arr = np.array(sorted(drop), dtype=np.int64)
    if len(np.setdiff1d(qidx, drop_arr)) == 0:
        return None
    return query, drop_arr


def load_library_map(config: Config) -> dict:
    aggs = pd.read_parquet(
        config.paths.structure_aggregates, columns=["inchikey14", "libraries"]
    )
    return {
        str(k): list(libs) if libs is not None else []
        for k, libs in zip(aggs["inchikey14"], aggs["libraries"])
    }


def mass_index_from_catalog(catalog: pd.DataFrame) -> MassIndex:
    masses = catalog["neutral_mass"].to_numpy(dtype=np.float64)
    order = np.argsort(masses, kind="mergesort")
    return MassIndex(
        masses=masses[order],
        mass_order=catalog["candidate_id"].to_numpy(dtype=np.int64)[order],
        masks={
            "train": catalog["in_train"].to_numpy(dtype=bool)[order],
            "coconut": catalog["in_coconut"].to_numpy(dtype=bool)[order],
            "pubchem": catalog["in_pubchem"].to_numpy(dtype=bool)[order],
        },
    )


def _load_fold_fp_model(
    config: Config, mode: str, fold: int, artifact_root: str
) -> Optional[FPPredictor]:
    models_dir = Path(artifact_root) / "models"
    if mode == "enveda_np_holdout":
        model_path = models_dir / "fp_model_enveda_holdout.joblib"
    else:
        model_path = models_dir / f"fp_model_fold{fold}.joblib"
    if not model_path.exists():
        return None
    return FPPredictor.load(str(model_path))


def _eval_catalog(base: Artifacts, mode: str, heldout: set) -> pd.DataFrame:
    catalog = base.catalog
    if mode in ("closed_world", "known_loo"):
        return catalog

    if mode == "novel_coconut":
        # Hidden-test-like novelty: a held-out structure has no train spectra and
        # is retrievable only through an external database (COCONUT). Train-only
        # held-out structures cannot exist in the hidden setting, so drop them.
        heldout_mask = catalog["inchikey14"].isin(heldout)
        drop = heldout_mask & ~catalog["in_coconut"].astype(bool)
        catalog = catalog[~drop].copy()
        keep_heldout = catalog["inchikey14"].isin(heldout)
        catalog.loc[keep_heldout, "in_train"] = False
        assert not catalog.loc[keep_heldout, "in_train"].any(), "held-out train leak"
        assert catalog.loc[keep_heldout, "in_coconut"].all(), "train-only gold in pool"
        return catalog

    if mode == "novel_db":
        catalog = catalog.copy()
        heldout_mask = catalog["inchikey14"].isin(heldout)
        catalog.loc[heldout_mask, "in_train"] = False
        assert not catalog.loc[heldout_mask, "in_train"].any(), "held-out train leak"
        return catalog

    catalog = catalog[~catalog["inchikey14"].isin(heldout)].copy()
    assert not catalog["inchikey14"].isin(heldout).any(), "held-out key still in pool"
    return catalog


def _scoring_artifacts(
    base: Artifacts,
    catalog: pd.DataFrame,
    ref_exclude: set,
    config: Config,
    fp_model: Optional[FPPredictor] = None,
) -> Artifacts:
    scoring_ref = ReferenceIndex(
        base.ref_index.keys,
        base.ref_index.offsets,
        base.ref_index.spectrum_idx,
        base.ref_index.reliable,
        exclude_keys=ref_exclude,
    )
    for key in ref_exclude:
        if scoring_ref.has(key):
            raise AssertionError(f"held-out key {key} leaked into reference spectra")

    tier1 = dataclasses.replace(base.tier1, ref_index=scoring_ref)
    generator = CandidateGenerator(
        config,
        mass_index_from_catalog(catalog),
        catalog,
        train_keys_with_refs=scoring_ref.keys_with_refs(),
    )
    scorer = base.tier2_scorer
    if scorer is not None and fp_model is not None:
        scorer.fp_model = fp_model
    return Artifacts(
        config=config,
        catalog=catalog,
        mass_index=generator.mass_index,
        ref_index=scoring_ref,
        tier1=tier1,
        generator=generator,
        tier1_scorer=Tier1Scorer(
            max_refs=config.candidates.max_ref_spectra_per_structure
        ),
        tier2=base.tier2,
        tier2_scorer=scorer,
        fp_model=fp_model,
        fp_channel=base.fp_channel,
    )


def _baseline_rank(candidates, gold_key: str) -> Optional[int]:
    if len(candidates) == 0:
        return None
    order = np.lexsort(
        (
            candidates.candidate_ids,
            -candidates.priors,
            -candidates.mass_compat,
        )
    )
    keys = np.asarray(candidates.inchikey14s, dtype=object)[order]
    for pos, key in enumerate(keys):
        if str(key) == gold_key:
            return pos + 1
    return None


@dataclass
class CachedQuery:
    gold_key: str
    candidates: CandidateSet
    tier1: Optional[TierResult]
    tier2: Optional[TierResult]
    rank_maps: dict[str, dict[int, float]]
    mass_rank: dict[int, float]
    candidate_keys: list[str]
    candidate_rank: Optional[int]
    baseline_rank: Optional[int]
    libraries: tuple[str, ...]
    n_spectra: int
    n_hypotheses: int
    fallback: bool
    fp: Optional[TierResult] = None


def fold_heldout(config: Config, base: Artifacts, mode: str, fold: int) -> set:
    all_keys = sorted(str(k) for k in base.ref_index.keys)
    heldout = heldout_keys(all_keys, mode, fold, config)
    return heldout & set(base.catalog["inchikey14"])


def plan_fold_queries(
    config: Config,
    mode: str,
    fold: int,
    base: Artifacts,
    heldout: Optional[set] = None,
    limit_molecules: int = 200,
    query_libraries: Optional[Sequence[str]] = None,
    max_query_spectra: int = 0,
    loo_scope: str = "library",
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Deterministic ``(key, query_idx, drop_idx)`` list for one mode/fold.

    Shared by ``cache_fold`` and by training scripts that must exclude every
    validation query structure (leakage guard).
    """
    if heldout is None:
        heldout = fold_heldout(config, base, mode, fold)
    eligible = heldout
    if mode == "novel_coconut":
        coconut = base.catalog["inchikey14"][base.catalog["in_coconut"].astype(bool)]
        eligible = heldout & set(coconut.astype(str))
    ordered_keys = sample_keys(sorted(eligible), 0, seed=config.runtime.seed + fold)
    spec_libs = (
        spectrum_libraries(config)
        if (query_libraries or mode == "known_loo")
        else None
    )
    planned = []
    for key in ordered_keys:
        if limit_molecules and limit_molecules > 0 and len(planned) >= limit_molecules:
            break
        qidx, _ = base.ref_index.get(key)
        plan = plan_query(
            key,
            qidx,
            mode,
            base.tier1,
            spec_libs=spec_libs,
            query_libraries=query_libraries,
            max_query_spectra=max_query_spectra,
            loo_scope=loo_scope,
            seed=config.runtime.seed,
        )
        if plan is not None:
            planned.append((key, plan[0], plan[1]))
    return planned


def cache_fold(
    config: Config,
    mode: str,
    fold: int,
    limit_molecules: int = 200,
    base: Optional[Artifacts] = None,
    library_map: Optional[dict] = None,
    query_libraries: Optional[Sequence[str]] = None,
    max_query_spectra: int = 0,
    loo_scope: str = "library",
) -> list[CachedQuery]:
    """Run inference once per query and retain tier results for calibration.

    ``query_libraries`` restricts queries to structures with spectra in those
    libraries and builds each query from a single library's spectra (e.g. the
    timsTOF libraries that match the hidden test). ``max_query_spectra`` caps
    the spectra per query (0 = no cap). ``loo_scope`` applies to ``known_loo``.
    """
    base = base or load_artifacts(config)
    heldout = fold_heldout(config, base, mode, fold)
    catalog_pool = _eval_catalog(base, mode, heldout)

    fp_model = None
    if config.tiers.tier2_learned:
        fp_model = _load_fold_fp_model(config, mode, fold, config.paths.artifact_root)
        if fp_model is None:
            raise RuntimeError(
                f"Fold-specific FP model not found for {mode} fold {fold}. "
                "Run attempt1/scripts/06_train_fp.py first."
            )

    ref_exclude = set() if mode in ("closed_world", "known_loo") else heldout
    eval_artifacts = _scoring_artifacts(
        base, catalog_pool, ref_exclude, config, fp_model
    )
    planned = plan_fold_queries(
        config, mode, fold, base, heldout,
        limit_molecules=limit_molecules,
        query_libraries=query_libraries,
        max_query_spectra=max_query_spectra,
        loo_scope=loo_scope,
    )

    cached: list[CachedQuery] = []
    for key, query_idx, drop_idx in planned:
        query = build_query_from_corpus(key, query_idx, base.tier1)
        hypotheses = resolve_mass_hypotheses(query, config)
        candidates = eval_artifacts.generator.generate(hypotheses)

        tier1_artifacts = eval_artifacts.tier1
        if len(drop_idx):
            tier1_artifacts = dataclasses.replace(
                eval_artifacts.tier1,
                ref_index=QueryMaskedRefIndex(
                    eval_artifacts.tier1.ref_index, key, drop_idx
                ),
            )
            leaked = np.intersect1d(
                tier1_artifacts.ref_index.get(key)[0], query_idx
            )
            assert len(leaked) == 0, f"query spectra of {key} leaked into references"

        tier1_result = None
        if config.tiers.tier1 and len(candidates.train_view):
            tier1_result = eval_artifacts.tier1_scorer.score(
                query, candidates.train_view, tier1_artifacts
            )

        tier2_result = None
        if (
            (config.tiers.tier2_analog or config.tiers.tier2_learned)
            and len(candidates.external_view)
            and eval_artifacts.tier2_scorer is not None
            and eval_artifacts.tier2 is not None
        ):
            tier2_result = eval_artifacts.tier2_scorer.score(
                query,
                candidates.external_view,
                tier1_result,
                eval_artifacts.tier2,
            )

        fp_result = None
        if (
            config.tiers.fp_mlp
            and eval_artifacts.fp_channel is not None
            and len(candidates)
        ):
            fp_result = eval_artifacts.fp_channel.score(
                query, candidates, eval_artifacts.tier2.packed, eval_artifacts.tier2.mask
            )

        rank_maps: dict[str, dict[int, float]] = {}
        if tier1_result is not None:
            rank_maps["tier1"] = tier_rank_scores(tier1_result)
        if tier2_result is not None:
            rank_maps["tier2"] = tier_rank_scores(tier2_result)
        if fp_result is not None:
            rank_maps["fp"] = tier_rank_scores(fp_result)

        cand_keys = [str(k) for k in candidates.inchikey14s]
        cand_rank = next((i + 1 for i, k in enumerate(cand_keys) if k == key), None)
        libs = library_map.get(key, []) if library_map else []
        cached.append(
            CachedQuery(
                gold_key=key,
                candidates=candidates,
                tier1=tier1_result,
                tier2=tier2_result,
                rank_maps=rank_maps,
                mass_rank=mass_rank_scores(candidates),
                candidate_keys=cand_keys,
                candidate_rank=cand_rank,
                baseline_rank=_baseline_rank(candidates, key),
                libraries=tuple(libs),
                n_spectra=int(query.num_spectra),
                n_hypotheses=len(hypotheses),
                fallback=bool(any(h.fallback for h in hypotheses)),
                fp=fp_result,
            )
        )
    return cached


def evaluate_cached(
    config: Config,
    cached: Sequence[CachedQuery],
    fusion_config: Optional[FusionConfig] = None,
    gate: Optional[float] = None,
    top_k: int = 25,
    library_map: Optional[dict] = None,
    write_dir: Optional[str] = None,
    mode: str = "",
    fold: int = 0,
    limit_molecules: int = 0,
) -> dict:
    """Score a cached fold under an arbitrary fusion configuration."""
    fusion_config = fusion_config or config.fusion
    gate = config.tier2.activation_gate if gate is None else gate

    records = []
    candidate_lists = []
    gold_keys = []
    for cq in cached:
        results: list[TierResult] = []
        if cq.tier1 is not None:
            results.append(cq.tier1)
        if cq.tier2 is not None and not tier1_is_decisive(cq.tier1, gate):
            results.append(cq.tier2)
        if cq.fp is not None:
            results.append(cq.fp)

        rank_maps = {
            r.tier: cq.rank_maps[r.tier]
            for r in results
            if r.tier in cq.rank_maps
        }
        ranked = fuse_and_rank(
            results,
            cq.candidates,
            fusion_config,
            top_k=top_k,
            rank_maps=rank_maps,
            mass_rank=cq.mass_rank,
        )
        ranked_keys = [c.inchikey14 for c in ranked]
        rank = gold_rank(ranked_keys, cq.gold_key, max_rank=top_k)

        candidate_lists.append(cq.candidate_keys)
        gold_keys.append(cq.gold_key)
        records.append(
            {
                "molecule_id": cq.gold_key,
                "mode": mode,
                "fold": fold,
                "rank": rank,
                "candidate_rank": cq.candidate_rank,
                "baseline_rank": cq.baseline_rank,
                "n_candidates": int(len(cq.candidates)),
                "n_train_candidates": int(cq.candidates.train_mask.sum()),
                "n_spectra": cq.n_spectra,
                "n_hypotheses": cq.n_hypotheses,
                "fallback": cq.fallback,
                "libraries": "|".join(cq.libraries),
            }
        )

    ranks = [r["rank"] for r in records]
    baseline_ranks = [r["baseline_rank"] for r in records]
    metrics = summarize_ranks(
        ranks,
        baseline_ranks=baseline_ranks,
        candidate_lists=candidate_lists,
        gold_keys=gold_keys,
    )
    metrics.update(
        {
            "mode": mode,
            "fold": fold,
            "limit_molecules": limit_molecules,
            "mean_candidates": float(
                np.mean([r["n_candidates"] for r in records])
            )
            if records
            else 0.0,
            "mean_train_candidates": float(
                np.mean([r["n_train_candidates"] for r in records])
            )
            if records
            else 0.0,
            "fallback_rate": float(np.mean([r["fallback"] for r in records]))
            if records
            else 0.0,
        }
    )

    if library_map and records:
        per_lib = {}
        for lib in sorted({l for r in records for l in r["libraries"].split("|") if l}):
            subset = [r for r in records if lib in r["libraries"].split("|")]
            n = len(subset)
            per_lib[lib] = {
                "n_molecules": n,
                "mrr@25": float(
                    np.mean(
                        [
                            1.0 / r["rank"]
                            if r["rank"] and r["rank"] <= 25
                            else 0.0
                            for r in subset
                        ]
                    )
                ),
                "recall@25": float(
                    np.mean(
                        [
                            1.0 if r["rank"] and r["rank"] <= 25 else 0.0
                            for r in subset
                        ]
                    )
                ),
                "baseline_mrr@25": float(
                    np.mean(
                        [
                            1.0 / r["baseline_rank"]
                            if r["baseline_rank"] and r["baseline_rank"] <= 25
                            else 0.0
                            for r in subset
                        ]
                    )
                ),
            }
        metrics["per_library"] = per_lib

    if write_dir:
        out = Path(write_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(out / f"ranks_{mode}_fold{fold}.csv", index=False)
    metrics["records"] = records
    return metrics


def evaluate_fold(
    config: Config,
    mode: str,
    fold: int,
    limit_molecules: int = 200,
    base: Optional[Artifacts] = None,
    library_map: Optional[dict] = None,
    write_dir: Optional[str] = None,
    fusion_config: Optional[FusionConfig] = None,
    gate: Optional[float] = None,
    query_libraries: Optional[Sequence[str]] = None,
    max_query_spectra: int = 0,
    loo_scope: str = "library",
) -> dict:
    """Evaluate one mode/fold and return a metrics dict."""
    cached = cache_fold(
        config,
        mode,
        fold,
        limit_molecules=limit_molecules,
        base=base,
        library_map=library_map,
        query_libraries=query_libraries,
        max_query_spectra=max_query_spectra,
        loo_scope=loo_scope,
    )
    return evaluate_cached(
        config,
        cached,
        fusion_config=fusion_config,
        gate=gate,
        library_map=library_map,
        write_dir=write_dir,
        mode=mode,
        fold=fold,
        limit_molecules=limit_molecules,
    )


def save_metrics(metrics: dict, path: str) -> None:
    payload = {k: v for k, v in metrics.items() if k != "records"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
