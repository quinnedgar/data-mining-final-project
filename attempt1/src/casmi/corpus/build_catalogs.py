"""
Build the unified candidate catalog and mass index.

Catalog sources (M1):
  * train structures  -- ``structure_aggregates`` + ``structure_props``
  * COCONUT           -- shipped identities/masses, no RDKit in the hot path
  * PubChem (optional, streamed; M4-scale, not part of the M1 Tier 1 run)

Identity is always the supplied ``inchikey14``; a random sample is re-derived
with RDKit as a consistency check.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem, RDLogger
from tqdm import tqdm

from ..config import Config
from ..identity import smiles_to_inchikey14
from ..io import write_manifest, write_parquet

RDLogger.DisableLog("rdApp.*")

CATALOG_COLUMNS = [
    "candidate_id",
    "inchikey14",
    "smiles",
    "neutral_mass",
    "formula",
    "in_train",
    "in_coconut",
    "in_pubchem",
    "train_smiles",
    "coconut_id",
    "pubchem_cid",
    "np_likeness",
    "mass_source",
]

# Rows per chunk when reading the 115M-row PubChem file.
DEFAULT_PUBCHEM_CHUNK = 1_000_000


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------

def config_hash(config: Config) -> str:
    """Stable SHA-256 of the serialized config (Python hashes are salted)."""
    payload = json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_provenance(paths: Iterable[str]) -> dict:
    out = {}
    for p in paths:
        path = Path(p)
        if path.exists():
            stat = path.stat()
            out[str(path)] = {"bytes": int(stat.st_size), "mtime": float(stat.st_mtime)}
    return out


def _base_manifest(config: Config, command: str, inputs: Iterable[str]) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.runtime.seed,
        "config_hash": config_hash(config),
        "builder_command": command,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "rdkit_version": rdkit.__version__,
        "inputs": _file_provenance(inputs),
    }


# ---------------------------------------------------------------------------
# Source loaders
# ---------------------------------------------------------------------------

def load_train_structures(config: Config) -> pd.DataFrame:
    """Return one row per train ``inchikey14`` with a trustworthy neutral mass.

    Mass precedence: formula-derived monoisotopic mass in ``structure_props``
    (``mol_weight``), then ``structure_aggregates.median_neutral_mass``.
    """
    agg = pd.read_parquet(
        config.paths.structure_aggregates,
        columns=["inchikey14", "smiles", "median_neutral_mass"],
    )
    props = pd.read_parquet(
        config.paths.structure_props,
        columns=["inchikey14_computed", "mol_weight"],
    )
    if len(props) != len(agg) or not np.array_equal(
        agg["inchikey14"].to_numpy(), props["inchikey14_computed"].to_numpy()
    ):
        raise RuntimeError(
            "structure_props is not row-aligned with structure_aggregates; "
            "cannot use formula-derived masses"
        )

    formula = _formula_by_structure(config)

    exact = props["mol_weight"].to_numpy(dtype=np.float64)
    median = agg["median_neutral_mass"].to_numpy(dtype=np.float64)
    use_exact = np.isfinite(exact)
    mass = np.where(use_exact, exact, median)
    source = np.where(use_exact, "formula", "median_neutral_mass")

    train = pd.DataFrame(
        {
            "inchikey14": agg["inchikey14"].to_numpy(),
            "smiles": agg["smiles"].to_numpy(),
            "neutral_mass": mass,
            "formula": [formula.get(k, "") for k in agg["inchikey14"]],
            "mass_source": source,
        }
    )
    return _clean_structures(train, config, label="train")


def _formula_by_structure(config: Config) -> dict:
    """First non-null molecular formula per structure from the summaries cache."""
    cols = ["inchikey14", "molecular_formula"]
    df = pd.read_parquet(config.paths.spectrum_summaries, columns=cols)
    df = df.dropna(subset=["molecular_formula"])
    df = df.drop_duplicates(subset="inchikey14", keep="first")
    return dict(zip(df["inchikey14"], df["molecular_formula"]))


def load_coconut_structures(config: Config) -> pd.DataFrame:
    """Return one row per COCONUT ``inchikey14`` with supplied identity and mass."""
    cols = [
        "coconut_id",
        "smiles",
        "inchikey14",
        "molecular_formula",
        "exact_molecular_weight",
        "np_likeness",
    ]
    coconut = pd.read_parquet(config.paths.coconut_candidates, columns=cols)
    out = pd.DataFrame(
        {
            "inchikey14": coconut["inchikey14"].astype(str).str.strip(),
            "smiles": coconut["smiles"].astype(str).str.strip(),
            "neutral_mass": coconut["exact_molecular_weight"].to_numpy(dtype=np.float64),
            "formula": coconut["molecular_formula"].fillna("").astype(str),
            "coconut_id": coconut["coconut_id"].astype(str),
            "np_likeness": coconut["np_likeness"].to_numpy(dtype=np.float64),
            "mass_source": np.full(len(coconut), "coconut_exact_mw", dtype=object),
        }
    )
    return _clean_structures(out, config, label="coconut")


def _clean_structures(df: pd.DataFrame, config: Config, label: str) -> pd.DataFrame:
    """Apply mass range, finiteness, non-empty identity/SMILES, and dedupe."""
    n0 = len(df)
    df = df[df["inchikey14"].notna() & (df["inchikey14"].str.len() > 0)]
    df = df[df["smiles"].notna() & (df["smiles"].str.len() > 0)]
    df = df[np.isfinite(df["neutral_mass"].to_numpy(dtype=np.float64))]
    in_range = (df["neutral_mass"] >= config.mass.min_mass) & (
        df["neutral_mass"] <= config.mass.max_mass
    )
    df = df[in_range]
    df = df.drop_duplicates(subset="inchikey14", keep="first").reset_index(drop=True)
    print(f"  {label}: kept {len(df):,}/{n0:,} structures")
    return df


def load_pubchem_chunks(
    config: Config,
    chunk_size: int = DEFAULT_PUBCHEM_CHUNK,
    max_rows: Optional[int] = None,
) -> Iterable[pd.DataFrame]:
    """Stream PubChem, yielding mass-filtered rows with a computed InChIKey14.

    This is the M4-scale path: SMILES -> InChIKey14 with RDKit is CPU bound and
    is intentionally not exercised by the M1 Tier 1 build.
    """
    pf = pq.ParquetFile(config.paths.pubchem_candidates)
    seen = 0
    for batch in pf.iter_batches(
        columns=["cid", "molecular_formula", "monoisotopic_mass", "smiles"],
        batch_size=chunk_size,
    ):
        chunk = batch.to_pandas()
        if max_rows is not None:
            remaining = max_rows - seen
            if remaining <= 0:
                break
            chunk = chunk.iloc[:remaining]
        seen += len(chunk)

        mass = pd.to_numeric(chunk["monoisotopic_mass"], errors="coerce").to_numpy()
        keep = (
            np.isfinite(mass)
            & (mass >= config.mass.min_mass)
            & (mass <= config.mass.max_mass)
        )
        chunk = chunk.loc[keep].copy()
        if chunk.empty:
            continue
        chunk["inchikey14"] = [
            smiles_to_inchikey14(s) if isinstance(s, str) else None
            for s in chunk["smiles"]
        ]
        chunk = chunk[chunk["inchikey14"].notna()]
        chunk = chunk.drop_duplicates(subset="inchikey14", keep="first")
        if chunk.empty:
            continue
        chunk = chunk.rename(
            columns={"monoisotopic_mass": "neutral_mass", "cid": "pubchem_cid"}
        )
        chunk["in_pubchem"] = True
        yield chunk
        if max_rows is not None and seen >= max_rows:
            break


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def merge_catalog(train: pd.DataFrame, coconut: pd.DataFrame) -> pd.DataFrame:
    """Outer-merge on ``inchikey14`` with train taking precedence for mass/SMILES."""
    train = train[["inchikey14", "smiles", "neutral_mass", "formula", "mass_source"]].copy()
    train["in_train"] = True
    train["train_smiles"] = train["smiles"]

    # Distinct COCONUT payload names avoid ambiguous merge suffixes.
    coconut = coconut.copy()
    coconut["coconut_present"] = True
    coconut = coconut.rename(
        columns={
            "smiles": "coconut_smiles",
            "neutral_mass": "coconut_mass",
            "formula": "coconut_formula",
            "mass_source": "coconut_mass_source",
            "coconut_id": "coconut_uid",
            "np_likeness": "coconut_np_likeness",
        }
    )

    merged = train.merge(
        coconut[
            [
                "inchikey14",
                "coconut_smiles",
                "coconut_mass",
                "coconut_formula",
                "coconut_mass_source",
                "coconut_uid",
                "coconut_np_likeness",
                "coconut_present",
            ]
        ],
        on="inchikey14",
        how="outer",
    )

    in_train = merged["in_train"].fillna(False).astype(bool)
    merged["in_train"] = in_train
    merged["in_coconut"] = merged["coconut_present"].fillna(False).astype(bool)

    merged["smiles"] = merged["smiles"].where(in_train, merged["coconut_smiles"])
    merged["neutral_mass"] = merged["neutral_mass"].where(
        in_train, merged["coconut_mass"]
    )
    merged["formula"] = merged["formula"].fillna("")
    merged["formula"] = merged["formula"].where(
        merged["formula"].str.len() > 0, merged["coconut_formula"].fillna("")
    )
    merged["mass_source"] = merged["mass_source"].where(
        in_train, merged["coconut_mass_source"]
    )
    merged["train_smiles"] = merged["train_smiles"].fillna("")
    merged["coconut_id"] = merged["coconut_uid"].fillna("").astype(str)
    merged["np_likeness"] = merged["coconut_np_likeness"].fillna(0.0).astype(np.float64)
    merged["in_pubchem"] = False
    merged["pubchem_cid"] = -1

    merged = merged.drop(
        columns=[
            "coconut_smiles",
            "coconut_mass",
            "coconut_formula",
            "coconut_mass_source",
            "coconut_uid",
            "coconut_np_likeness",
            "coconut_present",
        ]
    )
    return _finalize_catalog(merged)


def _finalize_catalog(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["neutral_mass"].notna() & np.isfinite(df["neutral_mass"])]
    df = df.sort_values("inchikey14", kind="mergesort").reset_index(drop=True)
    df["candidate_id"] = np.arange(len(df), dtype=np.int64)
    df["in_train"] = df["in_train"].astype(bool)
    df["in_coconut"] = df["in_coconut"].astype(bool)
    df["in_pubchem"] = df["in_pubchem"].astype(bool)
    df["np_likeness"] = df["np_likeness"].astype(np.float64)
    return df[CATALOG_COLUMNS]


# ---------------------------------------------------------------------------
# Build entry points
# ---------------------------------------------------------------------------

def _validate_identities(df: pd.DataFrame, label: str, n: int = 500, seed: int = 42) -> float:
    """Re-derive InChIKey14 for a sample and report agreement."""
    if df.empty:
        return 1.0
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    computed = [smiles_to_inchikey14(s) for s in sample["smiles"]]
    provided = sample["inchikey14"].tolist()
    agree = sum(int(a == b) for a, b in zip(computed, provided))
    rate = agree / len(sample)
    print(f"  {label} identity sample: {agree}/{len(sample)} agree ({rate:.3%})")
    if rate < 0.98:
        raise RuntimeError(
            f"{label} supplied inchikey14 disagrees with RDKit on {1-rate:.1%} "
            "of the sample; refusing to build an inconsistent catalog"
        )
    return float(rate)


def build_catalogs(
    config: Config,
    include_pubchem: bool = False,
    pubchem_chunk_size: int = DEFAULT_PUBCHEM_CHUNK,
    output_dir: Optional[str] = None,
    pubchem_max_rows: Optional[int] = None,
) -> dict:
    """Build ``artifacts/catalogs/candidates.parquet``.

    PubChem is optional and should stay disabled for the M1 Tier 1 run.
    """
    out_dir = Path(output_dir or (Path(config.paths.artifact_root) / "catalogs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = out_dir / "candidates.parquet"

    print("Loading train structures...")
    train = load_train_structures(config)
    _validate_identities(train, "train")

    print("Loading COCONUT structures...")
    coconut = load_coconut_structures(config)
    _validate_identities(coconut, "coconut")

    print("Merging catalog...")
    catalog = merge_catalog(train, coconut)
    overlap = int((catalog["in_train"] & catalog["in_coconut"]).sum())

    if include_pubchem:
        print("Streaming PubChem (optional, M4 scale)...")
        existing = dict(zip(catalog["inchikey14"], catalog["candidate_id"]))
        new_rows = []
        for chunk in tqdm(load_pubchem_chunks(
            config, chunk_size=pubchem_chunk_size, max_rows=pubchem_max_rows
        )):
            keys = chunk["inchikey14"].to_numpy()
            known = np.array([k in existing for k in keys])
            catalog.loc[
                catalog["inchikey14"].isin(keys[known]), "in_pubchem"
            ] = True
            novel = chunk.loc[~known].copy()
            if not novel.empty:
                new_rows.append(
                    pd.DataFrame(
                        {
                            "inchikey14": novel["inchikey14"].to_numpy(),
                            "smiles": novel["smiles"].to_numpy(),
                            "neutral_mass": novel["neutral_mass"].to_numpy(),
                            "formula": novel["molecular_formula"].fillna("").astype(str),
                            "in_train": False,
                            "in_coconut": False,
                            "in_pubchem": True,
                            "train_smiles": "",
                            "coconut_id": "",
                            "pubchem_cid": novel["pubchem_cid"].to_numpy(),
                            "np_likeness": 0.0,
                            "mass_source": "pubchem_monoisotopic",
                        }
                    )
                )
                existing.update({k: -1 for k in novel["inchikey14"]})
        if new_rows:
            catalog = _finalize_catalog(
                pd.concat([catalog, pd.concat(new_rows, ignore_index=True)], ignore_index=True)
            )

    write_parquet(catalog, str(catalog_path))

    q75 = float(catalog.loc[catalog["in_coconut"], "np_likeness"].quantile(0.75))
    manifest = _base_manifest(
        config,
        command=" ".join(sys.argv),
        inputs=[
            config.paths.structure_aggregates,
            config.paths.structure_props,
            config.paths.spectrum_summaries,
            config.paths.coconut_candidates,
        ],
    )
    manifest.update(
        {
            "total_candidates": int(len(catalog)),
            "train_count": int(catalog["in_train"].sum()),
            "coconut_count": int(catalog["in_coconut"].sum()),
            "pubchem_count": int(catalog["in_pubchem"].sum()),
            "train_coconut_overlap": overlap,
            "np_likeness_q75_coconut": q75,
            "mass_min": float(catalog["neutral_mass"].min()),
            "mass_max": float(catalog["neutral_mass"].max()),
            "mass_source_counts": catalog["mass_source"].value_counts().to_dict(),
            "catalog_path": str(catalog_path),
            "include_pubchem": bool(include_pubchem),
            "pubchem_max_rows": pubchem_max_rows,
        }
    )
    write_manifest(manifest, str(out_dir.parent / "manifests" / "build_catalogs_manifest.json"))

    print(f"  Total: {len(catalog):,} | train {manifest['train_count']:,} | "
          f"COCONUT {manifest['coconut_count']:,} | overlap {overlap:,}")
    return manifest


def build_mass_index(
    config: Config,
    catalog_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """Write the mass-sorted index and per-source masks."""
    catalog_path = Path(
        catalog_path or (Path(config.paths.artifact_root) / "catalogs" / "candidates.parquet")
    )
    out_dir = Path(output_dir or (Path(config.paths.artifact_root) / "indices"))
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_parquet(catalog_path)
    order = np.argsort(catalog["neutral_mass"].to_numpy(dtype=np.float64), kind="mergesort")
    masses = catalog["neutral_mass"].to_numpy(dtype=np.float64)[order]
    candidate_ids = catalog["candidate_id"].to_numpy(dtype=np.int64)[order]

    paths = {
        "mass": out_dir / "mass.npy",
        "mass_order": out_dir / "mass_order.npy",
        "mask_train": out_dir / "mask_train.npy",
        "mask_coconut": out_dir / "mask_coconut.npy",
        "mask_pubchem": out_dir / "mask_pubchem.npy",
    }
    np.save(paths["mass"], masses)
    np.save(paths["mass_order"], candidate_ids)
    np.save(paths["mask_train"], catalog["in_train"].to_numpy(dtype=bool)[order])
    np.save(paths["mask_coconut"], catalog["in_coconut"].to_numpy(dtype=bool)[order])
    np.save(paths["mask_pubchem"], catalog["in_pubchem"].to_numpy(dtype=bool)[order])

    manifest = _base_manifest(
        config, command=" ".join(sys.argv), inputs=[str(catalog_path)]
    )
    manifest.update(
        {
            "num_candidates": int(len(masses)),
            "mass_min": float(masses.min()),
            "mass_max": float(masses.max()),
            "catalog_path": str(catalog_path),
            "np_likeness_q75_coconut": float(
                catalog.loc[catalog["in_coconut"], "np_likeness"].quantile(0.75)
            ),
            **{f"{k}_path": str(v) for k, v in paths.items()},
        }
    )
    write_manifest(manifest, str(out_dir.parent / "manifests" / "build_mass_index_manifest.json"))
    return manifest


def load_mass_index(indices_dir: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load the mass arrays and source masks (memory-mapped where possible)."""
    indices_dir = Path(indices_dir)
    masses = np.load(indices_dir / "mass.npy", mmap_mode="r")
    mass_order = np.load(indices_dir / "mass_order.npy", mmap_mode="r")
    masks = {
        "train": np.load(indices_dir / "mask_train.npy", mmap_mode="r"),
        "coconut": np.load(indices_dir / "mask_coconut.npy", mmap_mode="r"),
        "pubchem": np.load(indices_dir / "mask_pubchem.npy", mmap_mode="r"),
    }
    return masses, mass_order, masks


def mass_gate(
    masses: np.ndarray,
    mass_order: np.ndarray,
    masks: dict,
    target_mass: float,
    ppm: float,
    source: str = "all",
) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate ids and ppm deviations within ``ppm`` of ``target_mass``."""
    tol = target_mass * ppm * 1e-6
    left = np.searchsorted(masses, target_mass - tol, side="left")
    right = np.searchsorted(masses, target_mass + tol, side="right")
    if left >= right:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    candidate_ids = mass_order[left:right]
    if source == "train":
        mask = masks["train"][left:right]
    elif source == "coconut":
        mask = masks["coconut"][left:right]
    elif source == "pubchem":
        mask = masks["pubchem"][left:right]
    elif source == "external":
        mask = masks["coconut"][left:right] | masks["pubchem"][left:right]
    else:
        mask = np.ones(right - left, dtype=bool)

    candidate_ids = candidate_ids[mask]
    gated = masses[left:right][mask]
    ppm_devs = 1e6 * (np.asarray(gated) - target_mass) / target_mass
    return candidate_ids, ppm_devs
