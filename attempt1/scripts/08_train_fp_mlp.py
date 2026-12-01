#!/usr/bin/env python3
"""Train the spectrum -> Morgan fingerprint MLP (TASK 10).

Runs in the torch venv (Python 3.12, MPS/CUDA/CPU); exports numpy weights so
inference needs no torch:

    venv-torch/bin/python attempt1/scripts/08_train_fp_mlp.py \\
        --config attempt1/configs/task9.json --epochs 12 --out-dir attempt1/artifacts/fp_mlp

Leakage guard: every structure that the TASK 9 validation/calibration protocol
can use as a query (known_loo both scopes + novel_coconut, folds 0-4, up to
``--exclude-limit`` per fold, timsTOF queries) is removed from training, as are
all COCONUT structures with timsTOF spectra. Use ``--no-exclude`` only for a
final submission model (then local validation numbers become optimistic).

On Kaggle GPU the same script works with ``--device cuda`` given the artifact
dataset (spectra/, catalogs/, fingerprints/, indices/).
"""
import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from attempt1.src.casmi.config import Config
from attempt1.src.casmi.eval.harness import plan_fold_queries, spectrum_libraries
from attempt1.src.casmi.eval.splits import TIMSTOF_LIBRARIES
from attempt1.src.casmi.features.fp_mlp import (
    ADDUCT_FAMILIES, ADDUCT_OFFSET, CE_EDGES, CE_OFFSET, MODE_OFFSET,
    MULTIMER_OFFSET, N_META, N_PREC, N_TOKENS, PREC_BUCKET_DA, PREC_OFFSET,
    tokens_from_csr,
)
from attempt1.src.casmi.pipeline.infer import load_artifacts
from attempt1.src.casmi.ranking.spectral import adduct_family


def excluded_keys(config: Config, limit: int) -> set:
    base = load_artifacts(config)
    keys: set = set()
    for mode, scopes in (("known_loo", ("library", "spectrum")), ("novel_coconut", ("library",))):
        for scope in scopes:
            for fold in range(5):
                planned = plan_fold_queries(
                    config, mode, fold, base, limit_molecules=limit,
                    query_libraries=list(TIMSTOF_LIBRARIES), max_query_spectra=4,
                    loo_scope=scope,
                )
                keys |= {k for k, _, _ in planned}
    # Every COCONUT structure with timsTOF spectra (the novel_coconut pool).
    libs = spectrum_libraries(config)
    coconut = set(base.catalog.loc[base.catalog["in_coconut"].astype(bool), "inchikey14"].astype(str))
    for key in coconut:
        idx, _ = base.ref_index.get(key)
        if len(idx) and np.isin(libs[idx], TIMSTOF_LIBRARIES).any():
            keys.add(key)
    return keys


def meta_matrix(meta: pd.DataFrame) -> np.ndarray:
    n = len(meta)
    out = np.full((n, N_META), -1, dtype=np.int64)
    mode = meta["ionization_mode"].astype(str).str.lower()
    out[mode.str.startswith("pos").to_numpy(), 0] = MODE_OFFSET
    out[mode.str.startswith("neg").to_numpy(), 0] = MODE_OFFSET + 1
    adducts = meta["adduct"].astype(str)
    fam_map, mult_map = {}, {}
    for a in adducts.unique():
        fam = adduct_family(a)
        fam_map[a] = ADDUCT_OFFSET + ADDUCT_FAMILIES.index(fam if fam in ADDUCT_FAMILIES else "other")
        s = a.replace(" ", "")
        mult_map[a] = MULTIMER_OFFSET if (s.startswith("[2M") or s.startswith("[3M")) else -1
    out[:, 1] = adducts.map(fam_map).to_numpy()
    out[:, 2] = adducts.map(mult_map).to_numpy()
    ce = pd.to_numeric(meta["collision_energy"], errors="coerce").to_numpy(dtype=np.float64)
    ce_tok = CE_OFFSET + np.searchsorted(CE_EDGES, np.abs(np.nan_to_num(ce, nan=0.0)))
    ce_tok[~np.isfinite(ce)] = CE_OFFSET + len(CE_EDGES) + 1
    out[:, 3] = ce_tok
    prec = meta["precursor_mz"].to_numpy(dtype=np.float64)
    ok = np.isfinite(prec) & (prec > 0)
    out[ok, 4] = PREC_OFFSET + np.minimum((prec[ok] // PREC_BUCKET_DA).astype(np.int64), N_PREC - 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="attempt1/configs/task9.json")
    ap.add_argument("--out-dir", default="attempt1/artifacts/fp_mlp")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--cap-per-structure", type=int, default=30,
                    help="max spectra drawn per structure per epoch")
    ap.add_argument("--exclude-limit", type=int, default=100)
    ap.add_argument("--no-exclude", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop early")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch

    device = args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = Config.load(args.config)
    root = Path(config.paths.artifact_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.no_exclude:
        excluded = set()
    else:
        excluded = excluded_keys(config, args.exclude_limit)
    with open(out_dir / "excluded_keys.json", "w") as f:
        json.dump(sorted(excluded), f)
    print(f"excluded structures: {len(excluded)} ({time.time() - t0:.0f}s)", flush=True)

    sd = root / "spectra"
    meta = pd.read_parquet(
        sd / "meta.parquet",
        columns=["spectrum_idx", "inchikey14", "ionization_mode", "adduct",
                 "collision_energy", "precursor_mz", "num_peaks"],
    ).sort_values("spectrum_idx").reset_index(drop=True)
    assert (meta["spectrum_idx"].to_numpy() == np.arange(len(meta))).all()
    catalog = pd.read_parquet(root / "catalogs" / "candidates.parquet",
                              columns=["candidate_id", "inchikey14"])
    cid_of = dict(zip(catalog["inchikey14"].astype(str), catalog["candidate_id"]))
    fp_packed = np.load(root / "fingerprints" / "catalog_fp.npy")
    fp_mask = np.load(root / "fingerprints" / "catalog_fp_mask.npy").astype(bool)

    keys = meta["inchikey14"].astype(str).to_numpy()
    cids = np.array([cid_of.get(k, -1) for k in keys], dtype=np.int64)
    valid = (cids >= 0) & (meta["num_peaks"].fillna(0).to_numpy() >= 2)
    valid &= fp_mask[np.maximum(cids, 0)]
    valid &= ~np.isin(keys, list(excluded))
    meta_tok = meta_matrix(meta)

    # Structure-level monitor split (2%).
    uniq_keys = np.unique(keys[valid])
    monitor = set(rng.choice(uniq_keys, size=max(1, len(uniq_keys) // 50), replace=False))
    is_mon = np.isin(keys, list(monitor))
    train_rows = np.flatnonzero(valid & ~is_mon)
    mon_rows = np.flatnonzero(valid & is_mon)
    mon_rows = rng.choice(mon_rows, size=min(20000, len(mon_rows)), replace=False)
    print(f"spectra: train {len(train_rows)} | monitor {len(mon_rows)} | "
          f"structures {len(uniq_keys)} ({time.time() - t0:.0f}s)", flush=True)

    # Group train rows by structure for per-epoch capped sampling.
    order = np.argsort(cids[train_rows], kind="stable")
    sorted_rows = train_rows[order]
    _, starts, counts = np.unique(cids[sorted_rows], return_index=True, return_counts=True)

    def epoch_rows() -> np.ndarray:
        picks = []
        r = rng.random(len(sorted_rows))
        # rank within structure by a random key, keep first `cap`
        grp = np.repeat(np.arange(len(starts)), counts)
        o = np.lexsort((r, grp))
        rank = np.arange(len(o)) - np.repeat(starts, counts)
        keep = o[rank < args.cap_per_structure]
        picks = sorted_rows[keep]
        rng.shuffle(picks)
        return picks

    arrays = dict(
        peaks_bin=np.load(sd / "peaks_bin.npy"),
        peaks_inten=np.load(sd / "peaks_inten.npy"),
        peaks_offsets=np.load(sd / "peaks_offsets.npy"),
        loss_bin=np.load(sd / "loss_bin.npy"),
        loss_inten=np.load(sd / "loss_inten.npy"),
        loss_offsets=np.load(sd / "loss_offsets.npy"),
    )

    def make_batch(rows):
        rows = np.sort(rows)
        idx, w, off = tokens_from_csr(rows, meta=meta_tok[rows], **arrays)
        y = np.unpackbits(fp_packed[cids[rows]], axis=1).astype(np.float32)
        return idx, w, off, y

    H = args.hidden
    n_bits = fp_packed.shape[1] * 8
    emb = torch.nn.EmbeddingBag(N_TOKENS, H, mode="sum")
    b1 = torch.nn.Parameter(torch.zeros(H))
    head = torch.nn.Sequential(
        torch.nn.ReLU(), torch.nn.Dropout(args.dropout),
        torch.nn.Linear(H, H), torch.nn.ReLU(), torch.nn.Dropout(args.dropout),
        torch.nn.Linear(H, n_bits),
    )
    with torch.no_grad():
        emb.weight.normal_(0, 0.05)
    emb, head = emb.to(device), head.to(device)
    b1 = torch.nn.Parameter(b1.data.to(device))
    params = list(emb.parameters()) + [b1] + list(head.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)

    def forward(idx, w, off):
        h = emb(torch.from_numpy(idx).to(device), torch.from_numpy(off).to(device),
                per_sample_weights=torch.from_numpy(w).to(device))
        return head(h + b1)

    def evaluate():
        emb.eval(); head.eval()
        losses, tani = [], []
        with torch.no_grad():
            for s in range(0, len(mon_rows), 4096):
                idx, w, off, y = make_batch(mon_rows[s:s + 4096])
                z = forward(idx, w, off)
                yt = torch.from_numpy(y).to(device)
                losses.append(float(torch.nn.functional.binary_cross_entropy_with_logits(z, yt)) * len(y))
                pred = (z > 0).float()
                inter = (pred * yt).sum(1)
                union = pred.sum(1) + yt.sum(1) - inter
                tani.append((inter / union.clamp(min=1)).cpu().numpy())
        emb.train(); head.train()
        return sum(losses) / len(mon_rows), float(np.concatenate(tani).mean())

    steps_per_epoch = int(np.ceil(min(len(sorted_rows), len(starts) * args.cap_per_structure) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    print(f"device={device} steps/epoch≈{steps_per_epoch} total≈{total_steps}", flush=True)
    history = []
    step = 0
    for epoch in range(args.epochs):
        rows = epoch_rows()
        batches = [rows[s:s + args.batch_size] for s in range(0, len(rows), args.batch_size)]
        q: queue.Queue = queue.Queue(maxsize=8)

        def producer():
            try:
                for b in batches:
                    q.put(make_batch(b))
            except BaseException as exc:  # surface errors instead of hanging
                q.put(exc)
                return
            q.put(None)

        threading.Thread(target=producer, daemon=True).start()
        te = time.time()
        run = 0.0
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            lr = args.lr * 0.5 * (1 + np.cos(np.pi * min(step / max(total_steps, 1), 1.0)))
            for g in opt.param_groups:
                g["lr"] = max(lr, 1e-5)
            idx, w, off, y = item
            z = forward(idx, w, off)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                z, torch.from_numpy(y).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run = 0.98 * run + 0.02 * float(loss) if step else float(loss)
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        val_loss, val_tani = evaluate()
        history.append({"epoch": epoch + 1, "train_loss": run, "monitor_loss": val_loss,
                        "monitor_tanimoto@0.5": val_tani, "seconds": time.time() - te})
        print(f"epoch {epoch + 1}: train {run:.4f} | monitor loss {val_loss:.4f} "
              f"tanimoto {val_tani:.3f} | {time.time() - te:.0f}s", flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    w3 = head[5]
    w2 = head[2]
    np.savez(
        out_dir / "model.npz",
        emb=emb.weight.detach().cpu().numpy().astype(np.float16),
        b1=b1.detach().cpu().numpy().astype(np.float32),
        w2=w2.weight.detach().cpu().numpy().T.astype(np.float16),
        b2=w2.bias.detach().cpu().numpy().astype(np.float32),
        w3=w3.weight.detach().cpu().numpy().T.astype(np.float16),
        b3=w3.bias.detach().cpu().numpy().astype(np.float32),
    )
    with open(out_dir / "train_manifest.json", "w") as f:
        json.dump({
            "args": vars(args), "device": device, "n_tokens": N_TOKENS,
            "n_bits": n_bits, "train_spectra": int(len(train_rows)),
            "excluded_structures": len(excluded), "history": history,
            "seconds": time.time() - t0,
        }, f, indent=2)
    print(f"wrote {out_dir / 'model.npz'} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
