"""Inspect the Norman data and gene embeddings; compare the prepared split with the authors' tutorial output.

Usage: python src/data_inspection.py [--data-dir data]
Writes results/tables/data_inspection.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    from data_prep import compare_expected, prepare_norman

    print("== raw file checks ==")
    for rel in ["norman/perturb_processed.h5ad", "GenePT_gene_embedding_ada_text.pickle", "kang_normalized_hvg.h5ad"]:
        p = data_dir / rel
        print(f"  {rel}: exists={p.exists()} bytes={p.stat().st_size if p.exists() else None}")

    import h5py
    from anndata._io.specs.registry import read_elem  # pinned anndata 0.10.8

    # Read metadata only with h5py. `scanpy.read_h5ad(..., backed='r')` loads the dense counts layer (1.8 GB) into RAM.
    with h5py.File(data_dir / "norman" / "perturb_processed.h5ad", "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        x_node = f["X"]
        x_dtype = str(x_node.dtype) if isinstance(x_node, h5py.Dataset) else str(x_node["data"].dtype)
        raw_info = {
            "shape": [int(obs.shape[0]), int(var.shape[0])],
            "obs_columns": list(obs.columns),
            "layers": list(f["layers"].keys()),
            "var_columns": list(var.columns),
            "X_dtype": x_dtype,
        }
        for col in ["condition", "perturbation"]:
            if col in obs.columns:
                vc = obs[col].astype(str).value_counts()
                raw_info[f"{col}_n_unique"] = int(len(vc))
                raw_info[f"{col}_top5"] = {str(k): int(v) for k, v in vc.head(5).items()}
                raw_info[f"{col}_ctrl_cells"] = int(vc.get("ctrl", 0))
    print(json.dumps(raw_info, indent=2))

    print("\n== prepare_norman (tutorial steps, seed 42) ==")
    prep = prepare_norman(data_dir)
    obs = prep["observed"]
    print("\n== comparison with authors' tutorial output ==")
    rows = compare_expected(obs)
    for row in rows:
        k = row["check"]
        shown = row["ours"] if isinstance(row["ours"], int) else f"list(n={len(str(row['ours']).split(','))})"
        print(f"  {k:34s} match={row['match']} (exact order={row['exact_order_match']}) ours={shown}")
    comp = pd.DataFrame(rows)

    ad = prep["adata_eval"]
    X = ad.X[:5000]
    Xd = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    counts_info = {
        "sample_min": float(Xd.min()),
        "sample_max": float(Xd.max()),
        "integers": bool(np.allclose(Xd, np.round(Xd))),
    }
    embs = prep["gene_embeddings"]
    emb_info = {
        "n_genes": len(embs),
        "dim": obs["embedding_dim"],
        "ctrl_norm": float(np.linalg.norm(embs["ctrl"])),
        "FOXO4_norm": float(np.linalg.norm(embs["FOXO4"])),
        "all_finite_sample": bool(all(np.isfinite(embs[g]).all() for g in list(embs)[:200])),
    }
    print("counts sample:", counts_info)
    print("embeddings:", {k: v for k, v in emb_info.items() if k != "all_finite_sample"})
    out = {"raw": raw_info, "prepared": obs, "comparison": rows, "counts_sample": counts_info, "embeddings": emb_info, "all_expected_match": bool(comp["match"].all()), "all_exact_order_match": bool(comp["exact_order_match"].all())}
    out_path = ROOT / "results" / "tables" / "data_inspection.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("\nall_expected_match:", out["all_expected_match"], "| all_exact_order_match:", out["all_exact_order_match"])
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
