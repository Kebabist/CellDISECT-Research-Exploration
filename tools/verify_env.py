"""Verify the CellDISECT environment and check available resources.

Writes results/tables/environment_verify.json.
Usage: <env python> tools/verify_env.py
Exit code 0 when the core checks pass (CPU is enough); 1 when a core check fails.
"""
from __future__ import annotations

import inspect
import json
import os
import platform
import sys
from pathlib import Path

# Do not let JAX reserve GPU memory during this check.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.15")

ROOT = Path(__file__).resolve().parents[1]


def _write(out: dict) -> None:
    out_path = ROOT / "results" / "tables" / "environment_verify.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def _resources() -> dict:
    res: dict = {}
    try:
        import psutil

        vm = psutil.virtual_memory()
        res["ram_total_gb"] = round(vm.total / 1e9, 1)
        res["ram_available_gb"] = round(vm.available / 1e9, 1)
        res["cpu_count"] = os.cpu_count()
    except Exception as exc:  # noqa: BLE001
        res["ram_error"] = repr(exc)[:200]
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            res["gpu_free_gb"] = round(free_b / 1e9, 2)
            res["gpu_total_gb"] = round(total_b / 1e9, 2)
    except Exception as exc:  # noqa: BLE001
        res["gpu_error"] = repr(exc)[:200]
    return res


def main() -> int:
    out: dict = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "versions": {},
        "checks": {},
    }
    c = out["checks"]
    problems: list[str] = []

    import numpy as np
    import pandas as pd  # noqa: F401
    import torch
    import anndata
    import scanpy

    out["versions"].update(
        {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "anndata": anndata.__version__,
            "scanpy": scanpy.__version__,
        }
    )
    c["torch_cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out["gpu"] = {
            "name": props.name,
            "total_vram_gb": round(props.total_memory / 1e9, 2),
            "capability": f"{props.major}.{props.minor}",
        }
        try:
            x = torch.ones(1024, 1024, device="cuda")
            out["gpu"]["matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
            del x
        except Exception as exc:  # noqa: BLE001
            out["gpu"]["matmul_error"] = repr(exc)[:300]
            problems.append("torch CUDA matmul failed")
    else:
        out["notes"] = ["PyTorch CUDA is not available: training will use the CPU."]

    # JAX: CellDISECT only needs JAX on CPU. A GPU device is optional.
    try:
        import jax
        import jaxlib

        out["versions"]["jax"] = jax.__version__
        out["versions"]["jaxlib"] = getattr(jaxlib, "__version__", "unknown")
        try:
            devices = jax.devices()
            out["jax_devices"] = [str(d) for d in devices]
            c["jax_gpu_available"] = any(
                "cuda" in str(d).lower() or "gpu" in str(d).lower() for d in devices
            )
            import jax.numpy as jnp

            r = jnp.ones((4, 4)) @ jnp.ones((4, 4))
            r.block_until_ready()
            c["jax_compute_ok"] = bool(abs(float(r[0, 0]) - 4.0) < 1e-6)
            if not c["jax_compute_ok"]:
                problems.append("JAX compute self-test failed")
        except Exception as exc:  # noqa: BLE001
            c["jax_gpu_available"] = False
            c["jax_compute_ok"] = False
            c["jax_runtime_error"] = repr(exc)[:500]
            problems.append("JAX runtime check failed")
    except Exception as exc:  # noqa: BLE001
        c["jax_import_error"] = repr(exc)[:500]
        problems.append("JAX import failed")

    try:
        import scvi
        import celldisect
        from celldisect import CellDISECT, perturbation_metrics

        out["versions"]["scvi_tools"] = scvi.__version__
        out["versions"]["celldisect"] = getattr(celldisect, "__version__", "unknown")

        c["api_predict_perturbation"] = hasattr(CellDISECT, "predict_perturbation")
        c["api_predict_perturbations"] = hasattr(CellDISECT, "predict_perturbations")
        c["api_perturbation_metrics"] = callable(perturbation_metrics)
        c["api_predict_counterfactuals"] = hasattr(CellDISECT, "predict_counterfactuals")
        if c["api_predict_perturbation"]:
            out["signature_predict_perturbation"] = str(
                inspect.signature(CellDISECT.predict_perturbation)
            )
        for key in ("api_predict_perturbation", "api_predict_perturbations", "api_perturbation_metrics"):
            if not c[key]:
                problems.append(f"missing CellDISECT API: {key}")

        # metric smoke test: perfect prediction -> pearson_delta 1, mse 0
        try:
            rng = np.random.default_rng(0)
            ctrl = rng.poisson(2.0, size=(50, 30)).astype(np.float32)
            true = rng.poisson(3.0, size=(50, 30)).astype(np.float32)
            m = perturbation_metrics(true, true, ctrl, top_n_de=5)
            out["metric_self_test"] = {k: round(float(v), 6) for k, v in m.items()}
            c["metric_self_test_ok"] = (
                abs(m["pearson_delta"] - 1.0) < 1e-6 and abs(m["mse"]) < 1e-9
            )
        except Exception as exc:  # noqa: BLE001
            c["metric_self_test_ok"] = False
            out["metric_self_test_error"] = repr(exc)[:300]
        if not c["metric_self_test_ok"]:
            problems.append("metric self-test failed")

        # GPU smoke test if available: setup only, no training, tiny data (200 x 40)
        if torch.cuda.is_available():
            try:
                import anndata as ad

                rng = np.random.default_rng(1)
                n, g = 200, 40
                X = np.asarray(rng.poisson(1.5, size=(n, g)).astype(np.float32), dtype=np.float32)
                adata = ad.AnnData(X=X)
                adata.layers["counts"] = X.copy()
                adata.obs["condition"] = pd.Categorical(["ctrl"] * 100 + ["A"] * 50 + ["B"] * 50)
                adata.obs["cell_type"] = pd.Categorical(["k562"] * n)
                cat = "condition"
                embs = {
                    "ctrl": np.zeros(8, dtype=np.float32),
                    "A": rng.normal(size=8).astype(np.float32),
                    "B": rng.normal(size=8).astype(np.float32),
                    "C": rng.normal(size=8).astype(np.float32),
                }
                adata.uns["pert_embeddings"] = embs
                try:
                    CellDISECT.setup_anndata(
                        adata,
                        layer="counts",
                        categorical_covariate_keys=[cat],
                        continuous_covariate_keys=[],
                        perturbation_key=cat,
                        perturbation_embedding_key="pert_embeddings",
                        perturbation_combination_delimiter="+",
                    )
                except TypeError:
                    CellDISECT.setup_anndata(
                        adata, layer="counts", categorical_covariate_keys=[cat], continuous_covariate_keys=[]
                    )
                c["smoke_setup_anndata_ok"] = True
            except Exception as exc:  # noqa: BLE001
                c["smoke_setup_anndata_ok"] = False
                c["smoke_setup_anndata_error"] = repr(exc)[:500]
    except Exception as exc:  # noqa: BLE001
        c["celldisect_import_error"] = repr(exc)[:500]
        problems.append("celldisect import failed")

    out["resources"] = _resources()
    out["ok"] = not problems
    out["problems"] = problems
    _write(out)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
