"""Modal Serverless Parallel 10-Fold GPU Runner for INF8245AE Knockdown Responses.

Fans out all 10 CV folds simultaneously across 10 Modal GPUs (default: L4 at ~$0.80/hr),
turning a 50-minute sequential 10-fold GPU run into ~4-6 minutes wall-clock for ~$0.50!

Usage:
    modal run scripts/modal_fold_runner.py \
        --script-path scripts/kaggle_gpu_systema_tensor.py \
        --fold-env SYS_FOLDS \
        --ckpt-subdir ckpt_step41_systema_tensor
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("inf8245ae-parallel-folds")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "numpy>=1.26,<2.2",
        "pandas>=2.2",
        "pyarrow>=17.0",
        "scikit-learn>=1.5",
        "scipy>=1.13",
    )
)

data_vol = modal.Volume.from_name("inf8245ae-data")
out_vol = modal.Volume.from_name("inf8245ae-out")


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/modal_data": data_vol, "/modal_out": out_vol},
)
def run_one_fold_l4(
    fold_id: int,
    script_source: str,
    script_name: str,
    fold_env: str,
    ckpt_subdir: str,
) -> str:
    t0 = time.time()
    work_dir = Path("/tmp/work")
    work_dir.mkdir(parents=True, exist_ok=True)
    script_file = work_dir / script_name
    script_file.write_text(script_source)

    out_ckpt = Path("/modal_out") / ckpt_subdir / f"fold_{fold_id:02d}.npz"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    if out_ckpt.exists():
        return f"Fold {fold_id:02d}: already exists in /modal_out/{ckpt_subdir}, skipping."

    env = os.environ.copy()
    env[fold_env] = str(fold_id)
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.run(
        [sys.executable, str(script_file)],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    stdout_tail = "\n".join(proc.stdout.splitlines()[-12:])
    stderr_tail = "\n".join(proc.stderr.splitlines()[-15:])
    if proc.returncode != 0:
        raise RuntimeError(
            f"Fold {fold_id:02d} failed (rc={proc.returncode}):\nSTDOUT:\n{stdout_tail}\nSTDERR:\n{stderr_tail}"
        )

    local_ckpt = work_dir / "experiments" / "oof" / ckpt_subdir / f"fold_{fold_id:02d}.npz"
    if not local_ckpt.exists():
        raise FileNotFoundError(f"Expected checkpoint not found: {local_ckpt}\nSTDOUT:\n{stdout_tail}")

    shutil.copy2(local_ckpt, out_ckpt)
    out_vol.commit()
    return f"Fold {fold_id:02d} DONE ({time.time() - t0:.1f}s):\n{stdout_tail}"


@app.function(image=image, cpu=1, memory=1024, timeout=7200)
def launch_folds_remote(
    fold_list: list[int],
    script_source: str,
    script_name: str,
    fold_env: str,
    ckpt_subdir: str,
) -> list[str]:
    print(f"[Remote Coordinator] Launching {len(fold_list)} parallel Modal L4 containers for {script_name} ({fold_env})...", flush=True)
    t0 = time.time()
    results = list(
        run_one_fold_l4.starmap(
            [(f, script_source, script_name, fold_env, ckpt_subdir) for f in fold_list]
        )
    )
    print(f"\n=== All {len(fold_list)} folds complete in {time.time() - t0:.1f}s wall-clock! ===", flush=True)
    for r in results:
        print(r, flush=True)
    return results


@app.local_entrypoint()
def main(
    script_path: str,
    fold_env: str,
    ckpt_subdir: str,
    folds: str = "0,1,2,3,4,5,6,7,8,9",
) -> None:
    p = Path(script_path)
    source = p.read_text()
    fold_list = [int(x.strip()) for x in folds.split(",") if x.strip()]
    results = launch_folds_remote.remote(fold_list, source, p.name, fold_env, ckpt_subdir)
    for r in results:
        print(r, flush=True)
