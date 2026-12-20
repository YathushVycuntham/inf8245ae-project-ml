"""Modal High-RAM (48 GB) + 16-CPU + L4 GPU Runner for Stage-3 Master v5 (level3_master_v3.py).

Runs ALL 8 Stage-3 meta-learner heads (XGB, LGB, dXGB, dLGB, CAT, dCAT, HybMLP, PureMLP)
across 10 folds with --skip-xform --dual-deg --use-complex-eb completely in the cloud
(zero local RAM pressure, ~15 min total on 16 Xeon cores + L4 GPU!).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("inf8245ae-master-v5")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install(
        "torch==2.5.1",
        "numpy>=1.26,<2.2",
        "pandas>=2.2",
        "pyarrow>=17.0",
        "scikit-learn>=1.5",
        "scipy>=1.13",
        "xgboost>=2.1",
        "lightgbm>=4.5",
        "catboost>=1.2.7",
    )
)

data_vol = modal.Volume.from_name("inf8245ae-data")
out_vol = modal.Volume.from_name("inf8245ae-out")


@app.function(
    image=image,
    gpu="L4",
    cpu=16,
    memory=49152,
    timeout=7200,
    volumes={"/modal_data": data_vol, "/modal_out": out_vol},
)
def run_master_v5(
    repo_tar_bytes: bytes,
    tags: list[str],
    save_oof: str,
    save_sub: str | None = None,
    group_kfold: bool = False,
    l2_gate: float = 0.30,
    l2_ulm: float = 0.002,
    l2_blend: float = 0.02,
    n_trees: int = 200,
    cb_iters: int = 550,
    mlp_seeds: int = 2,
    mlp_epochs: int = 20,
) -> str:
    import tarfile
    import io

    t0 = time.time()
    work = Path("/tmp/proj")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    with tarfile.open(fileobj=io.BytesIO(repo_tar_bytes), mode="r:gz") as tf:
        tf.extractall(work)

    # Symlink competition data from /modal_data/data
    raw_dir = work / "data" / "raw" / "inf8245ae-knockdown-responses"
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    if raw_dir.exists() or raw_dir.is_symlink():
        raw_dir.unlink() if raw_dir.is_symlink() else shutil.rmtree(raw_dir)
    raw_dir.symlink_to("/modal_data/data")

    # Copy synced OOFs & submissions from /modal_out/stage3_inputs/
    (work / "experiments" / "oof").mkdir(parents=True, exist_ok=True)
    (work / "submissions").mkdir(parents=True, exist_ok=True)
    src_oof = Path("/modal_out/stage3_inputs/oof")
    src_sub = Path("/modal_out/stage3_inputs/submissions")
    for p in src_oof.glob("*.npz"):
        shutil.copy2(p, work / "experiments" / "oof" / p.name)
    for p in src_sub.glob("*.csv"):
        shutil.copy2(p, work / "submissions" / p.name)

    cmd = [
        sys.executable,
        "-m",
        "scripts.level3_master_v3",
        "--tags",
        *tags,
        "--skip-xform",
        "--dual-deg",
        "--use-complex-eb",
        "--l2-gate", str(l2_gate),
        "--l2-ulm", str(l2_ulm),
        "--l2-blend", str(l2_blend),
        "--n-trees", str(n_trees),
        "--cb-iters", str(cb_iters),
        "--mlp-seeds", str(mlp_seeds),
        "--mlp-epochs", str(mlp_epochs),
        "--save-oof", save_oof,
    ]
    if group_kfold:
        cmd.append("--group-kfold")
        cmd.append("--skip-test")
    elif save_sub:
        cmd.extend(["--save-sub", save_sub])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{work}:{work / 'src'}"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "16"

    print(f"Running Master v5 ({len(tags)} base models | gkf={group_kfold}) on 16-CPU + L4 + 48GB RAM...", flush=True)
    proc = subprocess.run(cmd, cwd=str(work), env=env, text=True, capture_output=True)
    print(proc.stdout[-8000:], flush=True)
    if proc.returncode != 0:
        print("STDERR:\n", proc.stderr[-4000:], flush=True)
        raise RuntimeError(f"Master v5 failed (rc={proc.returncode})")

    out_dest = Path("/modal_out/master_v5")
    out_dest.mkdir(parents=True, exist_ok=True)
    oof_p = work / "experiments" / "oof" / save_oof
    if oof_p.exists():
        shutil.copy2(oof_p, out_dest / save_oof)
    if save_sub and not group_kfold:
        sub_p = work / "submissions" / save_sub
        if sub_p.exists():
            shutil.copy2(sub_p, out_dest / save_sub)
    out_vol.commit()
    return f"Master v5 DONE ({time.time() - t0:.1f}s) -> /modal_out/master_v5/{save_oof}"
