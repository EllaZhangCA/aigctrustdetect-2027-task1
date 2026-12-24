"""CUDA runtime for a single NVIDIA GPU."""

import os
import sys
import time
import subprocess
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
):
    os.environ[key] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8")
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "v39_big"
V = ROOT / "v37_train"
HUB = ROOT / "models"
sys.path[:0] = [str(ROOT / "v2_breakthrough"), str(ROOT / "v12_origin")]
SEED = 391221
last = 0.0


def check(force=False):
    global last
    if not force and time.monotonic() - last < 1.5:
        return
    while True:
        line = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,memory.free,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            .decode()
            .splitlines()[0]
        )
        t, free, used = map(float, line.split(","))
        if t < 81:
            break
        time.sleep(2)
    last = time.monotonic()
    return t, free, used


def init():
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    t, free, used = check(True)
    total = torch.cuda.get_device_properties(0).total_memory
    cap = min(total - 1500 * 2**20, (free - 1350) * 2**20)
    if cap < 10 * 2**30:
        raise RuntimeError("Less than 10 GiB safely usable for inference")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    print("available cap GiB", round(cap / 2**30, 2), "free MiB", free, flush=True)
