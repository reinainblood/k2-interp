"""Batched vLLM rollouts on the immutable K2 checkpoint; deploy in Modal FDR."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

import modal

from k2_interp.registry import CHECKPOINTS

ENVIRONMENT = "FDR"
CHECKPOINT = os.environ.get("K2_CHECKPOINT", "sft_3_1500")
if CHECKPOINT not in CHECKPOINTS:
    raise ValueError("K2_CHECKPOINT is not in the immutable checkpoint registry")
REVISION = CHECKPOINTS[CHECKPOINT]
MODEL_PATH = Path("/weights") / REVISION
APP_NAME = "k2-interp-vllm-" + CHECKPOINT.replace("_", "-")
# Resolved from vllm/vllm-openai:latest (linux/amd64) on 2026-11-30. The
# official K2 recipe specifies latest; pin the actual artifact for reproducibility.
VLLM_IMAGE = (
    "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
)

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("k2-interp-weights", environment_name=ENVIRONMENT)
legacy = modal.Volume.from_name("k2-horizon-bf16-weights", environment_name=ENVIRONMENT)
image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_DEACTIVATE_ASYNC_LOAD": "1",
            "K2_CHECKPOINT": CHECKPOINT,
        }
    )
)


@app.function(
    image=image,
    gpu="H200:8",
    cpu=16,
    memory=262144,
    min_containers=0,
    max_containers=int(os.environ.get("K2_VLLM_MAX_CONTAINERS", "4")),
    scaledown_window=int(os.environ.get("K2_VLLM_IDLE_SECONDS", "300")),
    timeout=86400,
    startup_timeout=1800,
    retries=0,
    volumes={
        "/weights": weights.with_mount_options(read_only=True),
        "/legacy": legacy.with_mount_options(read_only=True),
    },
)
@modal.concurrent(max_inputs=int(os.environ.get("K2_VLLM_MAX_INPUTS", "64")))
@modal.web_server(8000, startup_timeout=1800, requires_proxy_auth=True)
def serve():
    lock = json.loads((MODEL_PATH / "snapshot.json").read_text())
    if (
        lock["checkpoint"] != CHECKPOINT
        or lock["revision"] != REVISION
        or not lock["weights_verified"]
    ):
        raise ValueError("Prepared snapshot does not match the requested immutable checkpoint")
    shards = {k: v for k, v in lock["files"].items() if k.endswith(".safetensors")}
    if len(shards) != 61:
        raise ValueError("K2 Horizon requires exactly 61 verified weight shards")
    for name, meta in shards.items():
        path = MODEL_PATH / name
        if not path.is_file() or path.stat().st_size != meta["size"]:
            raise ValueError(f"Incomplete checkpoint shard: {name}")
    names = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        )
        .strip()
        .splitlines()
    )
    if len(names) != 8 or any("H200" not in name for name in names):
        raise RuntimeError(f"Expected eight H200s, got {names}")
    print(
        json.dumps(
            {
                "checkpoint": CHECKPOINT,
                "revision": REVISION,
                "weight_manifest_sha256": lock["weight_manifest_sha256"],
                "gpus": names,
                "recipe": "IFM vLLM H200 single-node TP8+EP BF16",
            }
        ),
        flush=True,
    )
    command = [
        "vllm",
        "serve",
        str(MODEL_PATH),
        "--served-model-name",
        CHECKPOINT,
        "--trust-remote-code",
        "--chat-template-content-format",
        "string",
        "--dtype",
        "bfloat16",
        "--enable-expert-parallel",
        "--tensor-parallel-size",
        "8",
        "--reasoning-parser",
        "k2_horizon",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "k2_horizon",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    process = subprocess.Popen(command)
    deadline = time.monotonic() + 1750
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup: {process.returncode}")
        try:
            with urlopen("http://127.0.0.1:8000/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (OSError, TimeoutError):
            pass
        time.sleep(5)
    process.terminate()
    raise TimeoutError("vLLM startup exceeded 1750 seconds")
