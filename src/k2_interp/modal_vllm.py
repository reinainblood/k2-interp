"""Batched vLLM rollouts on the immutable K2 checkpoint; deploy in Modal FDR."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen

import modal

from k2_interp.registry import CHECKPOINTS
from k2_interp.transport_common import post_with_result_poll

ENVIRONMENT = "FDR"
PROJECT = Path(__file__).resolve().parents[2]
CHECKPOINT = os.environ.get("K2_CHECKPOINT", "sft_3_1500")
CUSTOM_MODEL_PATH = os.environ.get("K2_MODEL_PATH")
if not CUSTOM_MODEL_PATH and CHECKPOINT not in CHECKPOINTS:
    raise ValueError("K2_CHECKPOINT is not in the immutable checkpoint registry")
REVISION = (
    os.environ.get("K2_CHECKPOINT_REVISION", CHECKPOINTS["sft_3_1500"])
    if CUSTOM_MODEL_PATH
    else CHECKPOINTS[CHECKPOINT]
)
MODEL_PATH = Path(CUSTOM_MODEL_PATH) if CUSTOM_MODEL_PATH else Path("/weights") / REVISION
APP_NAME = (
    "k2-interp-vllm-" + CHECKPOINT.replace("_", "-") + os.environ.get("K2_VLLM_APP_SUFFIX", "")
)
VLLM_URL = os.environ.get(
    "K2_VLLM_URL", f"https://snorkelai-fdr--{APP_NAME}-serve.us-east.modal.run"
)
# Resolved from vllm/vllm-openai:latest (linux/amd64) on 2026-11-30. The
# official K2 recipe specifies latest; pin the actual artifact for reproducibility.
VLLM_IMAGE = (
    "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
)

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("k2-interp-weights", environment_name=ENVIRONMENT)
legacy = modal.Volume.from_name("k2-horizon-bf16-weights", environment_name=ENVIRONMENT)
runs = modal.Volume.from_name("k2-interp-sft-runs", environment_name=ENVIRONMENT)
artifacts = modal.Volume.from_name("k2-interp-artifacts", environment_name=ENVIRONMENT)
proxy = modal.Secret.from_name("lhm-glm53-proxy", environment_name=ENVIRONMENT)
image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .pip_install("vllm==0.34.0")
    .add_local_dir(str(PROJECT / "src"), "/opt/k2-interp/src", copy=True)
    .add_local_file(str(PROJECT / "pyproject.toml"), "/opt/k2-interp/pyproject.toml", copy=True)
    .add_local_file(str(PROJECT / "README.md"), "/opt/k2-interp/README.md", copy=True)
    .run_commands("pip install --no-deps /opt/k2-interp")
    .entrypoint([])
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_DEACTIVATE_ASYNC_LOAD": "1",
            "K2_CHECKPOINT": CHECKPOINT,
            "K2_MODEL_PATH": CUSTOM_MODEL_PATH or "",
            "K2_CHECKPOINT_REVISION": REVISION,
        }
    )
)
transport_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("httpx==0.28.1", "pydantic==2.14.1", "huggingface-hub==1.33.0")
    .add_local_dir(str(PROJECT / "src"), "/opt/k2-interp/src", copy=True)
    .add_local_file(str(PROJECT / "pyproject.toml"), "/opt/k2-interp/pyproject.toml", copy=True)
    .add_local_file(str(PROJECT / "README.md"), "/opt/k2-interp/README.md", copy=True)
    .run_commands("pip install --no-deps /opt/k2-interp")
    .env(
        {
            "K2_CHECKPOINT": CHECKPOINT,
            "K2_MODEL_PATH": CUSTOM_MODEL_PATH or "",
            "K2_CHECKPOINT_REVISION": REVISION,
            "K2_VLLM_URL": VLLM_URL,
        }
    )
)


def validate_merged_checkpoint(model_path: Path, revision: str) -> dict:
    receipt = json.loads((model_path / "merge-receipt.json").read_text())
    if receipt.get("status") != "complete" or receipt["base"]["revision"] != revision:
        raise ValueError("Merged checkpoint does not match the requested base revision")
    shards = sorted(model_path.glob("*.safetensors"))
    if len(shards) != receipt["weight_shards"]:
        raise ValueError("Merged checkpoint shard count mismatch")
    if sum(path.stat().st_size for path in shards) != receipt["weight_bytes"]:
        raise ValueError("Merged checkpoint byte count mismatch")
    return receipt


@app.function(
    image=image,
    gpu="H200:8",
    cpu=16,
    memory=262144,
    min_containers=int(os.environ.get("K2_VLLM_MIN_CONTAINERS", "0")),
    max_containers=int(os.environ.get("K2_VLLM_MAX_CONTAINERS", "4")),
    scaledown_window=int(os.environ.get("K2_VLLM_IDLE_SECONDS", "300")),
    timeout=86400,
    startup_timeout=1800,
    volumes={
        "/weights": weights.with_mount_options(read_only=True),
        "/legacy": legacy.with_mount_options(read_only=True),
        "/out": runs.with_mount_options(read_only=True),
    },
)
@modal.concurrent(max_inputs=int(os.environ.get("K2_VLLM_MAX_INPUTS", "64")))
@modal.web_server(8000, startup_timeout=1800, requires_proxy_auth=True)
def serve():
    if CUSTOM_MODEL_PATH:
        receipt = validate_merged_checkpoint(MODEL_PATH, REVISION)
        weight_manifest_sha256 = receipt["base"]["weight_manifest_sha256"]
    else:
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
        weight_manifest_sha256 = lock["weight_manifest_sha256"]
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
                "weight_manifest_sha256": weight_manifest_sha256,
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


@app.function(
    image=transport_image, secrets=[proxy], volumes={"/artifacts": artifacts}, timeout=3600
)
def smoke(base_url: str, run_id: str):
    """Authenticated public-prompt identity smoke; saves frozen inputs privately."""
    import httpx

    from k2_interp.harbor import normalize_vllm_response

    if not base_url.startswith("https://") or not base_url.endswith(".modal.run"):
        raise ValueError("Use the exact HTTPS Modal web-function URL")
    token = os.environ.get("MODAL_FDR_PROXY_TOKEN")
    if token:
        headers = {"Authorization": "Bearer " + token}
    else:
        ids = [(k, v) for k, v in os.environ.items() if v.startswith("wk-")]
        secrets = [(k, v) for k, v in os.environ.items() if v.startswith("ws-")]
        if len(ids) != 1 or len(secrets) != 1:
            raise RuntimeError("Expected exactly one existing Modal proxy credential pair")
        headers = {"Modal-Key": ids[0][1], "Modal-Secret": secrets[0][1]}
    prompts = [
        "Name one prime number greater than 100.",
        "What is the capital of France?",
    ]
    bodies = []
    with httpx.Client(timeout=1800) as client:
        denied = client.get(base_url + "/health")
        if denied.status_code not in (401, 403):
            raise AssertionError("Anonymous access was not rejected")
        for path in ("/health", "/v1/models"):
            response = client.get(base_url + path, headers=headers)
            while response.status_code in (301, 302, 303, 307, 308):
                destination = urljoin(base_url, response.headers["location"])
                if urlsplit(destination).netloc != urlsplit(base_url).netloc:
                    raise RuntimeError("Refusing a cross-origin readiness redirect")
                response = client.get(destination, headers=headers)
            response.raise_for_status()
        for prompt in prompts:
            payload = {
                "model": CHECKPOINT,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4,
                "temperature": 0,
                "top_p": 1,
                "seed": 17,
                "chat_template_kwargs": {"reasoning_effort": "high"},
                "return_token_ids": True,
                "logprobs": True,
                "top_logprobs": 0,
            }
            response = client.post(base_url + "/v1/chat/completions", headers=headers, json=payload)
            redirects = 0
            while response.status_code in (301, 302, 303, 307, 308):
                destination = urljoin(base_url, response.headers["location"])
                if urlsplit(destination).netloc != urlsplit(base_url).netloc:
                    raise RuntimeError("Refusing a cross-origin result-poll redirect")
                response = client.get(destination, headers=headers)
                redirects += 1
            response.raise_for_status()
            body = normalize_vllm_response(response.json(), CHECKPOINT, REVISION)
            if not body["k2_interp"]["output_ids"]:
                raise AssertionError("Smoke returned no output tokens")
            body["public_prompt"] = prompt
            body["result_poll_redirects"] = redirects
            bodies.append(body)
    root = Path("/artifacts") / CHECKPOINT / run_id
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / "served.json.tmp"
    temporary.write_text(json.dumps({"schema": "k2-interp/vllm-smoke/1", "runs": bodies}))
    temporary.replace(root / "served.json")
    artifacts.commit()
    return {
        "status": "passed",
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "path": str(root),
        "runs": [
            {
                "id": body["id"],
                "prompt_tokens": len(body["k2_interp"]["input_ids"]),
                "output_tokens": len(body["k2_interp"]["output_ids"]),
                "finish_reason": body["k2_interp"]["finish_reason"],
            }
            for body in bodies
        ],
    }


@app.function(image=transport_image, secrets=[proxy], timeout=86400, max_containers=16)
def request(payload: dict):
    """Authenticated FDR transport for K2Agent; returns exact vLLM token identity."""
    import httpx

    from k2_interp.harbor import normalize_vllm_response

    base_url = os.environ.get(
        "K2_VLLM_URL",
        "https://snorkelai-fdr--k2-interp-vllm-sft-3-1500-serve.us-east.modal.run",
    )
    token = os.environ.get("MODAL_FDR_PROXY_TOKEN")
    if token:
        headers = {"Authorization": "Bearer " + token}
    else:
        ids = [(k, v) for k, v in os.environ.items() if v.startswith("wk-")]
        secrets = [(k, v) for k, v in os.environ.items() if v.startswith("ws-")]
        if len(ids) != 1 or len(secrets) != 1:
            raise RuntimeError("Expected exactly one existing Modal proxy credential pair")
        headers = {"Modal-Key": ids[0][1], "Modal-Secret": secrets[0][1]}
    with httpx.Client(timeout=None) as client:
        response, redirects = post_with_result_poll(client, base_url, headers, payload)
    body = normalize_vllm_response(response.json(), CHECKPOINT)
    body["transport_result_poll_redirects"] = redirects
    return body
