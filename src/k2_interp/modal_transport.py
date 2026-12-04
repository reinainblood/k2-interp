"""Lightweight authenticated transport for the existing FDR vLLM rollout server."""

from __future__ import annotations

import os

import modal

from k2_interp.modal_vllm import transport_image
from k2_interp.registry import CHECKPOINTS
from k2_interp.transport_common import post_with_result_poll

app = modal.App("k2-interp-transport-sft-3-1500" + os.environ.get("K2_TRANSPORT_APP_SUFFIX", ""))
proxy = modal.Secret.from_name("lhm-glm53-proxy", environment_name="FDR")


@app.function(image=transport_image, secrets=[proxy], timeout=86400, max_containers=16)
def request(payload: dict):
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
    body = normalize_vllm_response(
        response.json(),
        os.environ.get("K2_CHECKPOINT", "sft_3_1500"),
        os.environ.get("K2_CHECKPOINT_REVISION", CHECKPOINTS["sft_3_1500"]),
    )
    body["transport_result_poll_redirects"] = redirects
    return body
