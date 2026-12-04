"""CritPt two-turn generation with exact token identity and replay-ready caching."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
import yaml

from .harbor import normalize_vllm_response
from .registry import CHECKPOINTS


def load_inputs(dataset: str | Path, prompts_dir: str | Path) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in Path(dataset).read_text().splitlines() if line.strip()]
    prompts = {
        name: yaml.safe_load((Path(prompts_dir) / f"{name}.yaml").read_text())
        for name in ("turn1", "turn2")
    }
    if len(rows) != 70:
        raise ValueError("CritPt v2 requires exactly 70 problems")
    return rows, prompts


def select_problems(rows: list[dict], problem_ids: list[str] | None) -> list[dict]:
    if not problem_ids:
        return rows
    selected = [row for row in rows if row["problem_id"] in problem_ids]
    if len(selected) != len(problem_ids):
        raise ValueError(f"Requested CritPt problem IDs were not found: {problem_ids}")
    return selected


def turn_payloads(
    row: dict, seed: int, prompts: dict, checkpoint: str = "sft_3_1500"
) -> tuple[dict, dict]:
    system = prompts["turn1"]["system"]
    user = prompts["turn1"]["user"].format(problem=row["problem"])
    base = {
        "model": checkpoint,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": "high"},
        "return_token_ids": True,
        "logprobs": True,
        "top_logprobs": 0,
    }
    first = {
        **base,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    return first, base | {
        "turn2_template": prompts["turn2"]["user"],
        "turn1_user": user,
        "system": system,
    }


def extract_code(text: str) -> str:
    matches = re.findall(r"```(?:python)?\s*\n(.*?)\n```", text or "", re.DOTALL)
    return (matches[-1] if matches else text or "").strip()


def post_with_redirects(
    client: httpx.Client, base_url: str, payload: dict, checkpoint: str = "sft_3_1500"
) -> dict:
    response = client.post(base_url + "/v1/chat/completions", json=payload)
    # Match the serving function's 24-hour lifetime; long official generations
    # must not be failed by an arbitrary client-side polling cutoff.
    deadline = time.monotonic() + 86400
    while response.status_code in (301, 302, 303, 307, 308):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out polling the vLLM result")
        destination = urljoin(str(response.url), response.headers["location"])
        if urlsplit(destination).netloc != urlsplit(base_url).netloc:
            raise RuntimeError("Refusing cross-origin result-poll redirect")
        try:
            delay = max(0.1, float(response.headers.get("Retry-After", "1")))
        except ValueError:
            delay = 1.0
        time.sleep(min(delay, remaining))
        response = client.get(destination)
    if response.status_code != 200:
        raise RuntimeError(f"vLLM returned HTTP {response.status_code}: {response.text[:500]}")
    return normalize_vllm_response(response.json(), checkpoint, CHECKPOINTS["sft_3_1500"])


def post_modal(payload: dict, transport_app: str = "k2-interp-transport-sft-3-1500") -> dict:
    import modal

    function = modal.Function.from_name(transport_app, "request", environment_name="FDR")
    return function.remote(payload)


def run_task(
    row: dict,
    seed: int,
    prompts: dict,
    base_url: str,
    token: str,
    transport: str = "http",
    checkpoint: str = "sft_3_1500",
    transport_app: str = "k2-interp-transport-sft-3-1500",
) -> dict:
    first, second = turn_payloads(row, seed, prompts, checkpoint)
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    started = time.perf_counter()
    post = (lambda payload: post_modal(payload, transport_app)) if transport == "modal" else None
    if post is None and transport != "http":
        raise ValueError(f"Unknown transport {transport!r}")
    with httpx.Client(headers=headers, timeout=1800) as client:
        turn1 = post(first) if post else post_with_redirects(client, base_url, first, checkpoint)
        first_message = turn1["choices"][0]["message"]
        turn1_text = re.sub(
            r"<think>.*?</think>|<thinking>.*?</thinking>",
            "",
            first_message.get("content") or "",
            flags=re.DOTALL,
        ).strip()
        second_payload = {
            **second,
            "messages": [
                {"role": "system", "content": second["system"]},
                {"role": "user", "content": second["turn1_user"]},
                {"role": "assistant", "content": turn1_text, "reasoning_content": ""},
                {
                    "role": "user",
                    "content": second["turn2_template"].format(code_template=row["code_template"]),
                },
            ],
        }
        second_payload.pop("turn2_template")
        second_payload.pop("turn1_user")
        second_payload.pop("system")
        turn2 = (
            post(second_payload)
            if post
            else post_with_redirects(client, base_url, second_payload, checkpoint)
        )
    elapsed = time.perf_counter() - started
    turn2_message = turn2["choices"][0]["message"]
    submission = {
        "problem_id": row["problem_id"],
        "generated_code": f"```python\n{extract_code(turn2_message.get('content') or '')}\n```",
        "model": checkpoint,
        "generation_config": {
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": seed,
            "reasoning_effort": "high",
        },
    }
    output_tokens = sum(
        response.get("usage", {}).get("completion_tokens", 0) for response in (turn1, turn2)
    )
    return {
        "schema": "k2-interp/critpt-generation/1",
        "status": "complete",
        "problem_id": row["problem_id"],
        "seed": seed,
        "seconds": elapsed,
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / elapsed,
        "turn1": turn1,
        "turn2": turn2,
        "submission": submission,
    }


def proxy_token(env_file: str | Path) -> str:
    values = {}
    for line in Path(env_file).read_text().splitlines():
        if line.startswith("MODAL_PROXY_TOKEN="):
            values["token"] = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not values.get("token"):
        raise ValueError("MODAL_PROXY_TOKEN is absent")
    return values["token"]


def resume_state(responses_path: Path) -> tuple[set[tuple[str, int]], dict]:
    completed = set()
    totals = {"complete": 0, "error": 0, "output_tokens": 0, "seconds": 0.0}
    if responses_path.exists():
        for line in responses_path.read_text().splitlines():
            if not line.strip():
                continue
            result = json.loads(line)
            if result.get("status") != "complete":
                continue
            completed.add((result["problem_id"], result["seed"]))
            totals["output_tokens"] += result["output_tokens"]
            totals["seconds"] += result["seconds"]
    totals["complete"] = len(completed)
    return completed, totals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prompts-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--env-file", default="/Users/kruge/Documents/ChatGPT/NVIDIA/.env")
    parser.add_argument(
        "--base-url",
        default="https://snorkelai-fdr--k2-interp-vllm-sft-3-1500-serve.us-east.modal.run",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 37, 71, 107])
    parser.add_argument("--problem-id", action="append", dest="problem_ids")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--transport", choices=["http", "modal"], default="http")
    parser.add_argument("--checkpoint", default="sft_3_1500")
    parser.add_argument("--transport-app", default="k2-interp-transport-sft-3-1500")
    args = parser.parse_args()
    rows, prompts = load_inputs(args.dataset, args.prompts_dir)
    rows = select_problems(rows, args.problem_ids)
    token = proxy_token(args.env_file) if args.transport == "http" else ""
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "checkpoint.json"
    if (
        identity_path.exists()
        and json.loads(identity_path.read_text())["checkpoint"] != args.checkpoint
    ):
        raise ValueError("Output directory belongs to a different checkpoint")
    identity_path.write_text(json.dumps({"checkpoint": args.checkpoint}, indent=2) + "\n")
    responses_path = output / "responses.jsonl"
    submissions_path = output / "submissions.jsonl"
    progress_path = output / "progress.json"
    completed, totals = resume_state(responses_path)
    work = [
        (row, seed)
        for seed in args.seeds
        for row in rows
        if (row["problem_id"], seed) not in completed
    ]

    def record(result):
        key = (result["problem_id"], result["seed"])
        if result["status"] == "complete":
            totals["complete"] += 1
            totals["output_tokens"] += result["output_tokens"]
            totals["seconds"] += result["seconds"]
            with submissions_path.open("a") as f:
                f.write(json.dumps(result["submission"]) + "\n")
        else:
            totals["error"] += 1
        with responses_path.open("a") as f:
            f.write(json.dumps(result) + "\n")
        progress = {
            **totals,
            "target": len(args.seeds) * len(rows),
            "last_problem_id": key[0],
            "last_seed": key[1],
            "output_tokens_per_second": (
                totals["output_tokens"] / totals["seconds"] if totals["seconds"] else 0
            ),
            "grading": "not_requested_without_approved_api_key",
        }
        progress_path.write_text(json.dumps(progress, indent=2))
        if (totals["complete"] + totals["error"]) % 10 == 0:
            print(json.dumps(progress), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                run_task,
                row,
                seed,
                prompts,
                args.base_url,
                token,
                args.transport,
                args.checkpoint,
                args.transport_app,
            ): (row, seed)
            for row, seed in work
        }
        for future in concurrent.futures.as_completed(futures):
            row, seed = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "schema": "k2-interp/critpt-generation/1",
                    "status": "error",
                    "problem_id": row["problem_id"],
                    "seed": seed,
                    "error": {"type": type(exc).__name__, "message": str(exc)[:1000]},
                }
            record(result)
    print(json.dumps(progress_path.read_text(), indent=2))


if __name__ == "__main__":
    main()
