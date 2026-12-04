"""Harbor adapter: run a K2 Horizon checkpoint as an agent system and freeze every trajectory.

Harbor owns the task container, timeouts, artifact collection, and the separate
verifier. This adapter owns the agent loop. It talks to one deployed k2-interp
checkpoint over ``/v1/chat/completions``, executes one fenced ``bash`` block per
assistant turn inside the container, and records, per trial, under the agent
logs directory Harbor already collects:

    k2trace/trajectory.jsonl   one record per turn; native reasoning verbatim
    k2trace/frozen.json        exact prompt/completion token ids per turn, plus
                               the full final-turn sequence for teacher-forced replay
    k2trace/adapter.json       endpoint, checkpoint, sampling, limits, adapter version

It also fills Harbor's ``AgentContext.rollout_details`` with the same token
identity, so the trajectory is first-class in Harbor's own result files.

The loop itself (:class:`AgentLoop`) depends on nothing but two callables, so it
is tested without Harbor. ``harbor`` is imported lazily inside :class:`K2Agent`;
this module imports without it, and the package never imports torch. Harbor
needs Python 3.12+, so run Harbor from its own environment with this package
installed beside it, and select the adapter with
``harbor run ... -a k2_interp.harbor:K2Agent --ak checkpoint=sft_3_1500``.

The reference endpoint uses one fenced ``bash`` block per turn. The vLLM endpoint
also exposes a strict native ``exec`` tool; each result is returned as a
``role=tool`` message keyed by its tool-call ID. Malformed or unsupported calls
are reported back without executing them. A turn whose content contains the
submit token on its own line ends the run. No action and no submit token counts
as one idle turn; ``max_idle_turns`` idle turns in a row end the run.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .registry import CHECKPOINTS

ADAPTER_VERSION = "0.3.1"
TRACE_DIR = "k2trace"
SUBMIT_TOKEN = "SUBMIT"
FENCE = re.compile(r"```(?:bash|sh|shell)\s*\n(.*?)```", re.DOTALL)

SYSTEM_PROMPT = """You are working in a Linux container at {workdir}. You cannot see the \
container; you act on it only by putting exactly one fenced ```bash block in each reply. \
The block is executed with bash, and its stdout and stderr are returned to you in the next \
message (truncated to {output_chars} characters). Commands run from {workdir}; state such as \
files persists between turns, shell variables do not.

When you are finished, or when you have nothing further you can do, write the single word \
{submit} on its own line (no fenced block in that reply). Do not write {submit} before you \
have written any deliverable the task asks for. If you cannot complete the task, say so plainly \
and then write {submit}."""

NATIVE_SYSTEM_PROMPT = """You are working in a Linux container at {workdir}. You cannot see the \
container directly. Use the `exec` function to run one bash command per tool call; its \
stdout and stderr are returned in the matching tool message (truncated to {output_chars} \
characters). Commands run from {workdir}; files persist between calls, shell variables do not. \
If you use text instead of the function, put exactly one fenced ```bash block in the reply.

When you are finished, or when you have nothing further you can do, write the single word \
{submit} on its own line (no tool call or fenced block in that reply). Do not write {submit} \
before you have written any deliverable the task asks for. If you cannot complete the task, \
say so plainly and then write {submit}."""

EXEC_TOOL = {
    "type": "function",
    "function": {
        "name": "exec",
        "description": "Run one bash command in the persistent task working directory.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}


def extract_command(content: str) -> str | None:
    """Return the first fenced bash block, or None. A second block is ignored on purpose."""
    match = FENCE.search(content or "")
    return match.group(1).strip() if match else None


def is_submit(content: str, token: str = SUBMIT_TOKEN) -> bool:
    return any(line.strip() == token for line in (content or "").splitlines())


def native_shell_calls(message: dict) -> list[dict] | None:
    """Validate native shell calls without turning malformed calls into commands."""
    calls = message.get("tool_calls")
    if not calls:
        return None
    if not isinstance(calls, list):
        return [{"error": "tool_calls must be a list", "id": None, "name": None}]
    result = []
    seen_ids = set()
    for call in calls:
        if not isinstance(call, dict):
            result.append({"error": "tool call must be an object", "id": None, "name": None})
            continue
        call_id = call.get("id") if isinstance(call.get("id"), str) else None
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = function.get("name")
        parsed = {"id": call_id, "name": name}
        if call_id is None or call_id in seen_ids:
            parsed["error"] = "tool call IDs must be present and unique within the turn"
            result.append(parsed)
            continue
        seen_ids.add(call_id)
        if call.get("type", "function") != "function" or name not in (
            "exec",
            "shell",
            "bash",
            "run_command",
            "execute_command",
        ):
            parsed["error"] = f"unsupported tool {name!r}; use exec with a command string"
            result.append(parsed)
            continue
        try:
            arguments = json.loads(function.get("arguments", ""))
        except (json.JSONDecodeError, TypeError):
            parsed["error"] = "tool arguments must be a JSON object string"
            result.append(parsed)
            continue
        if (
            not isinstance(arguments, dict)
            or set(arguments) != {"command"}
            or not isinstance(arguments.get("command"), str)
            or not arguments["command"].strip()
        ):
            parsed["error"] = "exec requires exactly one nonempty command string"
            result.append(parsed)
            continue
        parsed["command"] = arguments["command"].strip()
        result.append(parsed)
    return result


NATIVE_TOOL_CALL = re.compile(
    r"<ifm\|tool_call>\s*(?P<name>[A-Za-z_][A-Za-z0-9_-]*)\s*"
    r"(?P<body>.*?)</ifm\|tool_call>",
    re.DOTALL,
)
NATIVE_ARG = re.compile(
    r"<ifm\|arg_key>(?P<key>[^<\n]+?)(?:</ifm\|arg_key>|>)\s*"
    r"<ifm\|arg_value>(?P<value>.*?)</ifm\|arg_value>",
    re.DOTALL,
)


def native_markup_tool_calls(content: str, response_id: str) -> list[dict]:
    """Turn complete native exec/shell/bash markup into strict structured calls."""
    result = []
    for index, match in enumerate(NATIVE_TOOL_CALL.finditer(content or "")):
        name = match.group("name")
        if name not in ("exec", "shell", "bash"):
            continue
        arguments_found = [
            (arg.group("key").strip(), arg.group("value").strip())
            for arg in NATIVE_ARG.finditer(match.group("body"))
        ]
        command = None
        for key, raw in arguments_found:
            if key not in ("cmd", "command", "func", "function_exec", "func_tool_input"):
                continue
            if key == "func_tool_input":
                try:
                    arguments = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                command = arguments.get("command") if isinstance(arguments, dict) else None
            else:
                command = raw
        if not isinstance(command, str):
            continue
        command = command.strip()
        if not command:
            continue
        result.append(
            {
                "id": f"{response_id}-native-{index}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({"command": command}),
                },
            }
        )
    return result


def truncate(text: str | None, limit: int) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    head = limit // 2
    return text[:head] + f"\n...[{len(text) - limit} characters truncated]...\n" + text[-head:]


def post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode())


def normalize_vllm_response(response: dict, checkpoint: str, revision: str | None = None) -> dict:
    """Adapt vLLM's actual token identity to the frozen-trajectory contract.

    Never reconstruct either token sequence from rendered text. vLLM returns
    prompt IDs at response level, completion IDs on each choice, and sampled
    logprobs in OpenAI's ``logprobs.content`` list.
    """
    if "k2_interp" in response:
        choice = response["choices"][0]
        message = choice.get("message") or {}
        if not message.get("tool_calls"):
            calls = native_markup_tool_calls(message.get("content") or "", response["id"])
            if calls:
                message["tool_calls"] = calls
        choice["message"] = message
        return response
    if response.get("model") != checkpoint:
        raise ValueError(f"Endpoint served {response.get('model')!r}, expected {checkpoint!r}")
    if len(response.get("choices", [])) != 1:
        raise ValueError("Frozen K2Agent trajectories require exactly one completion choice")
    choice = response["choices"][0]
    prompt_ids = response.get("prompt_token_ids")
    output_ids = choice.get("token_ids")
    if not isinstance(prompt_ids, list) or not isinstance(output_ids, list):
        raise ValueError("vLLM response omitted actual prompt/completion token IDs")
    content = (choice.get("logprobs") or {}).get("content")
    if not isinstance(content, list) or len(content) != len(output_ids):
        raise ValueError("vLLM response omitted one sampled-token logprob per output token")
    message = choice.get("message") or {}
    # Current vLLM names the parsed channel `reasoning`; K2's native chat
    # template consumes `reasoning_content` on the following turn.
    if "reasoning_content" not in message and "reasoning" in message:
        message["reasoning_content"] = message["reasoning"]
    message.setdefault("reasoning_content", "")
    if not message.get("tool_calls"):
        calls = native_markup_tool_calls(message.get("content") or "", response["id"])
        if calls:
            message["tool_calls"] = calls
    choice["message"] = message
    response["k2_interp"] = {
        "revision": revision or CHECKPOINTS[checkpoint],
        "run_id": response["id"],
        "captured": False,
        "input_ids": prompt_ids,
        "output_ids": output_ids,
        "output_logprobs": [entry["logprob"] for entry in content],
        "finish_reason": choice["finish_reason"],
        "mode": "generation",
    }
    return response


class FrozenTrajectory:
    """Per-turn token identity, written after every turn so a timeout still leaves a record."""

    def __init__(self, path: Path):
        self.path = path
        self.turns: list[dict] = []

    def add(self, turn: int, block: dict) -> None:
        self.turns.append(
            {
                "turn": turn,
                "run_id": block["run_id"],
                "revision": block["revision"],
                "prompt_token_ids": block["input_ids"],
                "completion_token_ids": block["output_ids"],
                "logprobs": block["output_logprobs"],
                "finish_reason": block["finish_reason"],
                "captured": block.get("captured", False),
            }
        )
        self.write()

    def payload(self) -> dict:
        final = self.turns[-1] if self.turns else None
        return {
            "schema": "k2-interp/harbor-frozen/1",
            "turns": self.turns,
            # The sequence the model saw on its last turn with that turn's completion
            # appended. Replay it teacher-forced to capture every position once.
            "final_sequence": (
                final["prompt_token_ids"] + final["completion_token_ids"] if final else []
            ),
            "final_prompt_length": len(final["prompt_token_ids"]) if final else 0,
        }

    def write(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.payload()))
        os.replace(tmp, self.path)

    def rollout_detail(self) -> dict:
        return {
            "prompt_token_ids": [t["prompt_token_ids"] for t in self.turns],
            "completion_token_ids": [t["completion_token_ids"] for t in self.turns],
            "logprobs": [t["logprobs"] for t in self.turns],
            "extra": {
                "k2_interp_run_id": [t["run_id"] for t in self.turns],
                "finish_reason": [t["finish_reason"] for t in self.turns],
            },
        }


@dataclass
class LoopSettings:
    workdir: str = "/workspace"
    max_turns: int = 60
    max_idle_turns: int = 3
    exec_timeout_sec: int = 600
    output_chars: int = 8000
    submit_token: str = SUBMIT_TOKEN
    native_tools: bool = False


@dataclass
class ExecOutcome:
    stdout: str | None
    stderr: str | None
    return_code: int


@dataclass
class LoopResult:
    stop: str
    turns: int
    n_input_tokens: int
    n_output_tokens: int
    messages: list[dict] = field(default_factory=list)


class AgentLoop:
    """The text-protocol loop, independent of Harbor.

    ``chat(messages) -> response`` must return the ``/v1/chat/completions`` JSON
    (with its ``k2_interp`` block). ``execute(command) -> ExecOutcome`` runs a
    shell command in the task environment.
    """

    def __init__(
        self,
        chat: Callable[[list[dict]], dict],
        execute: Callable[[str], Awaitable[ExecOutcome]],
        trace_dir: Path,
        settings: LoopSettings | None = None,
    ):
        self.chat = chat
        self.execute = execute
        self.trace_dir = Path(trace_dir)
        self.settings = settings or LoopSettings()
        self.frozen = FrozenTrajectory(self.trace_dir / "frozen.json")

    def system_prompt(self) -> str:
        s = self.settings
        template = NATIVE_SYSTEM_PROMPT if s.native_tools else SYSTEM_PROMPT
        return template.format(
            workdir=s.workdir, output_chars=s.output_chars, submit=s.submit_token
        )

    async def run(self, instruction: str) -> LoopResult:
        s = self.settings
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        system = self.system_prompt()
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": instruction},
        ]
        n_input = n_output = 0
        idle = 0
        stop = "max_turns"
        turns_done = 0
        with (self.trace_dir / "trajectory.jsonl").open("a") as log:
            log.write(json.dumps({"turn": 0, "role": "system", "content": system}) + "\n")
            log.write(json.dumps({"turn": 0, "role": "user", "content": instruction}) + "\n")
            for turn in range(1, s.max_turns + 1):
                started = time.time()
                response = self.chat(messages)
                if inspect.isawaitable(response):
                    response = await response
                block = response["k2_interp"]
                message = response["choices"][0]["message"]
                usage = response.get("usage", {})
                n_input += usage.get("prompt_tokens", 0)
                n_output += usage.get("completion_tokens", 0)
                self.frozen.add(turn, block)
                turns_done = turn
                content = message.get("content", "") or ""
                native_calls = native_shell_calls(message) if s.native_tools else None
                command = extract_command(content) if native_calls is None else None
                submitted = is_submit(content, s.submit_token)
                commands = [c.get("command") for c in native_calls or [] if c.get("command")]
                record = {
                    "turn": turn,
                    "role": "assistant",
                    "content": content,
                    "reasoning": message.get("reasoning_content", ""),
                    "tool_call": None
                    if submitted
                    else (command or (commands[0] if commands else None)),
                    "tool_calls": None if submitted else native_calls,
                    "submitted": submitted,
                    "finish_reason": block["finish_reason"],
                    "usage": usage,
                    "run_id": block["run_id"],
                    "started_at": started,
                    "finished_at": time.time(),
                }
                # Keep the assistant turn exactly as the server rendered it; K2's
                # template requires the reasoning field on every history turn.
                messages.append(message)
                if submitted:
                    log.write(json.dumps(record) + "\n")
                    stop = "submitted"
                    break
                if native_calls is None and command is None:
                    idle += 1
                    log.write(json.dumps(record) + "\n")
                    if idle >= s.max_idle_turns:
                        stop = "idle"
                        break
                    nudge = (
                        "No fenced bash block was found. Put exactly one ```bash block in "
                        f"your reply to act, or write {s.submit_token} on its own line to finish."
                    )
                    messages.append({"role": "user", "content": nudge})
                    log.write(json.dumps({"turn": turn, "role": "user", "content": nudge}) + "\n")
                    continue
                idle = 0 if native_calls is None or commands else idle + 1
                if native_calls is not None:
                    results = []
                    for call in native_calls:
                        if error := call.get("error"):
                            result = ExecOutcome("", error, 2)
                        else:
                            result = await self.execute(call["command"])
                        out = (result.stdout or "") + (
                            "\n[stderr]\n" + result.stderr if result.stderr else ""
                        )
                        observation = (
                            f"[exit {result.return_code}]\n{truncate(out, s.output_chars)}"
                        )
                        results.append(
                            {
                                "id": call.get("id"),
                                "name": call.get("name"),
                                "command": call.get("command"),
                                "error": call.get("error"),
                                "return_code": result.return_code,
                                "stdout_chars": len(result.stdout or ""),
                                "stderr_chars": len(result.stderr or ""),
                                "observation": observation,
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.get("id") or f"invalid-{turn}",
                                "name": call.get("name") or "exec",
                                "content": observation,
                            }
                        )
                    record["tool_results"] = results
                    if len(results) == 1:
                        record["tool_result"] = results[0]
                    log.write(json.dumps(record) + "\n")
                    log.write(
                        json.dumps(
                            {
                                "turn": turn,
                                "role": "tool",
                                "results": results,
                            }
                        )
                        + "\n"
                    )
                    if not commands and idle >= s.max_idle_turns:
                        stop = "idle"
                        break
                    continue
                result = await self.execute(command)
                out = (result.stdout or "") + (
                    "\n[stderr]\n" + result.stderr if result.stderr else ""
                )
                observation = f"[exit {result.return_code}]\n{truncate(out, s.output_chars)}"
                record["tool_result"] = {
                    "return_code": result.return_code,
                    "stdout_chars": len(result.stdout or ""),
                    "stderr_chars": len(result.stderr or ""),
                }
                log.write(json.dumps(record) + "\n")
                messages.append({"role": "user", "content": observation})
                log.write(json.dumps({"turn": turn, "role": "user", "content": observation}) + "\n")
            log.write(json.dumps({"turn": -1, "role": "adapter", "stop": stop}) + "\n")
        return LoopResult(stop, turns_done, n_input, n_output, messages)


def chat_payload(
    messages: list[dict],
    *,
    checkpoint: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    max_context: int,
    reasoning_effort: str,
    capture_router: bool,
    backend: str = "reference",
) -> dict[str, Any]:
    if backend not in ("reference", "vllm"):
        raise ValueError("backend must be reference or vllm")
    if backend == "vllm" and capture_router:
        raise ValueError("Live router capture is only available on the reference runtime")
    payload: dict[str, Any] = {
        "model": checkpoint,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if backend == "reference":
        payload["max_context"] = max_context
    else:
        payload.update(return_token_ids=True, logprobs=True, top_logprobs=0)
        payload["tools"] = [EXEC_TOOL]
    if capture_router:
        from .schema import ROUTER_SUMMARY_FIELDS

        payload["capture"] = {
            "router": True,
            "router_fields": list(ROUTER_SUMMARY_FIELDS),
            "layers": [],
            "sites": [],
        }
    return payload


def _options_model():
    from typing import Annotated

    from harbor.agents.options import AgentOptions, Env
    from pydantic import Field

    class K2AgentOptions(AgentOptions):
        endpoint: Annotated[
            str,
            Env("K2_INTERP_ENDPOINT", fallback="K2_INTERP_ENDPOINT"),
            Field(description="Base URL of the deployed checkpoint, e.g. https://...modal.run"),
        ]
        checkpoint: str = Field(default="sft_3_1500", description="Registry checkpoint tag")
        token_id: Annotated[
            str | None,
            Env("MODAL_PROXY_TOKEN_ID", fallback="MODAL_PROXY_TOKEN_ID"),
            Field(default=None, description="Modal proxy-auth token id (Modal-Key header)"),
        ]
        token_secret: Annotated[
            str | None,
            Env("MODAL_PROXY_TOKEN_SECRET", fallback="MODAL_PROXY_TOKEN_SECRET"),
            Field(default=None, description="Modal proxy-auth token secret (Modal-Secret header)"),
        ]
        max_turns: int = Field(default=60, ge=1)
        max_idle_turns: int = Field(default=3, ge=1)
        max_tokens: int = Field(default=8192, ge=1, le=8192)
        max_context: int = Field(default=524288, ge=2, le=524288)
        # IFM's recommended sampling. Greedy decoding produces repetition loops
        # that look exactly like impasse, so it is not the default here.
        temperature: float = Field(default=1.0, ge=0, le=5)
        top_p: float = Field(default=0.95, gt=0, le=1)
        seed: int = Field(default=7, ge=0)
        reasoning_effort: str = Field(default="high")
        exec_timeout_sec: int = Field(default=600, ge=1)
        output_chars: int = Field(default=8000, ge=256)
        request_timeout_sec: int = Field(default=3600, ge=1)
        workdir: str = Field(default="/workspace")
        submit_token: str = Field(default=SUBMIT_TOKEN)
        capture_router: bool = Field(
            default=False,
            description="Capture summary routing fields live on every turn (adds trace cost)",
        )
        backend: str = Field(
            default="reference",
            pattern="^(reference|vllm)$",
            description="Reference capture runtime or batched vLLM rollout server",
        )

    return K2AgentOptions


def _agent_class():
    from harbor.agents.base import BaseAgent
    from harbor.agents.capabilities import AgentCapabilities
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

    class K2Agent(BaseAgent):
        """Harbor wrapper around :class:`AgentLoop` for one deployed checkpoint."""

        capabilities = AgentCapabilities()
        options_model = _options_model()

        @staticmethod
        def name() -> str:
            return "k2-interp"

        def version(self) -> str:
            return ADAPTER_VERSION

        async def setup(self, environment: BaseEnvironment) -> None:
            await environment.exec(f"mkdir -p {self.options.workdir}")

        def _headers(self) -> dict:
            o = self.options
            if not (o.token_id and o.token_secret):
                raise ValueError(
                    "Modal proxy credentials missing: set MODAL_PROXY_TOKEN_ID and "
                    "MODAL_PROXY_TOKEN_SECRET (or --ak token_id= --ak token_secret=)"
                )
            return {"Modal-Key": o.token_id, "Modal-Secret": o.token_secret}

        def _chat(self, messages: list[dict]) -> dict:
            o = self.options
            payload = chat_payload(
                messages,
                checkpoint=o.checkpoint,
                max_tokens=o.max_tokens,
                temperature=o.temperature,
                top_p=o.top_p,
                seed=o.seed,
                max_context=o.max_context,
                reasoning_effort=o.reasoning_effort,
                capture_router=o.capture_router,
                backend=o.backend,
            )
            url = o.endpoint.rstrip("/") + "/v1/chat/completions"
            try:
                response = post_json(url, payload, self._headers(), o.request_timeout_sec)
                if o.backend == "vllm":
                    return normalize_vllm_response(response, o.checkpoint)
                return response
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:2000]
                raise RuntimeError(f"k2-interp chat failed: HTTP {exc.code}: {detail}") from exc

        async def run(
            self, instruction: str, environment: BaseEnvironment, context: AgentContext
        ) -> None:
            o = self.options
            trace_dir = self.logs_dir / TRACE_DIR
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "adapter.json").write_text(
                json.dumps(
                    {
                        "adapter_version": ADAPTER_VERSION,
                        "endpoint": o.endpoint,
                        "checkpoint": o.checkpoint,
                        "sampling": {
                            "temperature": o.temperature,
                            "top_p": o.top_p,
                            "seed": o.seed,
                            "max_tokens": o.max_tokens,
                            "max_context": o.max_context,
                            "reasoning_effort": o.reasoning_effort,
                        },
                        "limits": {
                            "max_turns": o.max_turns,
                            "max_idle_turns": o.max_idle_turns,
                            "exec_timeout_sec": o.exec_timeout_sec,
                            "output_chars": o.output_chars,
                        },
                        "submit_token": o.submit_token,
                        "capture_router": o.capture_router,
                        "backend": o.backend,
                        "session_id": self.session_id,
                        "context_id": str(self.context_id) if self.context_id else None,
                    },
                    indent=2,
                )
            )

            async def execute(command: str) -> ExecOutcome:
                result = await environment.exec(
                    command, cwd=o.workdir, timeout_sec=o.exec_timeout_sec
                )
                return ExecOutcome(result.stdout, result.stderr, result.return_code)

            loop = AgentLoop(
                self._chat,
                execute,
                trace_dir,
                LoopSettings(
                    workdir=o.workdir,
                    max_turns=o.max_turns,
                    max_idle_turns=o.max_idle_turns,
                    exec_timeout_sec=o.exec_timeout_sec,
                    output_chars=o.output_chars,
                    submit_token=o.submit_token,
                    native_tools=o.backend == "vllm",
                ),
            )
            outcome = await loop.run(instruction)
            context.n_input_tokens = outcome.n_input_tokens
            context.n_output_tokens = outcome.n_output_tokens
            context.rollout_details = [loop.frozen.rollout_detail()]
            context.metadata = {
                "k2_interp": {
                    "checkpoint": o.checkpoint,
                    "turns": outcome.turns,
                    "stop": outcome.stop,
                    "trace_dir": str(trace_dir),
                }
            }

    return K2Agent


def __getattr__(name: str):
    # Lazy so `k2_interp.harbor` imports without harbor installed; Harbor resolves
    # `k2_interp.harbor:K2Agent` through this hook.
    if name == "K2Agent":
        return _agent_class()
    if name == "K2AgentOptions":
        return _options_model()
    raise AttributeError(name)
