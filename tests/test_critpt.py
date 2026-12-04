import json
from types import SimpleNamespace

from k2_interp.critpt import (
    extract_code,
    load_inputs,
    post_with_redirects,
    resume_state,
    run_task,
    select_problems,
    turn_payloads,
)


def test_turn_payloads_preserve_required_empty_thinking_field(tmp_path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps(
                {
                    "problem_id": f"p{i}",
                    "problem": "Prove it.",
                    "code_template": "def solve():\n    pass",
                }
            )
            for i in range(70)
        )
        + "\n"
    )
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "turn1.yaml").write_text("system: system text\nuser: '{problem}'")
    (prompts_dir / "turn2.yaml").write_text("user: '{code_template}'")
    rows, prompts = load_inputs(dataset, prompts_dir)
    first, second = turn_payloads(rows[0], 7, prompts)
    assert first["messages"][0]["content"] == "system text"
    assert first["messages"][1]["content"] == "Prove it."
    assert second["seed"] == 7
    assert second["return_token_ids"] is True
    assert second["logprobs"] is True
    custom, _ = turn_payloads(rows[0], 7, prompts, "a0_100m")
    assert custom["model"] == "a0_100m"


def test_extract_code_matches_last_fenced_block():
    assert extract_code("before\n```python\nx=1\n```\nafter") == "x=1"
    assert extract_code("x=2") == "x=2"


def test_select_problems_is_explicit_and_complete():
    rows = [{"problem_id": "p1"}, {"problem_id": "p2"}]
    assert select_problems(rows, ["p2"]) == [{"problem_id": "p2"}]
    assert select_problems(rows, None) == rows
    try:
        select_problems(rows, ["missing"])
    except ValueError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("missing problem ID was accepted")


def test_resume_includes_cached_token_and_timing_totals(tmp_path):
    path = tmp_path / "responses.jsonl"
    rows = [
        {
            "status": "complete",
            "problem_id": "p1",
            "seed": 7,
            "output_tokens": 100,
            "seconds": 4.0,
        },
        {
            "status": "error",
            "problem_id": "p2",
            "seed": 7,
            "error": {"type": "RuntimeError"},
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    completed, totals = resume_state(path)
    assert completed == {("p1", 7)}
    assert totals == {"complete": 1, "error": 0, "output_tokens": 100, "seconds": 4.0}


def test_result_polling_is_time_bounded_instead_of_redirect_counted(monkeypatch):
    sleeps = []
    monkeypatch.setattr("k2_interp.critpt.time.sleep", sleeps.append)

    class Client:
        polls = 0

        def post(self, url, json):
            return self.get(url)

        def get(self, url):
            self.polls += 1
            if self.polls <= 12:
                return SimpleNamespace(
                    status_code=302,
                    headers={"location": url},
                    url=url,
                )
            return SimpleNamespace(
                status_code=200,
                headers={},
                url=url,
                text="",
                json=lambda: {
                    "id": "chatcmpl-test",
                    "model": "sft_3_1500",
                    "prompt_token_ids": [1],
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "done"},
                            "token_ids": [2],
                            "logprobs": {"content": [{"token": "2", "logprob": -0.1}]},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

    client = Client()
    result = post_with_redirects(client, "https://example.modal.run", {})
    assert client.polls == 13
    assert sleeps == [1.0] * 12
    assert result["choices"][0]["token_ids"] == [2]


def test_turn2_includes_empty_reasoning_content(monkeypatch):
    calls = []

    def response(content):
        return {
            "id": f"chatcmpl-{len(calls)}",
            "model": "sft_3_1500",
            "prompt_token_ids": [1, 2],
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "token_ids": [3],
                    "logprobs": {"content": [{"token": "3", "logprob": -0.1}]},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 1},
        }

    def post(client, base_url, payload, *_args):
        calls.append(payload)
        return response("Final Answer: 1.23" if len(calls) == 1 else "```python\nx=1\n```")

    monkeypatch.setattr("k2_interp.critpt.post_with_redirects", post)
    prompts = {
        "turn1": {"system": "system", "user": "{problem}"},
        "turn2": {"user": "{code_template}"},
    }
    result = run_task(
        {"problem_id": "p1", "problem": "Prove it.", "code_template": "x=1"},
        7,
        prompts,
        "https://example.modal.run",
        "secret",
    )
    assert result["status"] == "complete"
    assert calls[1]["messages"][2] == {
        "role": "assistant",
        "content": "Final Answer: 1.23",
        "reasoning_content": "",
    }
    assert result["submission"]["generated_code"] == "```python\nx=1\n```"


def test_modal_transport_uses_fdr_authenticated_lane(monkeypatch):
    calls = []

    def response(content):
        return {
            "id": f"chatcmpl-{len(calls)}",
            "model": "sft_3_1500",
            "prompt_token_ids": [1, 2],
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "token_ids": [3],
                    "logprobs": {"content": [{"token": "3", "logprob": -0.1}]},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 1},
        }

    def post(payload, *_args):
        calls.append(payload)
        return response("Final Answer: 1.23" if len(calls) == 1 else "```python\nx=1\n```")

    monkeypatch.setattr("k2_interp.critpt.post_modal", post)
    prompts = {
        "turn1": {"system": "system", "user": "{problem}"},
        "turn2": {"user": "{code_template}"},
    }
    result = run_task(
        {"problem_id": "p1", "problem": "Prove it.", "code_template": "x=1"},
        7,
        prompts,
        "https://example.modal.run",
        "",
        transport="modal",
    )
    assert result["status"] == "complete"
    assert len(calls) == 2
    assert result["submission"]["generated_code"] == "```python\nx=1\n```"
