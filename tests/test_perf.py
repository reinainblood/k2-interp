import json
import time

import pytest
import torch

from k2_interp.artifacts import SampleWriter, TraceWriter, iter_records
from k2_interp.hooks import NativeTrace
from k2_interp.runtime import Runtime
from k2_interp.schema import CaptureSpec, GenerationSpec, RunSpec, Sample


def test_progress_commit_throttling_always_commits_final(
    native_model, tokenizer, tmp_path, monkeypatch
):
    commits = []
    original = SampleWriter.checkpoint

    def counted(self, progress=None):
        commits.append(self.generation_progress["step"])
        return original(self, progress)

    monkeypatch.setattr(SampleWriter, "checkpoint", counted)
    runtime = Runtime(native_model, tokenizer, {"checkpoint": "test"}, tmp_path)
    receipt = runtime.run(
        RunSpec(
            run_id="throttled",
            checkpoint="test",
            samples=[Sample(id="s", input_ids=[4, 5, 6])],
            generation=GenerationSpec(max_new_tokens=3),
            capture=CaptureSpec(router=False, layers=[]),
            progress_every_tokens=100,
            progress_every_seconds=3600,
            max_seconds=30,
        )
    )
    assert len(commits) == 2 and commits[0] == 0
    attempt = tmp_path / "throttled" / receipt["samples"]["s"]["attempt"]
    progress = json.loads((attempt / "progress.json").read_text())["generation"]
    assert progress["output_ids"]
    assert progress["processed_tokens"] == len(progress["all_token_ids"])
    assert commits[-1] == progress["step"]

    commits.clear()
    every = runtime.run(
        RunSpec(
            run_id="every-forward",
            checkpoint="test",
            samples=[Sample(id="s", input_ids=[4, 5, 6])],
            generation=GenerationSpec(max_new_tokens=3),
            capture=CaptureSpec(router=False, layers=[]),
            progress_every_tokens=1,
            progress_every_seconds=3600,
            max_seconds=30,
        )
    )
    result_path = tmp_path / "every-forward" / every["samples"]["s"]["attempt"] / "result.json"
    output_ids = json.loads(result_path.read_text())["output_ids"]
    assert commits == list(range(len(output_ids) + 1))


def test_no_capture_registers_no_hooks_and_selective_capture_registers_one(native_model):
    ids = torch.tensor([[4, 5, 6]])
    expected = native_model(ids).logits
    with NativeTrace(native_model, CaptureSpec(router=False, layers=[])) as trace:
        assert trace.handles == []
        observed = native_model(ids).logits
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    with NativeTrace(
        native_model, CaptureSpec(router=False, layers=[1], sites=["resid_post"])
    ) as trace:
        assert len(trace.handles) == 1


def test_replay_preserves_prompt_boundary_and_chunks_for_capacity(
    native_model, tokenizer, tmp_path, monkeypatch
):
    calls = []
    original = native_model.__class__.forward

    def counted(self, *args, **kwargs):
        calls.append(args[0].shape[1] if args else kwargs["input_ids"].shape[1])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(native_model.__class__, "forward", counted)
    runtime = Runtime(native_model, tokenizer, {"checkpoint": "test"}, tmp_path)
    sample = Sample(id="s", input_ids=[4, 5, 6], continuation_ids=[7, 8])
    with NativeTrace(native_model, CaptureSpec(router=False)) as trace:
        result = runtime.execute(
            sample,
            GenerationSpec(),
            trace,
            100,
            time.monotonic() + 10,
        )
    assert calls == [3, 2]
    full = native_model(torch.tensor([[4, 5, 6, 7, 8]])).logits[0].log_softmax(-1)
    assert result["output_logprobs"] == pytest.approx(
        [float(full[2, 7]), float(full[3, 8])], abs=1e-5
    )

    calls.clear()
    with NativeTrace(native_model, CaptureSpec(router=False)) as trace:
        chunked = runtime.execute(
            sample,
            GenerationSpec(),
            trace,
            100,
            time.monotonic() + 10,
            replay_chunk_tokens=2,
        )
    assert calls == [2, 1, 2]
    assert chunked["output_logprobs"] == result["output_logprobs"]

    calls.clear()
    with NativeTrace(native_model, CaptureSpec(router=False)) as trace:
        harbor = runtime.execute(
            Sample(id="s", input_ids=[4, 5, 6, 7], continuation_ids=[8]),
            GenerationSpec(),
            trace,
            100,
            time.monotonic() + 10,
        )
    assert calls == [4, 1]
    assert harbor["output_logprobs"] == pytest.approx([float(full[3, 8])], abs=1e-5)


def test_replay_rejects_native_context_overflow_without_compaction(
    native_model, tokenizer, tmp_path, monkeypatch
):
    monkeypatch.setattr(native_model.config, "max_position_embeddings", 5)
    runtime = Runtime(native_model, tokenizer, {"checkpoint": "test"}, tmp_path)
    with NativeTrace(native_model, CaptureSpec(router=False)) as trace:
        at_limit = runtime.execute(
            Sample(id="s", input_ids=[4, 5, 6], continuation_ids=[7, 8]),
            GenerationSpec(),
            trace,
            100,
            time.monotonic() + 10,
        )
        assert len(at_limit["all_token_ids"]) == 5
        with pytest.raises(ValueError, match="context"):
            runtime.execute(
                Sample(id="s", input_ids=[4, 5, 6], continuation_ids=[7, 8, 9]),
                GenerationSpec(),
                trace,
                100,
                time.monotonic() + 10,
            )


def test_chunked_replay_preserves_windowed_capture_values(
    native_model, tokenizer, tmp_path, monkeypatch
):
    runtime = Runtime(native_model, tokenizer, {"checkpoint": "test"}, tmp_path)
    forward_lengths = []
    original = native_model.__class__.forward

    def counted(self, *args, **kwargs):
        forward_lengths.append(args[0].shape[1] if args else kwargs["input_ids"].shape[1])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(native_model.__class__, "forward", counted)

    def capture(run_id, replay_chunk_tokens):
        spec = RunSpec(
            run_id=run_id,
            checkpoint="test",
            samples=[Sample(id="s", input_ids=[4, 5, 6], continuation_ids=[7, 8])],
            capture=CaptureSpec(
                router=False,
                layers=[1],
                sites=["resid_post"],
                positions=[1, 3, 4],
                tensor_dtype="float32",
            ),
            replay_chunk_tokens=replay_chunk_tokens,
            max_seconds=30,
        )
        receipt = runtime.run(spec)
        attempt = receipt["samples"]["s"]["attempt"]
        result = json.loads((tmp_path / run_id / attempt / "result.json").read_text())
        values = {}
        phases = {}
        for _, metadata, tensors in iter_records(tmp_path / run_id):
            for position in metadata["positions"]:
                phases[position] = metadata["phase"]
            for key, tensor in tensors.items():
                if key == "positions":
                    continue
                for row, position in enumerate(metadata["positions"]):
                    values[(position, key)] = tensor[row]
        return result, values, phases

    full_result, full_values, full_phases = capture("default-replay", 100)
    assert forward_lengths == [3, 2]
    assert full_phases == {1: "prefill", 3: "teacher_forced", 4: "teacher_forced"}
    forward_lengths.clear()
    chunk_result, chunk_values, chunk_phases = capture("kv-chunks", 2)
    assert forward_lengths == [2, 1, 2]
    assert chunk_phases == full_phases
    assert chunk_result == full_result
    assert chunk_values.keys() == full_values.keys()
    assert set(position for position, _ in full_values) == {1, 3, 4}
    for key in full_values:
        # Different forward shapes can round BF16/FP32 kernels differently. The
        # scientific contract is exact context/position alignment with numerical
        # equivalence, not bitwise identity across unrelated kernel launches.
        torch.testing.assert_close(chunk_values[key], full_values[key], rtol=1e-5, atol=1e-6)


def test_optimized_hooks_and_throttling_preserve_every_capture_value(
    native_model, tokenizer, tmp_path
):
    runtime = Runtime(native_model, tokenizer, {"checkpoint": "test"}, tmp_path)

    def capture(run_id, legacy):
        spec = RunSpec(
            run_id=run_id,
            checkpoint="test",
            samples=[Sample(id="s", input_ids=[4, 5, 6], continuation_ids=[7, 8])],
            capture=CaptureSpec(
                router=True,
                layers=[1],
                sites=["resid_post", "moe_in"],
                tensor_dtype="float32",
            ),
            progress_every_tokens=1 if legacy else 1000,
            progress_every_seconds=3600,
            max_seconds=30,
        )
        writer = TraceWriter(tmp_path, spec.model_dump(), runtime.identity)
        sink = writer.sample("s", spec.capture.max_bytes)
        with NativeTrace(native_model, spec.capture, sink, _legacy_register_all=legacy) as trace:
            result = runtime.execute(
                spec.samples[0],
                spec.generation,
                trace,
                spec.max_context,
                time.monotonic() + spec.max_seconds,
                progress_every_tokens=spec.progress_every_tokens,
                progress_every_seconds=spec.progress_every_seconds,
            )
        sink.finish(result)
        records = [(meta, tensors) for _, meta, tensors in iter_records(tmp_path / run_id)]
        return result, records

    legacy_result, legacy_records = capture("legacy-hooks", True)
    optimized_result, optimized_records = capture("optimized-hooks", False)
    assert optimized_result == legacy_result
    assert len(optimized_records) == len(legacy_records)
    for (legacy_meta, legacy_tensors), (optimized_meta, optimized_tensors) in zip(
        legacy_records, optimized_records, strict=True
    ):
        assert optimized_meta == legacy_meta
        assert optimized_tensors.keys() == legacy_tensors.keys()
        for key in legacy_tensors:
            torch.testing.assert_close(optimized_tensors[key], legacy_tensors[key], rtol=0, atol=0)
