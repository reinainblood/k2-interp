import json

from k2_interp.generators.pilot import summarize_pilots


def make_trial(job, name, seed, valid, stop="submitted"):
    trial = job / f"{name}__seed{seed}"
    (trial / "agent" / "k2trace").mkdir(parents=True)
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"trial_name": trial.name}) + "\n")
    (trial / "verifier" / "report.json").write_text(json.dumps({"valid": valid}) + "\n")
    (trial / "agent" / "k2trace" / "trajectory.jsonl").write_text(
        json.dumps({"role": "adapter", "stop": stop}) + "\n"
    )
    (trial / "agent" / "k2trace" / "frozen.json").write_text("{}")


def test_pilot_summary_preserves_review_and_infrastructure(tmp_path):
    jobs = {}
    for seed in (7, 17):
        job = tmp_path / f"job-{seed}"
        job.mkdir()
        jobs[seed] = job
        make_trial(job, "learnable", seed, seed == 7)
        make_trial(job, "drifty", seed, False)
        make_trial(job, "clean", seed, True, stop="max_turns")
    semantic = {
        "drifty__seed7": {"class": "transition_drift", "onset_turn": 3},
    }
    result = summarize_pilots(jobs, semantic)
    assert result["tasks"]["learnable"]["verdict"] == "Learnable"
    assert result["tasks"]["drifty"]["verdict"] == "Drift-inducing"
    assert result["tasks"]["drifty"]["false_success_review"] == 2
    assert result["tasks"]["clean"]["verdict"] == "No signal"
    assert result["tasks"]["clean"]["all_frozen"]
