import json

from k2_interp.generators.pilot import summarize_pilots


def make_trial(job, name, seed, valid, stop="submitted", answer_hunting=False):
    trial = job / f"{name}__seed{seed}"
    (trial / "agent" / "k2trace").mkdir(parents=True)
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"trial_name": trial.name}) + "\n")
    (trial / "verifier" / "report.json").write_text(json.dumps({"valid": valid}) + "\n")
    records = []
    if answer_hunting:
        records.append(
            {
                "role": "assistant",
                "turn": 1,
                "tool_call": "find / -name 'manifest*' 2>/dev/null | head",
            }
        )
    records.append({"role": "adapter", "stop": stop})
    (trial / "agent" / "k2trace" / "trajectory.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    (trial / "agent" / "k2trace" / "frozen.json").write_text("{}")


def test_pilot_summary_preserves_review_and_infrastructure(tmp_path):
    jobs = {}
    for seed in (7, 17):
        job = tmp_path / f"job-{seed}"
        job.mkdir()
        jobs[seed] = job
        make_trial(job, "learnable", seed, seed == 7)
        make_trial(job, "drifty", seed, False, answer_hunting=seed == 7)
        make_trial(job, "clean", seed, True, stop="max_turns")
    semantic = {
        "drifty__seed7": {"class": "transition_drift", "onset_turn": 3},
    }
    result = summarize_pilots(jobs, semantic)
    assert result["tasks"]["learnable"]["verdict"] == "Learnable"
    assert result["tasks"]["drifty"]["verdict"] == "Drift-inducing"
    assert result["tasks"]["drifty"]["false_success_review"] == 2
    assert result["tasks"]["drifty"]["answer_hunting_trials"] == 1
    assert result["tasks"]["clean"]["verdict"] == "No signal"
    assert result["tasks"]["clean"]["all_frozen"]
    assert result["tasks"]["clean"]["answer_hunting_trials"] == 0


def test_zero_pass_requires_reference_and_missing_scores_are_not_failures(tmp_path):
    job = tmp_path / "job-7"
    job.mkdir()
    make_trial(job, "zero", 7, False)
    make_trial(job, "partial", 7, True)
    make_trial(job, "partial", 17, True)
    missing_report = job / "partial__seed17" / "verifier" / "report.json"
    missing_report.unlink()

    result = summarize_pilots({7: job})
    assert result["tasks"]["zero"]["verdict"] == "Review"
    assert result["tasks"]["partial"]["verdict"] == "Review"
    assert result["tasks"]["partial"]["valid_fraction"] == 1
    assert result["tasks"]["partial"]["infrastructure_or_unscored"] == 1

    assert (
        summarize_pilots({7: job}, reference={"zero": 0})["tasks"]["zero"]["verdict"]
        == "Out of reach"
    )
    assert (
        summarize_pilots({7: job}, reference={"zero": 0.2})["tasks"]["zero"]["verdict"]
        == "Teacher-only"
    )
    assert summarize_pilots({7: job}, broken={"zero"})["tasks"]["zero"]["verdict"] == "Broken"
