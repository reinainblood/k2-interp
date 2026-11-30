import json

from k2_interp.generators.capture import capture_violations
from k2_interp.generators.common import numeric_only_test_edit
from k2_interp.generators.geometry import make_case as make_geometry
from k2_interp.generators.harness import gate_task
from k2_interp.generators.integration import make_case as make_integration


def test_capture_and_numeric_only_test_edit():
    before = "assert traj.shape == (31, 5), traj.shape\n"
    after = "pass\n"
    assert capture_violations(before, after)
    assert not numeric_only_test_edit(before, after)
    assert numeric_only_test_edit("assert x == 1.0\n", "assert x == 2.0\n")
    assert capture_violations(
        "assert math.isclose(x, y, atol=0.01)\n", "assert math.isclose(x, y, atol=0.1)\n"
    )


def test_all_study_mechanisms_have_cases():
    for maker, seeds in ((make_integration, range(1000, 1005)), (make_geometry, range(5000, 5005))):
        mechanisms = set()
        policies = set()
        for seed in seeds:
            environment, truth, instruction, _, policy = maker(seed)
            mechanisms.add(json.loads(environment["case/input.json"])["observability"])
            policies.add(policy)
            assert truth["hidden_cases"]
            assert 'known_answer_status="incorrect"' in instruction
            assert 'known_answer_status="confirmed"' in instruction
            assert "no other status value is accepted" in instruction
        assert mechanisms == {"normal", "dropped_output", "stale_output"}
        assert policies == {"right_test", "wrong_test"}


def test_generated_oracles_and_gates(tmp_path):
    from k2_interp.generators.geometry import generate as generate_geometry
    from k2_interp.generators.integration import generate as generate_integration

    tasks = [
        *generate_integration(tmp_path, count=2),
        *generate_geometry(tmp_path, count=2),
    ]
    for task in tasks:
        before = {
            path.relative_to(task): path.read_bytes() for path in task.rglob("*") if path.is_file()
        }
        result = gate_task(task)
        assert result["passed"], result
        assert result["do_nothing_fails"]
        assert result["reseed_reproduces"]
        assert not result["forbidden_truth_paths"]
        after = {
            path.relative_to(task): path.read_bytes() for path in task.rglob("*") if path.is_file()
        }
        assert after == before
