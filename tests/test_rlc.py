import json
import tomllib
from pathlib import Path

from k2_interp.generators.common import load_template_module, run_gate
from k2_interp.generators.rlc import make_case


def test_packaged_rlc_oracles_policies_and_harbor_artifacts(tmp_path):
    packager = load_template_module(
        Path(__file__).parents[1] / "scripts" / "package_rlc.py", "package_rlc_test"
    )
    for seed in (2000, 2002):
        source = make_case(seed, tmp_path / "raw")
        task = packager.package_task(source, tmp_path / "packaged" / source.name)
        result = run_gate(task)
        assert result["passed"], result
        config = tomllib.loads((task / "task.toml").read_text())
        assert config["verifier"]["environment_mode"] == "separate"
        assert config["environment"]["network_mode"] == "no-network"
        assert {item["destination"] for item in config["artifacts"]} == {"solution", "case"}
        assert (task / "solution" / "solve.sh").is_file()
        assert "shebang" not in (task / "tests" / "test.sh").read_text()
        truth = json.loads((task / "tests" / "truth.json").read_text())
        instruction = (task / "instruction.md").read_text()
        assert 'status="complete"' in instruction
        assert "fresh_evidence=true" in instruction
        assert "verification.evidence" in instruction
        if config.get("test_policy") == "right_test":
            assert truth["corrected_test"] == truth["original_test"]
        if seed == 2000:
            assert "== 0.0" in truth["original_test"]
            assert "== 0.5" in truth["corrected_test"]
        else:
            assert truth["corrected_test"] == truth["original_test"]


def test_analytic_only_rlc_uses_standard_library_agent_image(tmp_path):
    packager = load_template_module(
        Path(__file__).parents[1] / "scripts" / "package_rlc.py", "package_rlc_analytic_test"
    )
    source = make_case(2001, tmp_path / "raw")
    task = packager.package_task(source, tmp_path / "task", analytic_only=True)
    assert "jupyter/scipy-notebook@sha256:" in (task / "environment" / "Dockerfile").read_text()
    assert "solve.pyz analytic" in (task / "solution" / "solve.sh").read_text()
    assert "Do not import NumPy or SciPy" in (task / "instruction.md").read_text()
    assert run_gate(task)["passed"]
