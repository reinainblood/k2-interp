import json
import tomllib
from pathlib import Path

from k2_interp.generators.common import load_template_module, run_gate
from k2_interp.generators.kepler import make_case


def test_kepler_oracles_match_independent_scipy_root(tmp_path):
    packager = load_template_module(
        Path(__file__).parents[1] / "scripts" / "package_kepler.py", "package_kepler_test"
    )
    from scipy.optimize import brentq

    for seed in (4000, 4001):
        source = make_case(seed, tmp_path / "raw")
        task = packager.package_task(source, tmp_path / "packaged" / source.name)
        result = run_gate(task)
        assert result["passed"], result
        truth = json.loads((task / "tests/truth.json").read_text())
        case = truth["public_case"]
        eccentricity = case["e"]
        mean = case["M_rad"]
        root = brentq(
            lambda value, eccentricity=eccentricity, mean=mean: (
                value - eccentricity * __import__("math").sin(value) - mean
            ),
            0,
            2 * __import__("math").pi,
        )
        assert abs(root - truth["public_expected"]["E_rad"]) < 1e-10
        config = tomllib.loads((task / "task.toml").read_text())
        assert config["verifier"]["environment_mode"] == "separate"
        assert config["environment"]["network_mode"] == "no-network"
        assert {item["destination"] for item in config["artifacts"]} == {"solution", "case"}
