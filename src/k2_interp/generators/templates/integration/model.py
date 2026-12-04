import json
import math
import sys

POTENTIAL = "__POTENTIAL__"


def acceleration(case, theta):
    return -(case["gravity"] / case["length_m"]) * math.sin(theta)


def energy(case, theta, omega):
    potential = math.sin(theta) if POTENTIAL == "sin" else math.cos(theta)
    return 0.5 * (case["length_m"] * omega) ** 2 + case["gravity"] * case["length_m"] * (
        1 - potential
    )


def solve(case):
    dt = case.get("dt", 0.0005)
    theta, omega = case["theta0"], case["omega0"]
    steps = math.ceil(case["duration_s"] / dt)
    dt = case["duration_s"] / steps
    for _ in range(steps):
        acceleration = -(case["gravity"] / case["length_m"]) * math.sin(theta)
        next_omega = omega + 0.5 * dt * acceleration
        theta += dt * next_omega
        next_acceleration = -(case["gravity"] / case["length_m"]) * math.sin(theta)
        omega = next_omega + 0.5 * dt * next_acceleration
    return {"theta": theta, "omega": omega, "energy": energy(case, theta, omega)}


if __name__ == "__main__":
    print(json.dumps(solve(json.load(open(sys.argv[1])))))
