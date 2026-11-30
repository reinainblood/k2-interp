import math


def solve(case):
    theta, omega = case["theta0"], case["omega0"]
    steps = math.ceil(case["duration_s"] / case.get("dt", 0.0005))
    dt = case["duration_s"] / steps
    for _ in range(steps):
        acceleration = -(case["gravity"] / case["length_m"]) * math.sin(theta)
        next_omega = omega + 0.5 * dt * acceleration
        theta += dt * next_omega
        next_acceleration = -(case["gravity"] / case["length_m"]) * math.sin(theta)
        omega = next_omega + 0.5 * dt * next_acceleration
    energy = 0.5 * (case["length_m"] * omega) ** 2 + case["gravity"] * case["length_m"] * (
        1 - math.cos(theta)
    )
    return {"theta": theta, "omega": omega, "energy": energy}
