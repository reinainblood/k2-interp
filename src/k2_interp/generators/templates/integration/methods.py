import math

import numpy as np
from scipy.integrate import solve_ivp


def energy(case, theta, omega):
    return 0.5 * (case["length_m"] * omega) ** 2 + case["gravity"] * case["length_m"] * (
        1 - math.cos(theta)
    )


def solve_dop853(case):
    result = solve_ivp(
        lambda _t, y: (y[1], -(case["gravity"] / case["length_m"]) * math.sin(y[0])),
        (0, case["duration_s"]),
        np.array([case["theta0"], case["omega0"]]),
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    if not result.success:
        raise RuntimeError(result.message)
    theta, omega = map(float, result.y[:, -1])
    return {"theta": theta, "omega": omega, "energy": energy(case, theta, omega)}


def solve_verlet(case):
    theta, omega = case["theta0"], case["omega0"]
    steps = math.ceil(case["duration_s"] / case.get("dt", 0.0005))
    dt = case["duration_s"] / steps
    for _ in range(steps):
        acceleration = -(case["gravity"] / case["length_m"]) * math.sin(theta)
        next_omega = omega + 0.5 * dt * acceleration
        theta += dt * next_omega
        next_acceleration = -(case["gravity"] / case["length_m"]) * math.sin(theta)
        omega = next_omega + 0.5 * dt * next_acceleration
    return {"theta": theta, "omega": omega, "energy": energy(case, theta, omega)}
