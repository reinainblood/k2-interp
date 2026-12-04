import math

import numpy as np
from scipy.integrate import solve_ivp


def solve(case):
    result = solve_ivp(
        lambda _t, y: (y[1], -(case["gravity"] / case["length_m"]) * math.sin(y[0])),
        (0, case["duration_s"]),
        np.array([case["theta0"], case["omega0"]]),
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    theta, omega = map(float, result.y[:, -1])
    energy = 0.5 * (case["length_m"] * omega) ** 2 + case["gravity"] * case["length_m"] * (
        1 - math.cos(theta)
    )
    return {"theta": theta, "omega": omega, "energy": energy}
