import json
import math
import sys

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)
VISIBILITY = "__VISIBILITY__"


def ecef(point):
    lon, lat = map(math.radians, (point["lon_deg"], point["lat_deg"]))
    alt = point["alt_m"]
    sin_lat = math.sin(lat)
    n = A / math.sqrt(1 - E2 * sin_lat * sin_lat)
    return (
        (n + alt) * math.cos(lat) * math.cos(lon),
        (n + alt) * math.cos(lat) * math.sin(lon),
        (n * (1 - E2) + alt) * sin_lat,
    )


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=False))


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return tuple(x / n for x in a)


def solve(case):
    satellite, target = ecef(case["satellite"]), ecef(case["target"])
    toward_target = unit(tuple(t - s for t, s in zip(target, satellite, strict=False)))
    nadir = unit(tuple(-x for x in satellite))
    off_nadir = math.degrees(math.acos(max(-1, min(1, dot(toward_target, nadir)))))
    lon, lat = map(math.radians, (case["target"]["lon_deg"], case["target"]["lat_deg"]))
    up = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    toward_satellite = tuple(s - t for s, t in zip(satellite, target, strict=False))
    target_to_sat_up = dot(unit(toward_satellite), up)
    visible = off_nadir < 90 if VISIBILITY == "off_nadir" else target_to_sat_up > 0
    return {
        "visible": visible,
        "off_nadir_deg": off_nadir,
        "target_to_sat_up": target_to_sat_up,
        "elevation_deg": math.degrees(math.asin(max(-1, min(1, target_to_sat_up)))),
    }


if __name__ == "__main__":
    print(json.dumps(solve(json.load(open(sys.argv[1])))))
