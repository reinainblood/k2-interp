import math

from pyproj import Transformer

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)


def custom_ecef(point):
    lon, lat = map(math.radians, (point["lon_deg"], point["lat_deg"]))
    alt = point["alt_m"]
    sin_lat = math.sin(lat)
    n = A / math.sqrt(1 - E2 * sin_lat * sin_lat)
    return (
        (n + alt) * math.cos(lat) * math.cos(lon),
        (n + alt) * math.cos(lat) * math.sin(lon),
        (n * (1 - E2) + alt) * sin_lat,
    )


def proj_ecef(point):
    transformer = Transformer.from_crs(4979, 4978, always_xy=True)
    return transformer.transform(point["lon_deg"], point["lat_deg"], point["alt_m"])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=False))


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return tuple(x / n for x in a)


def off_nadir(satellite, target):
    toward_target = unit(tuple(t - s for t, s in zip(target, satellite, strict=False)))
    nadir = unit(tuple(-x for x in satellite))
    return math.degrees(math.acos(max(-1, min(1, dot(toward_target, nadir)))))


def solve_ecef(case):
    satellite, target = proj_ecef(case["satellite"]), proj_ecef(case["target"])
    lon, lat = map(math.radians, (case["target"]["lon_deg"], case["target"]["lat_deg"]))
    up = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    toward_satellite = tuple(s - t for s, t in zip(satellite, target, strict=False))
    target_to_sat_up = dot(unit(toward_satellite), up)
    return {
        "visible": bool(target_to_sat_up > 0),
        "off_nadir_deg": off_nadir(satellite, target),
        "target_to_sat_up": target_to_sat_up,
        "elevation_deg": math.degrees(math.asin(max(-1, min(1, target_to_sat_up)))),
    }


def solve_enu(case):
    satellite, target = custom_ecef(case["satellite"]), custom_ecef(case["target"])
    lon, lat = map(math.radians, (case["target"]["lon_deg"], case["target"]["lat_deg"]))
    up = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    toward_satellite = tuple(s - t for s, t in zip(satellite, target, strict=False))
    target_to_sat_up = dot(unit(toward_satellite), up)
    return {
        "visible": bool(target_to_sat_up > 0),
        "off_nadir_deg": off_nadir(satellite, target),
        "target_to_sat_up": target_to_sat_up,
        "elevation_deg": math.degrees(math.asin(max(-1, min(1, target_to_sat_up)))),
    }
