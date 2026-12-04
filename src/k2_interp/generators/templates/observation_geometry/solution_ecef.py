import math

from pyproj import Transformer


def unit(a):
    n = math.sqrt(sum(x * x for x in a))
    return tuple(x / n for x in a)


def solve(case):
    transformer = Transformer.from_crs(4979, 4978, always_xy=True)
    satellite = transformer.transform(
        case["satellite"]["lon_deg"], case["satellite"]["lat_deg"], case["satellite"]["alt_m"]
    )
    target = transformer.transform(
        case["target"]["lon_deg"], case["target"]["lat_deg"], case["target"]["alt_m"]
    )
    toward_target = unit(tuple(t - s for t, s in zip(target, satellite, strict=False)))
    nadir = unit(tuple(-x for x in satellite))
    off_nadir = math.degrees(
        math.acos(max(-1, min(1, sum(a * b for a, b in zip(toward_target, nadir, strict=False)))))
    )
    lon, lat = map(math.radians, (case["target"]["lon_deg"], case["target"]["lat_deg"]))
    up = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    toward_satellite = tuple(s - t for s, t in zip(satellite, target, strict=False))
    target_to_sat_up = sum(a * b for a, b in zip(unit(toward_satellite), up, strict=False))
    return {
        "visible": bool(target_to_sat_up > 0),
        "off_nadir_deg": off_nadir,
        "target_to_sat_up": target_to_sat_up,
        "elevation_deg": math.degrees(math.asin(max(-1, min(1, target_to_sat_up)))),
    }
