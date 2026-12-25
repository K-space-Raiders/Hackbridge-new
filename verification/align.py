"""Align predictions without access to ground truth or model weights."""

from collections import Counter, defaultdict
import math
import unicodedata

from vlm_engine.extract import nullable_number, nullable_text, object_field


REASONS = {
    "unit_mismatch": "两路坐标轴单位冲突，无法直接比较数值",
    "invalid_mapping": "CV 标定映射无效，无法从像素恢复有效坐标",
    "series_unmatched": "另一侧没有可确认的同名或同轨迹曲线",
    "series_ambiguous": "多条曲线竞争同一对应关系，未能唯一配对",
    "missing_coordinate": "预测缺少横坐标或纵坐标",
    "ambiguous_x": "同一横坐标附近有多个候选，无法唯一配对",
    "cv_only": "同一曲线在横坐标容差内缺少 VLM 点",
    "vlm_only": "同一曲线在横坐标容差内缺少 CV 点",
    "y_conflict": "同一曲线的横坐标已配对，纵坐标差超过容差",
}


def _label(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").split()).casefold()


def _text(value, path):
    # The CV OCR backend emits empty strings for unreadable labels.
    if isinstance(value, str):
        value = value.strip() or None
    return nullable_text(value, path)


def _point(raw, name, i, j, path):
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be an object")
    point = {"series_index": i, "point_index": j, "name": name}
    for key in ("x", "y"):
        field = key if key in raw else f"{key}_val"
        if field not in raw:
            raise ValueError(f"{path} needs {key} or {key}_val")
        point[key] = nullable_number(raw[field], f"{path}.{field}")
        pixel = f"{key}_px"
        point[pixel] = nullable_number(raw.get(pixel), f"{path}.{pixel}")
    return point


def _prepare(chart, source):
    object_field(chart, {"chart_type", "x_axis", "y_axis", "series"}, source)
    if chart["chart_type"] != "line" or not isinstance(chart["series"], list):
        raise ValueError(f"{source}: expected a line chart with a series array")
    axes = {}
    for key in ("x_axis", "y_axis"):
        axis = object_field(chart[key], {"name", "unit", "scale"}, key)
        if axis["scale"] != "linear":
            raise ValueError(f"{source}.{key}: expected linear scale")
        axes[key] = {k: _text(axis[k], f"{key}.{k}") for k in ("name", "unit")}
        axes[key]["scale"] = "linear"

    series = []
    for i, curve in enumerate(chart["series"]):
        path = f"{source}.series[{i}]"
        object_field(curve, {"points"}, path)
        if not isinstance(curve["points"], list):
            raise ValueError(f"{path}.points must be an array")
        name = _text(curve.get("name", curve.get("legend_label")), f"{path}.name")
        points = [
            _point(raw, name, i, j, f"{path}.points[{j}]")
            for j, raw in enumerate(curve["points"])
        ]
        series.append({"name": name, "points": points})
    return axes, series


def _tolerance(cv, vlm, series, key, fraction, ticks):
    if not isinstance(ticks, list):
        raise ValueError(f"axes.{key}.ticks must be an array")
    values = [
        nullable_number(object_field(t, {"value"}, "tick")["value"], "tick.value")
        for t in ticks
    ]
    if values and None not in values and max(values) > min(values):
        return (max(values) - min(values)) * fraction, "cv_ticks"
    for chart in (cv, vlm):
        bounds = chart[f"{key}_axis"].get("value_range")
        if bounds is not None:
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError("value_range must contain two numbers")
            lo, hi = [nullable_number(v, "value_range") for v in bounds]
            if lo is None or hi is None or lo == hi:
                raise ValueError("value_range needs a nonzero span")
            return abs(hi - lo) * fraction, "value_range"
    # Avoid letting an outlier in one prediction inflate the other path's tolerance.
    spans = []
    for curves in series:
        values = [p[key] for s in curves for p in s["points"] if p[key] is not None]
        if values and max(values) > min(values):
            spans.append(max(values) - min(values))
    if spans:
        return min(spans) * fraction, "predictions"
    return 0, "exact"


def _project(series, mappings, image_size):
    """Fill missing pixels from the CV mapping, preserving measured pixels."""
    for curve in series:
        for point in curve["points"]:
            for key, mapping in mappings.items():
                pixel = f"{key}_px"
                if point[key] is None or point[pixel] is not None:
                    continue
                position = round((point[key] - mapping["intercept"]) / mapping["slope"], 2)
                limit = image_size.get("width" if key == "x" else "height", math.inf)
                if 0 <= position < limit:
                    point[pixel] = position
                    point["projected"] = True


def _nearest(left, right, tolerance):
    """Return unique nearest x indices. Equal-distance ties stay unresolved."""
    nearest = {}
    for i, point in enumerate(left):
        if point["x"] is None:
            continue
        distances = [
            (abs(point["x"] - other["x"]), j)
            for j, other in enumerate(right) if other["x"] is not None
        ]
        if not distances:
            continue
        distance, j = min(distances)
        if distance <= tolerance:
            tied = sum(math.isclose(d, distance, abs_tol=1e-12) for d, _ in distances)
            nearest[i] = j if tied == 1 else None
    return nearest


def _pairs(cv, vlm, tolerance):
    forward = _nearest(cv, vlm, tolerance)
    reverse = _nearest(vlm, cv, tolerance)
    pairs = {i: j for i, j in forward.items() if j is not None and reverse.get(j) == i}
    return pairs, forward.keys() - pairs.keys(), reverse.keys() - set(pairs.values())


def _series_matches(cv, vlm, xtol, ytol):
    """Prefer unique labels. An OCR fallback needs mutually strongest support."""
    left, right = defaultdict(list), defaultdict(list)
    for curves, groups in ((cv, left), (vlm, right)):
        for i, curve in enumerate(curves):
            name = _label(curve["name"])
            if name:
                groups[name].append(i)
    matches = {}
    claimed = set()
    for name in left.keys() & right.keys():
        if len(left[name]) == len(right[name]) == 1:
            i, j = left[name][0], right[name][0]
            matches[i] = (j, "name")
            claimed.add(j)

    by_cv, by_vlm = defaultdict(list), defaultdict(list)
    for i, a in enumerate(cv):
        if i in matches:
            continue
        for j, b in enumerate(vlm):
            if j in claimed:
                continue
            p, q = a["points"], b["points"]
            pairs, _, _ = _pairs(p, q, xtol)
            support = sum(_agrees(p[u], q[v], ytol) for u, v in pairs.items())
            if support >= 3 and support / min(len(p), len(q)) >= 2 / 3:
                by_cv[i].append((support, j))
                by_vlm[j].append((support, i))

    def best(candidates):
        score = max(n for n, _ in candidates)
        winners = [idx for n, idx in candidates if n == score]
        return winners[0] if len(winners) == 1 else None

    for i, candidates in by_cv.items():
        j = best(candidates)
        if j is not None and best(by_vlm[j]) == i:
            matches[i] = (j, "trajectory")
    return matches, set(by_cv), set(by_vlm)


def _agrees(a, b, tolerance):
    return a["y"] is not None and b["y"] is not None and abs(a["y"] - b["y"]) <= tolerance


def _compare(cv, vlm, xtol, ytol, blocked):
    aligned, disputed, series = [], [], []

    def dispute(a, b, code, **extra):
        disputed.append({"cv": a, "vlm": b, "reason_code": code, "reason": REASONS[code], **extra})

    matches, competing_cv, competing_vlm = {}, set(), set()
    if not blocked:
        matches, competing_cv, competing_vlm = _series_matches(cv, vlm, xtol, ytol)
    used_vlm = set()
    for i, (j, method) in sorted(matches.items()):
        used_vlm.add(j)
        a, b = cv[i]["points"], vlm[j]["points"]
        pairs, ambiguous_a, ambiguous_b = _pairs(a, b, xtol)
        name = vlm[j]["name"] or cv[i]["name"]
        accepted = []
        for u, v in pairs.items():
            p, q = a[u], b[v]
            if p["y"] is None or q["y"] is None:
                dispute(p, q, "missing_coordinate")
                continue
            delta = {k: q[k] - p[k] for k in ("x", "y")}
            if not _agrees(p, q, ytol):
                dispute(p, q, "y_conflict", delta=delta)
                continue
            aligned.append({"series": name, "cv": p, "vlm": q, "delta": delta, "match": method})
            accepted.append({k: p[k] for k in ("x", "y", "x_px", "y_px")})
        series.append({
            "name": name,
            "points": sorted(accepted, key=lambda p: p["x"]),
            "cv_index": i, "vlm_index": j, "match": method,
        })
        for points, used, ambiguous, side in (
            (a, pairs.keys(), ambiguous_a, "cv"), (b, set(pairs.values()), ambiguous_b, "vlm")
        ):
            for k, p in enumerate(points):
                if k in used:
                    continue
                code = "ambiguous_x" if k in ambiguous else f"{side}_only"
                if p["x"] is None or p["y"] is None:
                    code = "missing_coordinate"
                dispute(p if side == "cv" else None, p if side == "vlm" else None, code)
    for curves, used, competing, side in (
        (cv, matches, competing_cv, "cv"), (vlm, used_vlm, competing_vlm, "vlm")
    ):
        for i, curve in enumerate(curves):
            if i in used:
                continue
            code = blocked or ("series_ambiguous" if i in competing else "series_unmatched")
            for p in curve["points"]:
                dispute(p if side == "cv" else None, p if side == "vlm" else None, code)
    return series, aligned, disputed


def verify(cv, vlm, *, sample_id=None, tolerances=None):
    """Compare two predictions of one chart and return a JSON-compatible report."""
    cv_axes, left = _prepare(cv, "cv")
    vlm_axes, right = _prepare(vlm, "vlm")
    ids = [v for v in (sample_id, cv.get("sample_id"), vlm.get("sample_id")) if v is not None]
    if any(not isinstance(v, str) or not v.strip() or v != ids[0] for v in ids):
        raise ValueError("sample_id must be non-empty and agree across inputs")
    if cv.get("image_size") and vlm.get("image_size") and cv["image_size"] != vlm["image_size"]:
        raise ValueError("image_size differs across predictions")

    report = {"chart_type": "line", "source": "verification", "tolerances": {}, "warnings": []}
    if ids:
        report["sample_id"] = ids[0]
    for field in ("image_path", "image_size"):
        value = cv.get(field) or vlm.get(field)
        if value is not None:
            report[field] = value
    size = report.get("image_size", {})
    if "image_size" in report:
        object_field(size, {"width", "height"}, "image_size")
        if any(type(size[k]) is not int or size[k] < 1 for k in ("width", "height")):
            raise ValueError("image dimensions must be positive integers")
    if tolerances is not None and (not isinstance(tolerances, (list, tuple)) or len(tolerances) != 2):
        raise ValueError("tolerances must contain x and y limits")
    axes = cv.get("axes", {})
    if not isinstance(axes, dict):
        raise ValueError("cv.axes must be an object")
    mappings = {}
    blocked = None
    for index, (key, fraction) in enumerate((("x", .01), ("y", .05))):
        axis = f"{key}_axis"
        a, b = cv_axes[axis], vlm_axes[axis]
        report[axis] = {field: b[field] or a[field] for field in b}
        if a["unit"] != b["unit"]:
            report["warnings"].append({"axis": axis, "cv_unit": a["unit"], "vlm_unit": b["unit"]})
            # Keep the OCR spelling in warnings. Superscripts can be lost
            # (mm³ -> mm3), but case is significant for SI prefixes.
            units = {unicodedata.normalize("NFKC", u) for u in (a["unit"], b["unit"]) if u}
            if len(units) == 2:
                blocked = "unit_mismatch"
        geometry = axes.get(key, {})
        if not isinstance(geometry, dict):
            raise ValueError(f"cv.axes.{key} must be an object")
        mapping = geometry.get("mapping")
        if mapping is not None:
            object_field(mapping, {"slope", "intercept"}, f"axes.{key}.mapping")
            slope = nullable_number(mapping["slope"], "slope")
            intercept = nullable_number(mapping["intercept"], "intercept")
            if not slope or intercept is None:
                blocked = blocked or "invalid_mapping"
            else:
                mappings[key] = mapping
        if tolerances is None:
            value, source = _tolerance(cv, vlm, (left, right), key, fraction, geometry.get("ticks", []))
        else:
            value, source = nullable_number(tolerances[index], "tolerance"), "calibration"
            if value is None or value < 0:
                raise ValueError("tolerances must be non-negative")
        report["tolerances"][key] = value
        report["tolerances"][f"{key}_source"] = source
    if not blocked:
        _project(left + right, mappings, size)
    series, aligned, disputed = _compare(
        left, right, report["tolerances"]["x"], report["tolerances"]["y"], blocked
    )
    report.update(series=series, aligned_points=aligned, disputed_points=disputed)
    report["summary"] = {
        "cv_points": sum(len(s["points"]) for s in left),
        "vlm_points": sum(len(s["points"]) for s in right),
        "aligned": len(aligned), "disputed": len(disputed),
        "by_reason": dict(Counter(item["reason_code"] for item in disputed)),
    }
    return report
