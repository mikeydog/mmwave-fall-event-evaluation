"""Read-only normalization of the public release's per-record action intervals.

The release uses two CSV layouts (five columns for most records and a six-
column VIA temporal export for one record).  This parser never infers windows
from label midpoints.  If an unrecognized layout is encountered it stops with
the header and a short row preview instead of guessing a time column.
"""
from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
import re
from typing import Any

from bathroom_protocol import ACTION_FALL, ACTION_GETUP, ACTION_LYING, ACTION_STANDING

CANONICAL_ACTIONS = {
    ACTION_FALL.casefold(): ACTION_FALL,
    ACTION_LYING.casefold(): ACTION_LYING,
    ACTION_GETUP.casefold(): ACTION_GETUP,
    ACTION_STANDING.casefold(): ACTION_STANDING,
}
RELEASE_LABEL_ALIASES = {
    "no perosn": "No person",  # spelling used by the public release
    "bend posture": "Bend posture",
}


def _canon_text(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x).strip()).casefold()


def canonical_action(x: Any) -> str:
    s = re.sub(r"\s+", " ", str(x).strip())
    key = s.casefold()
    return RELEASE_LABEL_ALIASES.get(key, CANONICAL_ACTIONS.get(key, s))


def _parse_struct(cell: str) -> Any:
    s = cell.strip()
    for fn in (ast.literal_eval, json.loads):
        try:
            return fn(s)
        except Exception:
            pass
    return None


def _all_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_all_strings(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_all_strings(v))
    return out


def _interval_from_coord(obj: Any, cell: str) -> tuple[float, float]:
    if isinstance(obj, dict):
        low = {str(k).casefold(): v for k, v in obj.items()}
        sk = next((k for k in low if k in {"start", "start_s", "onset", "begin"}), None)
        ek = next((k for k in low if k in {"end", "end_s", "stop", "finish"}), None)
        if sk is not None and ek is not None:
            a, b = float(low[sk]), float(low[ek])
            if math.isfinite(a) and math.isfinite(b) and 0 <= a < b:
                return a, b
    if isinstance(obj, (list, tuple)) and len(obj) == 2:
        try:
            a, b = float(obj[0]), float(obj[1])
            if math.isfinite(a) and math.isfinite(b) and 0 <= a < b:
                return a, b
        except Exception:
            pass
    m = re.search(
        r"['\"]?start['\"]?\s*[:=]\s*([-+0-9.eE]+).*?['\"]?end['\"]?\s*[:=]\s*([-+0-9.eE]+)",
        cell,
    )
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if 0 <= a < b:
            return a, b
    raise ValueError(f"cannot parse temporal_coordinates: {cell[:180]!r}")


def _via_action(row: list[str], attrs_obj: Any, coord_idx: int) -> str:
    # Headerless VIA exports in the public release store the action in the
    # final metadata mapping, e.g. {"1": "Sit down"}; the temporal_attributes
    # column is an empty list.  Accept either a labelled attribute object or
    # a one-value metadata mapping as the action source.
    for obj in (attrs_obj, _parse_struct(row[-1]) if row else None):
        if isinstance(obj, dict):
            action = _canonical_from_metadata(obj)
            if action:
                return action
    candidates = _all_strings(attrs_obj)
    for c in candidates:
        if _canon_text(c) in CANONICAL_ACTIONS:
            return CANONICAL_ACTIONS[_canon_text(c)]
    # Some exports put the action in another plain column.  Exact canonical
    # matching avoids mistaking "Fall down and get up" for a fall.
    for j, c in enumerate(row):
        if j == coord_idx:
            continue
        if _canon_text(c) in CANONICAL_ACTIONS:
            return CANONICAL_ACTIONS[_canon_text(c)]
    if len(candidates) == 1 and candidates[0].strip():
        return canonical_action(candidates[0])
    raise ValueError(f"cannot identify action from VIA row: {row[:6]!r}")


def _find_col(header: list[str], aliases: tuple[str, ...]) -> int | None:
    norm = [re.sub(r"[\s\-]+", "_", x.casefold()) for x in header]
    for a in aliases:
        if a in norm:
            return norm.index(a)
    return None


def _looks_like_official_metadata_row(row: list[str]) -> bool:
    """Official release rows carry VIA metadata after two numeric segment bounds."""
    if len(row) < 5:
        return False
    try:
        a, b = float(row[-3]), float(row[-2])
    except (TypeError, ValueError):
        return False
    return math.isfinite(a) and math.isfinite(b) and isinstance(_parse_struct(row[-1]), dict)


def _looks_like_headerless_via_temporal_row(row: list[str]) -> bool:
    """Headerless six-column VIA export used by one public-release record."""
    if len(row) != 6:
        return False
    coord = _parse_struct(row[3])
    attrs = _parse_struct(row[4])
    metadata = _parse_struct(row[5])
    if not (isinstance(coord, (list, tuple)) and len(coord) == 2):
        return False
    if not isinstance(attrs, (list, tuple, dict)) or not isinstance(metadata, dict):
        return False
    try:
        a, b = float(coord[0]), float(coord[1])
    except (TypeError, ValueError):
        return False
    return math.isfinite(a) and math.isfinite(b) and 0 <= a < b


def _canonical_from_metadata(metadata: Any) -> str:
    """Use VIA's Activity field, including its legacy TEMPORAL-SEGMENTS spelling."""
    if isinstance(metadata, dict):
        low = {str(k).casefold(): v for k, v in metadata.items()}
        for key in ("activity", "temporal-segments", "action"):
            v = low.get(key)
            if isinstance(v, str) and v.strip():
                return canonical_action(v)
        candidates = [x for x in _all_strings(metadata) if _canon_text(x) in CANONICAL_ACTIONS]
        if candidates:
            return canonical_action(candidates[0])
        # Headerless VIA exports map an attribute-option id to the action
        # text itself (for example {"1": "Sitting posture"}).  Preserve the
        # complete action string; the four names above still normalise to the
        # exact canonical constants.
        strings = [x.strip() for x in _all_strings(metadata) if x.strip()]
        if len(strings) == 1:
            return canonical_action(strings[0])
    return ""


def read_action_intervals(path: str | Path) -> list[dict]:
    """Return list of {start_s,end_s,action}, preserving original decimals."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [
            r for r in csv.reader(f)
            if any(c.strip() for c in r) and not r[0].lstrip().startswith("#")
        ]
    if not rows:
        return []
    header = [c.strip() for c in rows[0]]
    norm = [c.casefold() for c in header]
    out: list[dict] = []
    via_coord = next((j for j, c in enumerate(norm) if "temporal_coordinates" in c), None)
    if via_coord is not None:
        via_attr = next((j for j, c in enumerate(norm) if "temporal_attributes" in c), None)
        for rno, row in enumerate(rows[1:], start=2):
            if len(row) <= via_coord:
                raise ValueError(f"{path.name} row {rno}: missing temporal_coordinates")
            try:
                obj = _parse_struct(row[via_coord])
                start, end = _interval_from_coord(obj, row[via_coord])
                attrs_obj = _parse_struct(row[via_attr]) if via_attr is not None and via_attr < len(row) else None
                action = _via_action(row, attrs_obj, via_coord)
            except Exception as e:
                raise ValueError(f"{path}: VIA row {rno} failed: {e}") from e
            out.append({"start_s": start, "end_s": end, "action": action})
        return out

    if rows and _looks_like_headerless_via_temporal_row(rows[0]):
        for rno, row in enumerate(rows, start=1):
            try:
                obj = _parse_struct(row[3])
                start, end = _interval_from_coord(obj, row[3])
                attrs_obj = _parse_struct(row[4])
                action = _via_action(row, attrs_obj, 3)
            except Exception as e:
                raise ValueError(f"{path}: VIA row {rno} failed: {e}") from e
            out.append({"start_s": start, "end_s": end, "action": action})
        return out

    # Official release schema, also followed by the authors' example:
    # metadata_id, file_list, temporal_segment_start, temporal_segment_end,
    # metadata.  The metadata cell is JSON and carries Activity or the older
    # TEMPORAL-SEGMENTS key.  A header may or may not be present.
    official_header = any("temporal_segment_start" in c for c in norm) and any(
        "temporal_segment_end" in c for c in norm
    )
    if official_header or _looks_like_official_metadata_row(rows[0]):
        data = rows[1:] if official_header else rows
        for rno, row in enumerate(data, start=2 if official_header else 1):
            try:
                start, end = float(row[-3]), float(row[-2])
                metadata = _parse_struct(row[-1])
            except (IndexError, TypeError, ValueError):
                continue
            if not isinstance(metadata, dict):
                continue
            if not (math.isfinite(start) and math.isfinite(end) and end > start):
                continue
            action = _canonical_from_metadata(metadata)
            if not action:
                raise ValueError(f"{path.name} row {rno}: no Activity in official metadata")
            out.append({"start_s": start, "end_s": end, "action": action})
        return out

    # Ordinary tabular layouts.  Header aliases are intentionally explicit.
    si = _find_col(header, ("start", "start_s", "start_time", "onset", "onset_s", "begin", "begin_s"))
    ei = _find_col(header, ("end", "end_s", "end_time", "offset", "offset_s", "stop", "finish"))
    ai = _find_col(header, ("action", "label", "activity", "class", "name", "annotation", "action_name"))
    if si is not None and ei is not None and ai is not None:
        for rno, row in enumerate(rows[1:], start=2):
            if max(si, ei, ai) >= len(row):
                raise ValueError(f"{path.name} row {rno}: row shorter than header")
            try:
                start, end = float(row[si]), float(row[ei])
            except Exception as e:
                raise ValueError(f"{path}: row {rno} has non-numeric interval") from e
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError(f"{path}: row {rno} invalid interval ({start},{end})")
            out.append({"start_s": start, "end_s": end, "action": canonical_action(row[ai])})
        return out

    # Unknown simple layout: accept only if every data row has an exact known
    # action cell and exactly two unambiguous finite numbers after it.
    for rno, row in enumerate(rows[1:], start=2):
        action_pos = [j for j, c in enumerate(row) if _canon_text(c) in CANONICAL_ACTIONS]
        if len(action_pos) != 1:
            raise ValueError(
                f"Unrecognized label CSV layout in {path.name}; header={header!r}, "
                f"first data row={rows[1][:8]!r}"
            )
        ai = action_pos[0]
        nums = []
        for j, c in enumerate(row):
            if j == ai:
                continue
            try:
                nums.append((j, float(c)))
            except ValueError:
                pass
        if len(nums) != 2:
            raise ValueError(
                f"Unrecognized interval columns in {path.name}; header={header!r}, "
                f"first data row={rows[1][:8]!r}"
            )
        start, end = nums[0][1], nums[1][1]
        if not (0 <= start < end):
            # Some layouts put duration before start; only swap is not assumed.
            raise ValueError(f"{path}: row {rno} ambiguous/unordered numeric interval")
        out.append({"start_s": start, "end_s": end, "action": canonical_action(row[ai])})
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Inspect a normalized action-interval CSV/JSON preview")
    p.add_argument("label_csv")
    a = p.parse_args()
    z = read_action_intervals(a.label_csv)
    counts: dict[str, int] = {}
    for q in z:
        counts[q["action"]] = counts.get(q["action"], 0) + 1
    print(json.dumps({"n_intervals": len(z), "counts": counts, "first": z[:3]}, ensure_ascii=False, indent=2))
