"""Stage 2 candidate evidence. Candidates require human review, not deletion."""

import math
import unicodedata
from collections import defaultdict
from itertools import combinations, product

import pandas as pd

from .distance import haversine_km

PLACEHOLDERS = {
    "",
    "unknown",
    "na",
    "n/a",
    "none",
    "test",
    "999",
    "0",
    "no name",
    "unnamed",
    "not applicable",
}


def normalized(value):
    value = " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())
    return "" if value in PLACEHOLDERS else value


def coordinate(value):
    try:
        lat, lon = map(float, str(value).split()[:2])
        if (
            math.isfinite(lat)
            and math.isfinite(lon)
            and -90 <= lat <= 90
            and -180 <= lon <= 180
            and (lat, lon) != (0, 0)
        ):
            return lat, lon
    except (ValueError, TypeError):
        pass
    return None


def stage2_candidates(df, team_mapping=None):
    """Fixed local metric grid, anchored at 0/0; reference latitude 7.35 N.

    Grid membership is not a radius test: nearby points across a cell boundary
    do not match. Distances are included separately for reviewer context.
    """
    names = {
        "caregiver_name": ["motherName"],
        "hoh_name": ["hoh_name"],
        "household_address": [
            "full_address_single",
            "small_mfd_address",
            "high_rise_address",
            "mfd_address_to_pull_forward",
            "high_rise_address_to_pull_forward",
        ],
    }
    needed = ["KEY", "child_KEY", "NameB", "dob", "best_gps_for_this_dwelling", "interview_type"]
    needed += [column for columns in names.values() for column in columns if column in df.columns]
    dates = (
        pd.to_datetime(df.dob.str[:10], format="%Y-%m-%d", errors="coerce")
        .dt.strftime("%Y-%m-%d")
        .fillna("")
    )
    records = df[needed].copy()
    records["match_dob"] = dates
    households = {}
    within = []
    child_groups = defaultdict(list)
    for row in records.to_dict("records"):
        key = row["KEY"]
        if not key:
            continue
        if key not in households:
            fields = defaultdict(set)
            for label, columns in names.items():
                fields[label] = {v for c in columns if c in row for v in [normalized(row[c])] if v}
            households[key] = {
                "fields": fields,
                "gps": coordinate(row["best_gps_for_this_dwelling"]),
                "visit_type": row["interview_type"],
            }
        if row["child_KEY"]:
            name, dob = normalized(row["NameB"]), row["match_dob"]
            if name:
                households[key]["fields"]["child_name"].add(name)
            if dob:
                households[key]["fields"]["child_dob"].add(dob)
                if name:
                    child_groups[(key, dob)].append((row["child_KEY"], name))
    for (key, dob), children in child_groups.items():
        for a, b in combinations(children, 2):
            within.append(
                {
                    "interview_KEY": key,
                    "child_KEY_1": a[0],
                    "child_KEY_2": b[0],
                    "dob": dob,
                    "reason": "same_household_same_name_dob"
                    if a[1] == b[1]
                    else "same_household_same_dob_different_names_possible_multiples",
                    "review_status": "needs_review",
                }
            )
    # Ensure every interview has the same identity category keys, even without children.
    for record in households.values():
        record["fields"]["child_name"]
        record["fields"]["child_dob"]

    blocks = defaultdict(list)
    for key, record in households.items():
        areas = []
        if record["gps"]:
            lat, lon = record["gps"]
            x = 6371000 * math.radians(lon) * math.cos(math.radians(7.35))
            y = 6371000 * math.radians(lat)
            areas.extend(
                (f"grid_{size}m", math.floor(x / size), math.floor(y / size)) for size in (50, 100)
            )
        if team_mapping and team_mapping.get(key):
            areas.append(("team_catchment", team_mapping[key]))
        # Inverted index on two distinct identity categories avoids all-pairs
        # comparisons within large spatial blocks. Blank values never match.
        for first, second in combinations(sorted(record["fields"]), 2):
            for a, b in product(record["fields"][first], record["fields"][second]):
                for area in areas:
                    blocks[(area, first, a, second, b)].append(key)
    evidence = defaultdict(set)
    for (area, *_), keys in blocks.items():
        for a, b in combinations(sorted(set(keys)), 2):
            evidence[(a, b)].add(area[0])
    pairs = []
    parent = {key: key for key in households}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for (a, b), areas in sorted(evidence.items()):
        left, right = households[a], households[b]
        matched = {
            field: sorted(left["fields"][field] & right["fields"][field])
            for field in left["fields"]
            if left["fields"][field] & right["fields"][field]
        }
        parent[root(b)] = root(a)
        pairs.append(
            {
                "interview_KEY_1": a,
                "interview_KEY_2": b,
                "spatial_match": ";".join(sorted(areas)),
                "matched_fields": ";".join(sorted(matched)),
                "matched_field_count": len(matched),
                "distance_m": haversine_km(*left["gps"], *right["gps"]) * 1000
                if left["gps"] and right["gps"]
                else None,
                "visit_type_1": left["visit_type"],
                "visit_type_2": right["visit_type"],
                "review_status": "needs_review",
            }
        )
    roots = {
        key: f"spatial_group_{i:05d}"
        for i, key in enumerate(sorted({root(p["interview_KEY_1"]) for p in pairs}), 1)
    }
    for pair in pairs:
        pair["candidate_group_id"] = roots[root(pair["interview_KEY_1"])]
    pair_columns = [
        "interview_KEY_1",
        "interview_KEY_2",
        "spatial_match",
        "matched_fields",
        "matched_field_count",
        "distance_m",
        "visit_type_1",
        "visit_type_2",
        "review_status",
        "candidate_group_id",
    ]
    child_columns = [
        "interview_KEY",
        "child_KEY_1",
        "child_KEY_2",
        "dob",
        "reason",
        "review_status",
    ]
    return pd.DataFrame(pairs, columns=pair_columns), pd.DataFrame(within, columns=child_columns)
