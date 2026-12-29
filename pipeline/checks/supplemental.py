"""Flag repeated child identities for review; do not delete source records."""

from collections import defaultdict
from itertools import combinations

import pandas as pd

from .dob import add_dob_review_columns


def supplemental_flags(records):
    SAME_TIME_MINUTES = 30
    DIFFERENT_TIME_MINUTES = 60
    df = records.copy()
    df = add_dob_review_columns(df)

    # Submitter fields are shared by everyone in this export. A device is only a
    # proxy for an interviewer, so output names and metadata explicitly say device.
    interviews = df.drop_duplicates("KEY").copy()
    interviews["device"] = interviews["deviceid"].str.strip()
    interviews["local_day"] = interviews["start"].str.slice(0, 10)
    interviews["timestamp"] = pd.to_datetime(
        interviews["start"], format="ISO8601", utc=True, errors="coerce"
    )
    interviews = interviews.sort_values(["device", "local_day", "timestamp", "KEY"])
    interviews["day_sequence"] = interviews.groupby(["device", "local_day"]).cumcount()
    sequence = interviews.set_index("KEY")["day_sequence"]

    children = df.loc[df["child_KEY"].str.strip().ne("")].copy()
    children["normalized_name"] = (
        children["NameB"].str.normalize("NFKC").str.casefold().str.split().str.join(" ")
    )
    children["normalized_sex"] = children["sex"].str.strip().str.casefold()
    # Compare calendar birthdates without shifting midnight to a different timezone.
    children["normalized_dob"] = pd.to_datetime(
        children["dob"].str.strip().str.slice(0, 10), format="%Y-%m-%d", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    children["timestamp"] = pd.to_datetime(
        children["start"], format="ISO8601", utc=True, errors="coerce"
    )
    children["local_day"] = children["start"].str.slice(0, 10)
    children["device"] = children["deviceid"].str.strip()
    children["day_sequence"] = children["KEY"].map(sequence)
    # Use the resolved visit type, falling back to the shadowing branch when needed.
    children["visit_type"] = children["interview_type"].str.strip().str.casefold()
    fallback_type = children["interview_type_1"].str.strip().str.casefold()
    fallback_type = fallback_type.mask(
        fallback_type.eq("shadowing"), children["interview_type_2"].str.strip().str.casefold()
    )
    children["visit_type"] = children["visit_type"].mask(
        children["visit_type"].eq(""), fallback_type
    )
    children["visit_classification"] = (
        children["visit_type"]
        .map(
            {
                "revisit": "follow_up",
                "dwelling": "first_visit",
                "high_rise": "first_visit",
                "not_dwelling": "not_dwelling",
            }
        )
        .fillna("unknown")
    )
    placeholders = {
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
    eligible = (
        ~children["normalized_name"].isin(placeholders)
        & children["normalized_dob"].notna()
        & children["normalized_sex"].isin(["male", "female"])
    )
    identities = ["normalized_name", "normalized_dob", "normalized_sex"]
    candidates = children.loc[eligible]
    repeated = candidates.loc[candidates.duplicated(identities, keep=False)]
    flags = defaultdict(set)
    group_ids = {}
    pair_rows = []
    row_contexts = defaultdict(set)
    row_priorities = defaultdict(set)
    child_records = repeated.to_dict(orient="index")
    dob_disagreements = children.index[children["dob_input_disagreement"]]
    for index in dob_disagreements:
        flags[index].add("dob_entries_disagree")
        row_priorities[index].add("lower")
        row_contexts[index].add("dob_disagreement_requires_review")
    for number, (_, group) in enumerate(repeated.groupby(identities, sort=True), start=1):
        group_id = f"duplicate_child_{number:04d}"
        for first, second in combinations(group.index, 2):
            a, b = child_records[first], child_records[second]
            reasons = []
            delta = None
            if pd.notna(a["timestamp"]) and pd.notna(b["timestamp"]):
                delta = abs((a["timestamp"] - b["timestamp"]).total_seconds()) / 60
            if a["KEY"] == b["KEY"]:
                reasons.append("duplicate_child_within_household")
            elif a["device"] and b["device"] and delta is not None:
                if a["device"] == b["device"]:
                    if a["local_day"] != b["local_day"]:
                        reasons.append("same_device_different_days")
                    elif abs(a["day_sequence"] - b["day_sequence"]) == 1:
                        reasons.append("same_device_consecutive_interviews_same_day")
                elif delta <= SAME_TIME_MINUTES:
                    reasons.append("different_devices_about_same_time")
                elif delta >= DIFFERENT_TIME_MINUTES:
                    reasons.append("different_devices_at_least_one_hour_apart")
            if not reasons:
                continue
            # A revisit label is evidence of intent, not proof of a household link.
            # Only lower priority for a later follow-up, never for same-interview
            # duplicates, near-simultaneous records, or an explicitly wrong household.
            context = "no_expected_follow_up_identified"
            priority = "standard"
            if a["KEY"] != b["KEY"] and delta is not None and delta > SAME_TIME_MINUTES:
                earlier, later = (a, b) if a["timestamp"] < b["timestamp"] else (b, a)
                if later["visit_classification"] == "follow_up":
                    if later["correct_hh"].strip().casefold() == "no":
                        context = "follow_up_marked_incorrect_household"
                    elif earlier["visit_classification"] in {"first_visit", "follow_up"}:
                        context = "possible_expected_follow_up_unverified_household_link"
                        priority = "lower"
            elif "follow_up" in {a["visit_classification"], b["visit_classification"]}:
                context = "follow_up_label_does_not_explain_duplicate"
            for index in (first, second):
                flags[index].update(reasons)
                group_ids[index] = group_id
                row_contexts[index].add(context)
                row_priorities[index].add(priority)
            pair_rows.append(
                {
                    "duplicate_group_id": group_id,
                    "data_row_1": first + 1,
                    "data_row_2": second + 1,
                    "interview_KEY_1": a["KEY"],
                    "interview_KEY_2": b["KEY"],
                    "child_KEY_1": a["child_KEY"],
                    "child_KEY_2": b["child_KEY"],
                    "device_id_1": a["device"],
                    "device_id_2": b["device"],
                    "start_1": a["start"],
                    "start_2": b["start"],
                    "time_gap_minutes": delta,
                    "visit_classification_1": a["visit_classification"],
                    "visit_classification_2": b["visit_classification"],
                    "visit_context": context,
                    "review_priority": priority,
                    "flag_reasons": ";".join(reasons),
                }
            )

    flagged = df.loc[sorted(flags)].copy()
    flagged.insert(0, "source_data_row", flagged.index + 1)
    flagged["duplicate_group_id"] = [group_ids.get(index, "") for index in flagged.index]
    flagged["flag_reasons"] = [";".join(sorted(flags[index])) for index in flagged.index]
    flagged["identity_match_fields"] = "NameB + dob + sex"
    flagged["interviewer_proxy_field"] = "deviceid (not verified interviewer identity)"
    flagged["review_status"] = "needs_review"
    flagged["visit_classification"] = children.loc[flagged.index, "visit_classification"]
    flagged["visit_context"] = [";".join(sorted(row_contexts[index])) for index in flagged.index]
    # A row involved in any standard-priority pair keeps standard priority.
    flagged["review_priority"] = [
        "standard" if "standard" in row_priorities[index] else "lower" for index in flagged.index
    ]
    pair_columns = [
        "duplicate_group_id",
        "data_row_1",
        "data_row_2",
        "interview_KEY_1",
        "interview_KEY_2",
        "child_KEY_1",
        "child_KEY_2",
        "device_id_1",
        "device_id_2",
        "start_1",
        "start_2",
        "time_gap_minutes",
        "flag_reasons",
        "visit_classification_1",
        "visit_classification_2",
        "visit_context",
        "review_priority",
    ]
    pairs = pd.DataFrame(pair_rows, columns=pair_columns)
    assert flagged["child_KEY"].is_unique
    assert flagged["flag_reasons"].ne("").all()
    paired_children = set(pairs["child_KEY_1"]) | set(pairs["child_KEY_2"])
    assert paired_children == set(flagged.loc[flagged["duplicate_group_id"].ne(""), "child_KEY"])
    assert set(children.loc[dob_disagreements, "child_KEY"]) <= set(flagged["child_KEY"])
    print(
        f"Child rows eligible for name + DOB + sex matching: {len(candidates):,} / {len(children):,}"
    )
    print(f"Flagged child rows: {len(flagged):,}")
    print(f"Affected interviews: {flagged['KEY'].nunique():,}")
    print(
        f"Flagged duplicate groups: {flagged.loc[flagged['duplicate_group_id'].ne(''), 'duplicate_group_id'].nunique():,}"
    )
    print(f"Flagged pairs: {len(pairs):,}")
    for reason in sorted({reason for reasons in flags.values() for reason in reasons}):
        print(f"{reason}: {sum(reason in reasons for reasons in flags.values()):,} rows")
    print(
        "Missing identity fields, same-device nonconsecutive same-day repeats, and different-device gaps >30 but <60 minutes are not flagged by these rules."
    )

    return flagged, pairs
