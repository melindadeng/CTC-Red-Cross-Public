"""Stage 3 duration eligibility checks; no I/O or automatic deletion."""

import pandas as pd

from .duplicates import coordinate

MIN_DURATION_MINUTES = 2


def duration_checks(df):
    start = pd.to_datetime(df.start, format="ISO8601", utc=True, errors="coerce")
    end = pd.to_datetime(df.end, format="ISO8601", utc=True, errors="coerce")
    duration = (end - start).dt.total_seconds() / 60
    under_two = (
        (df.confirm_child_over_2y.eq("no") & df.child_KEY.ne("")).groupby(df.KEY).transform("any")
    )
    collected = (
        (df.child_KEY.ne("") & df.record_link_status.eq("matched")).groupby(df.KEY).transform("any")
    )
    direct_gps = (
        df.not_mfd_best_gps.map(coordinate).notna() | df.mfd1_best_gps.map(coordinate).notna()
    )
    gps = direct_gps & (
        df.require_gps_collection.eq("1")
        | df.mfd_gps_taken.eq("yes")
        | df.revisit_mfd_gps_taken.eq("yes")
    )
    # The form calculates motherPresent from caregiver presence. inHome=yes
    # plus adult presence also allows an available other household respondent.
    respondent = df.motherPresent.eq("yes") | (df.inHome.eq("yes") & df.adult_presence.eq("yes"))
    checks = pd.DataFrame(
        {
            "KEY": df.KEY,
            "duration_min": duration,
            "adult_at_home": df.adult_presence.eq("yes"),
            "child_under_two_confirmed": under_two,
            "respondent_available": respondent,
            "child_data_collected": collected,
            "gps_recorded_at_visit": gps,
        }
    )
    required = [
        "adult_at_home",
        "child_under_two_confirmed",
        "respondent_available",
        "child_data_collected",
        "gps_recorded_at_visit",
    ]
    checks["stage3_short_complete_interview"] = (
        duration.ge(0) & duration.lt(MIN_DURATION_MINUTES) & checks[required].all(axis=1)
    )
    checks["stage3_short_complete_interview"] = checks.groupby(
        "KEY"
    ).stage3_short_complete_interview.transform("any")
    return checks.drop_duplicates("KEY")
