"""Fuzzy child matching on the remaining rows, preserving original row IDs."""

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler
from sklearn.feature_extraction.text import TfidfVectorizer

PLACEHOLDERS = {"na", "n/a", "unknown", "none", "test", "999", "0", "no name", "unnamed"}


def clean_string_series(series):
    return (
        series.fillna("")
        .astype(str)
        .str.normalize("NFKC")
        .str.casefold()
        .str.split()
        .str.join(" ")
        .replace(list(PLACEHOLDERS), "")
    )


def compute_dob_similarity_batch(first, second, max_days_decay=30):
    valid = np.isfinite(first) & np.isfinite(second)
    scores = np.zeros(len(first), dtype=np.float32)
    scores[valid] = np.exp(-np.abs(first[valid] - second[valid]) / 86400 / (max_days_decay / 2))
    return scores


def near_duplicate_checks(df, threshold=0.70, candidate_threshold=0.35, batch_size=128):
    """Candidate name cosine >= .35; final score >= .70 flags both child rows.

    Weights: resolved child name .4, household head .2, caregiver .2, DOB .2.
    Missing evidence contributes zero; dates are compared as calendar birthdates.
    Candidate matrices and scores are processed in bounded batches.
    """
    if not 0 < threshold <= 1 or not 0 < candidate_threshold <= 1 or batch_size < 1:
        raise ValueError("Thresholds must be in (0, 1] and batch_size must be positive")
    if df.pipeline_row_id.isna().any() or not df.pipeline_row_id.is_unique:
        raise ValueError("pipeline_row_id must be populated and unique")
    result = pd.DataFrame(
        {
            "pipeline_row_id": df.pipeline_row_id,
            "max_similarity_score": np.zeros(len(df), dtype=np.float32),
            "similar_row_indices": [""] * len(df),
        },
        index=df.index,
    )
    children = df.loc[df.child_KEY.fillna("").ne("")].copy().reset_index(drop=True)
    if len(children) < 2:
        return result

    # childName1 and childName2 are alternative entry fields for NameB, not
    # independent evidence of two names on a child record.
    child_name = clean_string_series(children.NameB)
    for column in ["childName1", "childName2"]:
        if column in children:
            child_name = child_name.mask(child_name.eq(""), clean_string_series(children[column]))
    hoh = clean_string_series(children.hoh_name).to_numpy()
    mother = clean_string_series(children.motherName).to_numpy()
    names = child_name.to_numpy()
    text = (pd.Series(hoh) + " " + pd.Series(mother) + " " + child_name).str.strip()
    if text.eq("").all():
        return result
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=1, dtype=np.float32)
    try:
        matrix = vectorizer.fit_transform(text)
    except ValueError as error:
        if "empty vocabulary" in str(error):
            return result
        raise
    dob = pd.to_datetime(children.dob.fillna("").str[:10], format="%Y-%m-%d", errors="coerce")
    epochs = ((dob - pd.Timestamp("1970-01-01")).dt.total_seconds()).to_numpy()
    maximum = np.zeros(len(children), dtype=np.float32)
    matches = [set() for _ in range(len(children))]
    row_ids = children.pipeline_row_id.to_numpy()

    def name_scores(values, first, second):
        scores = process.cpdist(
            values[first], values[second], scorer=JaroWinkler.similarity, dtype=np.float32
        )
        scores[(values[first] == "") | (values[second] == "")] = 0
        return scores

    for start in range(0, len(children), batch_size):
        candidate = (matrix[start : start + batch_size] @ matrix.T).tocoo()
        first = candidate.row + start
        second = candidate.col
        keep = (candidate.data >= candidate_threshold) & (first < second)
        first, second = first[keep], second[keep]
        if not len(first):
            continue
        score = (
            0.4 * name_scores(names, first, second)
            + 0.2 * name_scores(hoh, first, second)
            + 0.2 * name_scores(mother, first, second)
            + 0.2 * compute_dob_similarity_batch(epochs[first], epochs[second])
        )
        for a, b, value in zip(
            first[score >= threshold], second[score >= threshold], score[score >= threshold]
        ):
            maximum[a] = max(maximum[a], value)
            maximum[b] = max(maximum[b], value)
            matches[a].add(str(row_ids[b]))
            matches[b].add(str(row_ids[a]))
    by_id = pd.DataFrame(
        {
            "pipeline_row_id": row_ids,
            "max_similarity_score": maximum,
            "similar_row_indices": [", ".join(sorted(values)) for values in matches],
        }
    ).set_index("pipeline_row_id")
    result["max_similarity_score"] = result.pipeline_row_id.map(by_id.max_similarity_score).fillna(
        0
    )
    result["similar_row_indices"] = result.pipeline_row_id.map(by_id.similar_row_indices).fillna("")
    return result
