"""Final step for the "5PP doses circled" flag.

Trains the classifier on every yes/no label, decides every penta and measles photo
(hand labels win over the classifier), combines the photos of each card, and picks a
random sample of the classifier's decisions for a person to check.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

base_dir = Path(__file__).resolve().parents[1]

media_dir = base_dir / "media_raw"
embeddings_path = base_dir / "photo_embeddings.npz"
log_path = base_dir / "photo_classification.csv"
interview_path = base_dir / "Interview_1_merged_cleaned.csv"

photo_results_path = base_dir / "circled_photo_results.csv"
card_results_path = base_dir / "circled_card_results.csv"
benchmark_dir = base_dir / "circled_benchmark"
benchmark_sheet = base_dir / "circled_benchmark_labels.csv"

PHOTO_TYPES = ["photo_penta", "photo2_penta", "photo_measles"]
THRESHOLD = 0.5  # classifier scores at or above this count as circled
BENCHMARK_SIZE = 100  # random classifier decisions for a person to check
SEED = 42

# Every label from the labelling rounds
labels = pd.concat(pd.read_csv(p) for p in sorted(base_dir.glob("circled_round*_labels.csv")))
labels["my_label"] = labels["my_label"].astype(str).str.strip().str.lower()
labels = labels[labels["my_label"].isin(["yes", "no", "unsure", "partial"])].drop_duplicates(
    "file", keep="last"
)
train = labels[labels["my_label"].isin(["yes", "no"])]
print(
    f"Training on {len(train)} labels: {(train['my_label'] == 'yes').sum()} yes, {(train['my_label'] == 'no').sum()} no"
)

data = np.load(embeddings_path)
row_of = {f: i for i, f in enumerate(data["files"])}
log = pd.read_csv(log_path)
photos = log[(log["decision"] == "card") & log["photo_type"].isin(PHOTO_TYPES)].copy()

clf = LogisticRegression(max_iter=5000, class_weight="balanced")
clf.fit(data["embs"][[row_of[f] for f in train["file"]]], (train["my_label"] == "yes").astype(int))
photos["score"] = clf.predict_proba(data["embs"][[row_of[f] for f in photos["file"]]])[:, 1].round(
    3
)

# Hand labels win; everything else is decided by the classifier
photos["hand_label"] = photos["file"].map(labels.set_index("file")["my_label"])
photos["circled"] = np.where(photos["score"] >= THRESHOLD, "yes", "no")
has_hand = photos["hand_label"].isin(["yes", "no"])
photos.loc[has_hand, "circled"] = photos.loc[has_hand, "hand_label"]
photos.loc[photos["hand_label"].isin(["unsure", "partial"]), "circled"] = "unsure"
photos["source"] = np.where(photos["hand_label"].notna(), "hand", "model")

# One row per card: flagged if any of its photos shows all three doses circled
devices = pd.read_csv(
    interview_path, usecols=["KEY", "deviceid"], low_memory=False
).drop_duplicates("KEY")
cards = (
    photos.groupby(["child_KEY", "KEY"])
    .agg(
        photos=("file", "count"),
        circled_photos=("circled", lambda s: (s == "yes").sum()),
        unsure_photos=("circled", lambda s: (s == "unsure").sum()),
        highest_score=("score", "max"),
    )
    .reset_index()
)
cards["flagged"] = np.where(cards["circled_photos"] > 0, "yes", "no")
cards = cards.merge(devices, on="KEY", how="left")

photos.drop(columns="hand_label").to_csv(photo_results_path, index=False)
cards.to_csv(card_results_path, index=False)

# Random sample of the classifier's own decisions, without its answer, for a person to check.
# Made only once, so rerunning the script never wipes a filled-in benchmark sheet.
if benchmark_sheet.exists():
    print(f"{benchmark_sheet.name} already exists, so the benchmark sample was left as it is")
    raise SystemExit
sample = (
    photos[photos["source"] == "model"]
    .sample(n=BENCHMARK_SIZE, random_state=SEED)
    .sort_values("file")
)
if benchmark_dir.exists():
    shutil.rmtree(benchmark_dir)
benchmark_dir.mkdir()
for i, f in enumerate(sample["file"], 1):
    shutil.copy2(media_dir / f, benchmark_dir / f"{i:03d}_{f}")
sample = sample.reset_index(drop=True)
sample.insert(0, "number", sample.index + 1)
sample["my_label"] = ""
sample[["number", "file", "photo_type", "my_label"]].to_csv(benchmark_sheet, index=False)

print(
    f"Photos: {(photos['circled'] == 'yes').sum()} circled, {(photos['circled'] == 'no').sum()} not, "
    f"{(photos['circled'] == 'unsure').sum()} unsure (of {len(photos)})"
)
print(f"Cards: {(cards['flagged'] == 'yes').sum()} flagged of {len(cards)}")
print(f"Saved {photo_results_path.name} and {card_results_path.name}")
print(
    f"Benchmark: {BENCHMARK_SIZE} random photos in {benchmark_dir.name}/ and {benchmark_sheet.name}"
)
