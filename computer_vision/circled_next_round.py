"""Next labelling round for the "5PP doses circled" flag.

Trains a classifier on every yes/no label made so far, scores the penta and measles photos
that have not been labelled yet, and picks the ones it is least sure about (scores closest
to 0.5). Labelling those teaches the classifier the most.

Usage: python computer_vision/circled_next_round.py 2      (then 3, 4, ... for later rounds)
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

base_dir = Path(__file__).resolve().parents[1]

media_dir = base_dir / "media_raw"
embeddings_path = base_dir / "photo_embeddings.npz"
log_path = base_dir / "photo_classification.csv"

ROUND_SIZE = 100
PHOTO_TYPES = ["photo_penta", "photo2_penta", "photo_measles"]

round_number = int(sys.argv[1])


def sheet_for(n):
    return base_dir / f"circled_round{n}_labels.csv"


# Every label from the earlier rounds; unsure photos are kept out of training
labels = pd.concat([pd.read_csv(sheet_for(n)) for n in range(1, round_number)])
labels["my_label"] = labels["my_label"].astype(str).str.strip().str.lower()
train = labels[labels["my_label"].isin(["yes", "no"])]
print(
    f"Training on {len(train)} labels: {(train['my_label'] == 'yes').sum()} yes, {(train['my_label'] == 'no').sum()} no"
)

data = np.load(embeddings_path)
row_of = {f: i for i, f in enumerate(data["files"])}
log = pd.read_csv(log_path)
photos = log[(log["decision"] == "card") & log["photo_type"].isin(PHOTO_TYPES)]

clf = LogisticRegression(max_iter=5000, class_weight="balanced")
clf.fit(data["embs"][[row_of[f] for f in train["file"]]], (train["my_label"] == "yes").astype(int))

# Score the photos nobody has labelled yet (unsure ones count as labelled, so they are not shown again)
unlabelled = photos[~photos["file"].isin(labels["file"])].copy()
unlabelled["score"] = clf.predict_proba(data["embs"][[row_of[f] for f in unlabelled["file"]]])[
    :, 1
].round(4)

# The photos the classifier is least sure about
unlabelled["distance_from_half"] = (unlabelled["score"] - 0.5).abs()
picked = (
    unlabelled.sort_values("distance_from_half")
    .head(ROUND_SIZE)
    .sort_values("score", ascending=False)
)
picked = picked.reset_index(drop=True)
picked["rank"] = picked.index + 1

round_dir = base_dir / f"circled_round{round_number}"
if round_dir.exists():
    shutil.rmtree(round_dir)
round_dir.mkdir()
for rank, f in zip(picked["rank"], picked["file"]):
    shutil.copy2(media_dir / f, round_dir / f"{rank:03d}_{f}")

picked["batch"] = f"round{round_number}"
picked["my_label"] = ""
picked[["batch", "rank", "file", "photo_type", "score", "my_label"]].to_csv(
    sheet_for(round_number), index=False
)

print(f"Scored {len(unlabelled)} unlabelled photos")
print(
    f"Picked the {ROUND_SIZE} it is least sure about (scores {picked['score'].min()}-{picked['score'].max()})"
)
print(f"Copied them to {round_dir.name}/ and made {sheet_for(round_number).name}")
