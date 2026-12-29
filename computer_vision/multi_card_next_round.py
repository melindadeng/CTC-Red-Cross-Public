"""Next labelling round for the multiple-cards flag.

Trains a classifier on every multiple-cards label made so far, scores the card photos
that have not been labelled yet, and puts the top ones in a folder for the next round.

Usage: python computer_vision/multi_card_next_round.py 2      (then 3, 4, ... for later rounds)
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

TOP_N = 100

round_number = int(sys.argv[1])


def sheet_for(n):
    """Round 1's sheet came from find_multi_card_candidates.py; later rounds come from this script."""
    return base_dir / ("multi_card_labels.csv" if n == 1 else f"multi_card_round{n}_labels.csv")


# Collect every yes/no label from the earlier rounds
sheets = [pd.read_csv(sheet_for(n)) for n in range(1, round_number)]
labels = pd.concat(sheets)
labels["my_label"] = labels["my_label"].astype(str).str.strip().str.lower()
labels = labels[labels["my_label"].isin(["yes", "no"])]
print(
    f"Training on {len(labels)} labels: {(labels['my_label'] == 'yes').sum()} yes, {(labels['my_label'] == 'no').sum()} no"
)

# Load the CLIP embeddings of the card photos
data = np.load(embeddings_path)
row_of = {f: i for i, f in enumerate(data["files"])}
log = pd.read_csv(log_path)
cards = log[log["decision"] == "card"].copy()

# Learn what the "yes" photos look like, using the same kind of classifier as the card sorting
clf = LogisticRegression(max_iter=5000, class_weight="balanced")
clf.fit(
    data["embs"][[row_of[f] for f in labels["file"]]], (labels["my_label"] == "yes").astype(int)
)

# Score only the photos nobody has labelled yet, and take the most likely ones
unlabelled = cards[~cards["file"].isin(labels["file"])].copy()
unlabelled["score"] = clf.predict_proba(data["embs"][[row_of[f] for f in unlabelled["file"]]])[
    :, 1
].round(4)
top = unlabelled.sort_values("score", ascending=False).head(TOP_N).reset_index(drop=True)
top["rank"] = top.index + 1

# Copy them into this round's folder, named by rank so they open in order
round_dir = base_dir / f"multi_card_round{round_number}"
if round_dir.exists():
    shutil.rmtree(round_dir)
round_dir.mkdir()
for rank, f in zip(top["rank"], top["file"]):
    shutil.copy2(media_dir / f, round_dir / f"{rank:03d}_{f}")

# Blank sheet for this round
top["batch"] = f"round{round_number}"
top["my_label"] = ""
top[["batch", "rank", "file", "score", "my_label"]].to_csv(sheet_for(round_number), index=False)

print(f"Scored {len(unlabelled)} unlabelled card photos")
print(f"Copied the top {TOP_N} to {round_dir.name}/ and made {sheet_for(round_number).name}")
