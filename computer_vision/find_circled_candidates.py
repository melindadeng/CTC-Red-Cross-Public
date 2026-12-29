"""First labelling round for the "5PP doses circled" flag.

Uses CLIP to score the penta and measles card photos on how much they look like a card
with doses circled in pen, and puts the top ones plus a random batch in a folder to label.
"""

import shutil
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch

base_dir = Path(__file__).resolve().parents[1]

media_dir = base_dir / "media_raw"
embeddings_path = (
    base_dir / "photo_embeddings.npz"
)  # CLIP image embeddings made by sort_card_photos.py
log_path = base_dir / "photo_classification.csv"
candidates_dir = base_dir / "circled_round1"
sheet_path = base_dir / "circled_round1_labels.csv"

TOP_N = 100
RANDOM_N = (
    50  # ordinary photos from outside the top 100, so the classifier also sees typical photos
)
SEED = 42  # fixed so the same random photos are picked every time

# Only these photos show the vaccine rows; the date-of-birth photos show the child information page
PHOTO_TYPES = ["photo_penta", "photo2_penta", "photo_measles"]

# Descriptions of what we are looking for, and of an ordinary photo to compare against
CIRCLED_PROMPTS = [
    "a vaccination card with vaccine names circled in pen",
    "hand-drawn pen circles around rows of a vaccination record",
    "a child health card with several entries circled in blue ink",
]
PLAIN_PROMPTS = [
    "a vaccination card with no circles drawn on it",
    "a vaccination card with only handwritten dates",
]


def embed_text(prompts):
    """Turn each description into a CLIP embedding, using the same model as the photos."""
    model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="laion2b_s32b_b82k")
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model.eval()
    with torch.no_grad():
        emb = model.encode_text(tokenizer(prompts))
    return (emb / emb.norm(dim=-1, keepdim=True)).numpy()


# Load the photo embeddings and keep only the penta and measles card photos
data = np.load(embeddings_path)
row_of = {f: i for i, f in enumerate(data["files"])}
log = pd.read_csv(log_path)
photos = log[(log["decision"] == "card") & log["photo_type"].isin(PHOTO_TYPES)].copy()
photo_embs = data["embs"][[row_of[f] for f in photos["file"]]]

# Cosine similarity between each photo and each description
text_embs = embed_text(CIRCLED_PROMPTS + PLAIN_PROMPTS)
sims = photo_embs @ text_embs.T
circled_score = sims[:, : len(CIRCLED_PROMPTS)].mean(axis=1)
plain_score = sims[:, len(CIRCLED_PROMPTS) :].mean(axis=1)

# How much more a photo looks like "doses circled" than "no circles"
photos["score"] = (circled_score - plain_score).round(4)
ranked = photos.sort_values("score", ascending=False).reset_index(drop=True)
ranked["rank"] = ranked.index + 1

# The top-scoring photos, plus a random batch from everything below them
top = ranked.head(TOP_N).assign(batch="top")
rest = (
    ranked.iloc[TOP_N:]
    .sample(n=RANDOM_N, random_state=SEED)
    .sort_values("rank")
    .assign(batch="random")
)
to_label = pd.concat([top, rest])

# Copy them into one folder: top photos named by rank, random ones start with R so they come after
if candidates_dir.exists():
    shutil.rmtree(candidates_dir)
candidates_dir.mkdir()
for i, row in enumerate(to_label.itertuples()):
    prefix = f"{row.rank:03d}" if row.batch == "top" else f"R{i - TOP_N + 1:02d}"
    shutil.copy2(media_dir / row.file, candidates_dir / f"{prefix}_{row.file}")

# Blank sheet: yes if Penta 1, Penta 3 and Measles 1 are all circled, no if not, unsure if a row is cut off
to_label["my_label"] = ""
to_label[["batch", "rank", "file", "photo_type", "score", "my_label"]].to_csv(
    sheet_path, index=False
)

print(f"Scored {len(photos)} penta and measles card photos")
print(
    f"Copied the top {TOP_N} and {RANDOM_N} random photos to {candidates_dir.name}/ and made {sheet_path.name}"
)
