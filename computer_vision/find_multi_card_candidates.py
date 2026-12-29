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
candidates_dir = base_dir / "multi_card_candidates"
sheet_path = base_dir / "multi_card_labels.csv"

TOP_N = 100
RANDOM_N = (
    50  # ordinary photos from outside the top 100, so the classifier also sees typical photos
)
SEED = 42  # fixed so the same random photos are picked every time

# Descriptions of what we are looking for, and of an ordinary photo to compare against
MULTIPLE_PROMPTS = [
    "a photo of two vaccination cards side by side",
    "a photo of several child health cards on a table",
    "a photo of multiple vaccination record booklets",
    "two child health cards overlapping each other",
]
SINGLE_PROMPTS = [
    "a photo of a single vaccination card",
    "a close-up photo of one page of a child health card",
]


def embed_text(prompts):
    """Turn each description into a CLIP embedding, using the same model as the photos."""
    model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="laion2b_s32b_b82k")
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model.eval()
    with torch.no_grad():
        emb = model.encode_text(tokenizer(prompts))
    return (emb / emb.norm(dim=-1, keepdim=True)).numpy()


# Load the photo embeddings and keep only the photos classified as cards
data = np.load(embeddings_path)
row_of = {f: i for i, f in enumerate(data["files"])}
log = pd.read_csv(log_path)
cards = log[log["decision"] == "card"].copy()
photo_embs = data["embs"][[row_of[f] for f in cards["file"]]]

# Cosine similarity: embeddings are normalised, so a dot product gives a score between -1 and 1
text_embs = embed_text(MULTIPLE_PROMPTS + SINGLE_PROMPTS)
sims = photo_embs @ text_embs.T
multiple_score = sims[:, : len(MULTIPLE_PROMPTS)].mean(axis=1)
single_score = sims[:, len(MULTIPLE_PROMPTS) :].mean(axis=1)

# How much more a photo looks like "multiple cards" than "a single card"
cards["score"] = (multiple_score - single_score).round(4)
ranked = cards.sort_values("score", ascending=False).reset_index(drop=True)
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

# Blank sheet to fill in: yes if more than one child's vaccination record is visible, otherwise no
to_label["my_label"] = ""
to_label[["batch", "rank", "file", "score", "my_label"]].to_csv(sheet_path, index=False)

print(f"Scored {len(cards)} card photos")
print(
    f"Copied the top {TOP_N} and {RANDOM_N} random photos to {candidates_dir.name}/ and made {sheet_path.name}"
)
