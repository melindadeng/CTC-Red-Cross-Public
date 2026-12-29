import shutil
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

base_dir = Path(__file__).resolve().parents[1]

media_dir = base_dir / "media_raw"
interview_path = base_dir / "Interview_1_merged_cleaned.csv"
labels_path = base_dir / "photo_labels.csv"  # photos checked by eye: card / not_card / unsure
embeddings_path = base_dir / "photo_embeddings.npz"  # cached so the slow step only runs once
log_path = base_dir / "photo_classification.csv"

clean_dir = base_dir / "media_clean"
rejected_dir = base_dir / "media_rejected"
review_dir = base_dir / "media_review"

# Model scores at or above CARD_THRESHOLD count as cards, below NOT_CARD_THRESHOLD as non-cards,
# and anything in between goes to media_review for a person to check
CARD_THRESHOLD = 0.8
NOT_CARD_THRESHOLD = 0.5

PHOTO_COLUMNS = ["photo_dob", "photo_measles", "photo_penta", "photo2_penta"]


def compute_embeddings(files):
    """Turn each photo into a list of numbers (an embedding) describing what it looks like."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="laion2b_s32b_b82k", device=device
    )
    model.eval()

    batches = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            images = torch.stack(
                [preprocess(Image.open(media_dir / f).convert("RGB")) for f in files[i : i + 64]]
            ).to(device)
            emb = model.encode_image(images)
            batches.append((emb / emb.norm(dim=-1, keepdim=True)).cpu().numpy())
            print(f"  {min(i + 64, len(files))}/{len(files)} photos")
    return np.concatenate(batches)


files = sorted(f.name for f in media_dir.glob("*.jpg"))
print(f"{len(files)} photos in {media_dir.name}")

if embeddings_path.exists() and list(np.load(embeddings_path)["files"]) == files:
    embeddings = np.load(embeddings_path)["embs"]
else:
    print("Computing embeddings (takes a few minutes)...")
    embeddings = compute_embeddings(files)
    np.savez(embeddings_path, files=np.array(files), embs=embeddings)

# Train a small classifier on the hand-checked photos, then score every photo
labels = pd.read_csv(labels_path).set_index("file")["label"]
row_of = {f: i for i, f in enumerate(files)}
train = labels[labels.isin(["card", "not_card"])]

clf = LogisticRegression(max_iter=5000, class_weight="balanced")
clf.fit(embeddings[[row_of[f] for f in train.index]], (train == "card").astype(int))
p_card = clf.predict_proba(embeddings)[:, 1]

log = pd.DataFrame({"file": files, "p_card": p_card.round(3)})

# Hand labels always win over the model
log["hand_label"] = log["file"].map(labels)
log["decision"] = np.where(
    p_card >= CARD_THRESHOLD, "card", np.where(p_card < NOT_CARD_THRESHOLD, "not_card", "review")
)
log.loc[log["hand_label"] == "card", "decision"] = "card"
log.loc[log["hand_label"] == "not_card", "decision"] = "not_card"
log.loc[log["hand_label"] == "unsure", "decision"] = "review"
log["source"] = np.where(log["hand_label"].notna(), "hand", "model")

# Link each photo back to its interview and child
interviews = pd.read_csv(
    interview_path, low_memory=False, usecols=["KEY", "child_KEY"] + PHOTO_COLUMNS
)
links = interviews.melt(
    id_vars=["KEY", "child_KEY"], value_vars=PHOTO_COLUMNS, var_name="photo_type", value_name="file"
).dropna(subset=["file"])
log = log.merge(links.drop_duplicates("file"), on="file", how="left")

# Copy photos into the output folders; media_raw is never changed.
# The output folders are regenerated from scratch on every run.
for folder in [clean_dir, rejected_dir, review_dir]:
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()

destination = {"card": clean_dir, "not_card": rejected_dir, "review": review_dir}
for f, decision in zip(log["file"], log["decision"]):
    shutil.copy2(media_dir / f, destination[decision] / f)

log.drop(columns="hand_label").to_csv(log_path, index=False)

print(log["decision"].value_counts().to_string())
print(f"Saved log to {log_path.name}")
