import shutil
from pathlib import Path

import pandas as pd

base_dir = Path(__file__).resolve().parents[1]

media_dir = base_dir / "media_raw"
log_path = base_dir / "photo_classification.csv"
sample_dir = base_dir / "benchmark_photos"
sheet_path = base_dir / "benchmark_labels.csv"

# 270 gives a +/-2% margin of error at 95% confidence, assuming about 97% accuracy
SAMPLE_SIZE = 270
SEED = 42  # fixed so the same photos are picked every time the script is run

log = pd.read_csv(log_path)

# Only the photos the classifier kept as cards on its own; nobody has looked at these
unchecked = log[(log["decision"] == "card") & (log["source"] == "model")]
print(f"{len(unchecked)} photos kept by the classifier without a person checking them")

sample = unchecked.sample(n=SAMPLE_SIZE, random_state=SEED)

# Copy the sampled photos into one folder to look through
if sample_dir.exists():
    shutil.rmtree(sample_dir)
sample_dir.mkdir()
for f in sample["file"]:
    shutil.copy2(media_dir / f, sample_dir / f)

# Blank sheet to fill in: card or not_card for each photo
pd.DataFrame({"file": sorted(sample["file"]), "my_label": ""}).to_csv(sheet_path, index=False)

print(f"Copied {len(sample)} photos to {sample_dir.name}/")
print(f"Fill in {sheet_path.name} with card or not_card for each photo")
