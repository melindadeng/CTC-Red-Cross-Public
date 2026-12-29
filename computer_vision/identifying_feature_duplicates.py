"""Match only reviewer-selected names, dates, and annotations; never whole photos."""

import argparse
import csv
import itertools
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

KINDS = {"name", "date", "annotation"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_regions(rows):
    regions = {}
    for r in rows:
        if r["reviewed"].strip().lower() != "true":
            continue
        if r["feature"] not in KINDS:
            raise ValueError("feature must be name, date, or annotation")
        box = tuple(float(r[c]) for c in ["x0", "y0", "x1", "y1"])
        if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError("Coordinates must be normalized, ordered, and within [0,1]")
        regions.setdefault(r["file"], []).append((r["feature"], box))
    return regions


def extract(path, regions):
    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")
        im.thumbnail((1400, 1400))
        gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    kp, desc, kinds, areas = [], [], [], {}
    detector = cv2.SIFT_create(nfeatures=1800)
    for kind, (x0, y0, x1, y1) in regions:
        left, top, right, bottom = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        crop = gray[top:bottom, left:right]
        if crop.size == 0:
            continue
        points, descriptors = detector.detectAndCompute(crop, None)
        areas[kind] = areas.get(kind, 0) + (right - left) * (bottom - top)
        if descriptors is None:
            continue
        for p, d in zip(points, descriptors):
            # Keep descriptor support inside the reviewed crop.
            radius = 3 * p.size
            if min(p.pt[0], p.pt[1], crop.shape[1] - p.pt[0], crop.shape[0] - p.pt[1]) < radius:
                continue
            kp.append((p.pt[0] + left, p.pt[1] + top))
            desc.append(d)
            kinds.append(kind)
    return dict(
        points=np.asarray(kp, dtype=np.float32).reshape(-1, 2),
        descriptors=np.asarray(desc, dtype=np.float32).reshape(-1, 128),
        kinds=np.asarray(kinds, dtype=str),
        areas=areas,
    )


def compare(a, b, min_inliers=12, min_ratio=0.6, min_coverage=0.05, min_kinds=2):
    matched = []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for kind in sorted(KINDS):
        ia = np.flatnonzero(a["kinds"] == kind)
        ib = np.flatnonzero(b["kinds"] == kind)
        if len(ia) < 2 or len(ib) < 2:
            continue
        da, db = a["descriptors"][ia], b["descriptors"][ib]
        forward = matcher.knnMatch(da, db, k=2)
        backward = matcher.knnMatch(db, da, k=2)
        reverse = {(m.trainIdx, m.queryIdx) for m, n in backward if m.distance < 0.7 * n.distance}
        matched.extend(
            (ia[m.queryIdx], ib[m.trainIdx], kind)
            for m, n in forward
            if m.distance < 0.7 * n.distance and (m.queryIdx, m.trainIdx) in reverse
        )
    count, ratio, coverage = 0, 0.0, 0.0
    supported = []
    if len(matched) >= 4:
        src = np.float32([a["points"][i] for i, j, k in matched])
        dst = np.float32([b["points"][j] for i, j, k in matched])
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if mask is not None:
            keep = mask.ravel().astype(bool)
            count = int(keep.sum())
            ratio = count / len(matched)
            supported = [
                kind
                for kind in sorted(KINDS)
                if sum(bool(ok) and k == kind for ok, (_, _, k) in zip(keep, matched)) >= 4
            ]
            if count >= 3:
                coverage = min(
                    1.0,
                    *(
                        cv2.contourArea(cv2.convexHull(points[keep]))
                        / max(1, sum(f["areas"].values()))
                        for points, f in [(src, a), (dst, b)]
                    ),
                )
    verified = len(supported) >= min_kinds
    return dict(
        evidence_scope="identifying_regions",
        identifying_features_verified=verified,
        supported_features=";".join(supported),
        matches=len(matched),
        inliers=count,
        inlier_ratio=round(ratio, 4),
        coverage=round(coverage, 4),
        candidate=verified
        and count >= min_inliers
        and ratio >= min_ratio
        and coverage >= min_coverage,
    )


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-size",
        type=int,
        help="Prepare a reproducible sample of sorted cards and a blank region sheet",
    )
    parser.add_argument("--classification", type=Path, default=base / "photo_classification.csv")
    parser.add_argument(
        "--manifest", type=Path, default=base / "outputs/duplicate_review/sample_manifest.csv"
    )
    parser.add_argument(
        "--regions", type=Path, default=base / "outputs/duplicate_review/identifying_regions.csv"
    )
    parser.add_argument("--media", type=Path, default=base / "media_clean")
    parser.add_argument(
        "--out", type=Path, default=base / "outputs/duplicate_review/identifying_feature_review"
    )
    parser.add_argument("--prepare-regions", action="store_true")
    parser.add_argument("--min-inliers", type=int, default=12)
    parser.add_argument("--min-ratio", type=float, default=0.6)
    parser.add_argument("--min-coverage", type=float, default=0.05)
    parser.add_argument("--min-kinds", type=int, choices=[1, 2, 3], default=2)
    args = parser.parse_args()
    if args.min_inliers < 4 or not 0 < args.min_ratio <= 1 or not 0 < args.min_coverage <= 1:
        parser.error("Invalid matching thresholds")
    fields = ["file", "KEY", "child_KEY", "photo_type"]
    if args.sample_size is not None:
        cards = [row for row in read(args.classification) if row["decision"] == "card"]
        if not 2 <= args.sample_size <= len(cards):
            parser.error(f"Choose between 2 and {len(cards)} sorted cards")
        photos = [
            {k: r[k] for k in fields} for r in random.Random(42).sample(cards, args.sample_size)
        ]
    else:
        photos = read(args.manifest)
    if len(photos) < 2 or any(not set(fields).issubset(row) for row in photos):
        parser.error("Provide at least two photos with file, KEY, child_KEY and photo_type columns")
    names = [r["file"] for r in photos]
    if len(set(names)) != len(names) or any(not n or Path(n).name != n or n == ".." for n in names):
        parser.error("Use unique photo filenames without directory paths")
    if args.prepare_regions or args.sample_size is not None:
        if args.regions.exists() or (args.sample_size is not None and args.manifest.exists()):
            parser.error("Choose fresh paths to preserve the existing review")
        args.regions.parent.mkdir(parents=True, exist_ok=True)
        if args.sample_size is not None:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            write(args.manifest, photos, fields)
        rows = [
            dict(file=r["file"], feature=k, x0="", y0="", x1="", y1="", reviewed="", notes="")
            for r in photos
            for k in sorted(KINDS)
        ]
        write(args.regions, rows, list(rows[0]))
        print(f"Prepared {len(photos)} photos in {args.regions}")
        return
    regions = load_regions(read(args.regions))
    if set(regions) - set(names):
        parser.error("Reviewed filenames must belong to the selected sample")
    if not regions:
        parser.error(
            "No reviewed identifying regions. Mark names/dates/annotations before matching; no whole-image fallback is allowed."
        )
    if args.out.exists():
        parser.error("Choose a new --out to preserve prior results")
    cv2.setRNGSeed(42)
    features = {
        r["file"]: extract(args.media / r["file"], regions.get(r["file"], [])) for r in photos
    }
    pairs = []
    for i, j in itertools.combinations(range(len(photos)), 2):
        a, b = photos[i], photos[j]
        fa, fb = features[a["file"]], features[b["file"]]
        evidence = compare(
            fa, fb, args.min_inliers, args.min_ratio, args.min_coverage, args.min_kinds
        )
        assessed = len(fa["descriptors"]) >= 4 and len(fb["descriptors"]) >= 4
        p = dict(
            pair_id=f"{i:03d}_{j:03d}",
            file_a=a["file"],
            file_b=b["file"],
            **evidence,
            assessment_status="assessed" if assessed else "insufficient_identifying_evidence",
            exact_pixels_or_file=False,
            same_child=bool(a["child_KEY"]) and a["child_KEY"] == b["child_KEY"],
            manual_label="",
            notes="",
        )
        for side, r in [("a", a), ("b", b)]:
            for field in ["KEY", "child_KEY", "photo_type"]:
                p[f"{field}_{side}"] = r[field]
        pairs.append(p)
    args.out.mkdir(parents=True)
    write(args.out / "pair_review.csv", pairs, list(pairs[0]))
    write(args.out / "sample_manifest.csv", photos, list(photos[0]))
    write(args.out / "regions_used.csv", read(args.regions), list(read(args.regions)[0]))
    (args.out / "run.json").write_text(
        json.dumps(
            dict(
                method="reviewed_identifying_regions",
                photos=len(photos),
                pairs=len(pairs),
                candidates=sum(p["candidate"] for p in pairs),
                min_kinds=args.min_kinds,
                min_inliers=args.min_inliers,
                min_ratio=args.min_ratio,
                min_coverage=args.min_coverage,
                thresholds_calibrated=False,
            ),
            indent=2,
        )
    )
    print(
        f"Wrote {len(pairs)} pairs to {args.out}. Insufficient evidence is not a confirmed nonduplicate."
    )


if __name__ == "__main__":
    main()
