import argparse
import csv
import itertools
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def key(a, b):
    return tuple(sorted((a, b)))


def score(pair, limits):
    if pair.get("evidence_scope") == "identifying_regions":
        if (
            pair.get("assessment_status") != "assessed"
            or pair.get("identifying_features_verified", "").lower() != "true"
        ):
            return 0.0
    elif pair["exact_pixels_or_file"].lower() == "true":
        return 10.0
    return min(
        float(pair[field]) / limit
        for field, limit in zip(("inliers", "inlier_ratio", "coverage"), limits)
    )


def complete_link(names, scores):
    groups = [tuple([n]) for n in sorted(names)]
    while True:
        best = None
        for i, a in enumerate(groups):
            for j in range(i + 1, len(groups)):
                strength = min(scores.get(key(x, y), 0.0) for x in a for y in groups[j])
                if strength >= 1 and (best is None or strength > best[0]):
                    best = strength, i, j
        if best is None:
            break
        _, i, j = best
        merged = tuple(sorted(groups[i] + groups[j]))
        groups = [g for n, g in enumerate(groups) if n not in (i, j)] + [merged]
        groups.sort()
    return sorted(groups, key=lambda g: (-len(g), g))


def render_page(title, subtitle, rows, media):
    cols = min(3, len(rows))
    page = Image.new(
        "RGB", (max(1600, cols * 800), 160 + math.ceil(len(rows) / cols) * 780), "white"
    )
    draw = ImageDraw.Draw(page)
    draw.text((20, 18), title, fill="black", font=ImageFont.load_default(size=32))
    draw.text((20, 70), subtitle, fill="black", font=ImageFont.load_default(size=22))
    draw.text(
        (20, 105),
        "Confirm using handwriting, names, dates and document marks; shared templates are insufficient.",
        fill="black",
        font=ImageFont.load_default(size=22),
    )
    for i, row in enumerate(rows):
        x, y = 20 + i % cols * 800, 160 + i // cols * 780
        draw.text((x, y), row["file"], fill="black", font=ImageFont.load_default(size=25))
        draw.text(
            (x, y + 35),
            f"{row['group_id']} | {row['photo_type']}",
            fill="black",
            font=ImageFont.load_default(size=22),
        )
        with Image.open(media / row["file"]) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
            im.thumbnail((760, 680))
            page.paste(im, (x + (760 - im.width) // 2, y + 75 + (680 - im.height) // 2))
    return page


def save_pdf(path, pages):
    if pages:
        pages[0].save(path, save_all=True, append_images=pages[1:], resolution=150)


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Complete-link duplicate groups plus separate possible connections."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=base / "outputs/duplicate_review/identifying_feature_review/pair_review.csv",
    )
    parser.add_argument("--media", type=Path, default=base / "media_clean")
    parser.add_argument(
        "--out", type=Path, default=base / "outputs/duplicate_review/identifying_feature_groups"
    )
    parser.add_argument(
        "--previous-photos",
        type=Path,
        default=base / "outputs/duplicate_review/grouped_review/photo_review.csv",
    )
    parser.add_argument(
        "--pair-labels", type=Path, default=base / "outputs/duplicate_review/manual_review.csv"
    )
    parser.add_argument("--strong-inliers", type=int, default=40)
    parser.add_argument("--strong-ratio", type=float, default=0.65)
    parser.add_argument("--strong-coverage", type=float, default=0.12)
    parser.add_argument("--possible-inliers", type=int, default=20)
    parser.add_argument("--possible-ratio", type=float, default=0.4)
    parser.add_argument("--possible-coverage", type=float, default=0.08)
    args = parser.parse_args()
    strong = (args.strong_inliers, args.strong_ratio, args.strong_coverage)
    possible = (args.possible_inliers, args.possible_ratio, args.possible_coverage)
    if (
        any(p <= 0 or s < p for s, p in zip(strong, possible))
        or max(args.strong_ratio, args.strong_coverage) > 1
    ):
        parser.error("Thresholds must be positive, strong >= possible, and ratios/coverage <= 1.")
    if args.out.exists():
        parser.error("Choose a new --out; existing reviews will not be overwritten.")
    pairs = read_csv(args.csv)
    if not pairs:
        parser.error("No photo pairs in input.")
    names = sorted({p[f"file_{s}"] for p in pairs for s in ("a", "b")})
    if len({key(p["file_a"], p["file_b"]) for p in pairs}) != len(pairs):
        parser.error("Input contains repeated photo pairs.")
    scores = {key(p["file_a"], p["file_b"]): score(p, strong) for p in pairs}
    groups = complete_link(names, scores)
    assignment = {n: f"G{i:03d}" for i, g in enumerate(groups, 1) for n in g}
    previous = (
        {r["file"]: r for r in read_csv(args.previous_photos)}
        if args.previous_photos.exists()
        else {}
    )
    labels = (
        {r["pair_id"]: r for r in read_csv(args.pair_labels)} if args.pair_labels.exists() else {}
    )
    metadata = {}
    for p in pairs:
        for s in ("a", "b"):
            n = p[f"file_{s}"]
            metadata[n] = dict(
                file=n,
                group_id=assignment[n],
                child_KEY=p.get(f"child_KEY_{s}", ""),
                photo_type=p.get(f"photo_type_{s}", ""),
                manual_document_id=previous.get(n, {}).get("manual_document_id", ""),
                notes=previous.get(n, {}).get("notes", ""),
            )
    group_rows, photos, connections, audit, group_pages, suggestion_pages = [], [], [], [], [], []
    singleton_pages = []
    args.out.mkdir(parents=True)
    for i, group in enumerate(groups, 1):
        gid = assignment[group[0]]
        status = "candidate_group" if len(group) > 1 else "ungrouped"
        target_pages = group_pages if len(group) > 1 else singleton_pages
        pdf_file = "groups.pdf" if len(group) > 1 else "ungrouped.pdf"
        page_number = len(target_pages) + 1
        internal = [scores[key(a, b)] for a, b in itertools.combinations(group, 2)]
        group_rows.append(
            dict(
                group_id=gid,
                photos=len(group),
                status=status,
                pdf_file=pdf_file,
                pdf_page=page_number,
                minimum_evidence_score=round(min(internal), 4) if internal else "",
                manual_decision="",
                notes="",
            )
        )
        rows = [dict(metadata[n], pdf_file=pdf_file, pdf_page=page_number) for n in group]
        photos.extend(rows)
        target_pages.append(
            render_page(
                f"{gid} | {len(group)} photos | Page {page_number}",
                f"{status}: every internal pair passes the strong threshold; human confirmation required."
                if len(group) > 1
                else "Ungrouped photo: may still have possible connections.",
                rows,
                args.media,
            )
        )
    for p in pairs:
        a, b = p["file_a"], p["file_b"]
        strength = scores[key(a, b)]
        level = "strong" if strength >= 1 else "possible" if score(p, possible) >= 1 else "weak"
        together = assignment[a] == assignment[b]
        label = labels.get(p["pair_id"], {}).get("manual_label", p.get("manual_label", ""))
        audit.append(
            dict(
                pair_id=p["pair_id"],
                file_a=a,
                file_b=b,
                group_a=assignment[a],
                group_b=assignment[b],
                evidence_level=level,
                evidence_score=round(strength, 4),
                grouped=together,
                original_candidate=p["candidate"],
                manual_label=label,
            )
        )
        if not together and level != "weak":
            connections.append(
                dict(
                    pair_id=p["pair_id"],
                    group_a=assignment[a],
                    group_b=assignment[b],
                    file_a=a,
                    file_b=b,
                    evidence_level=level,
                    evidence_score=round(strength, 4),
                    manual_label=label,
                    notes=labels.get(p["pair_id"], {}).get("notes", p.get("notes", "")),
                )
            )
    connections.sort(key=lambda r: (-r["evidence_score"], r["pair_id"]))
    for i, row in enumerate(connections, 1):
        row["suggestion_pdf_page"] = i
        suggestion_pages.append(
            render_page(
                f"Possible connection {row['pair_id']} | Page {i}",
                f"{row['group_a']} to {row['group_b']} | {row['evidence_level']} pair evidence; groups kept separate.",
                [metadata[row["file_a"]], metadata[row["file_b"]]],
                args.media,
            )
        )
    save_pdf(args.out / "groups.pdf", group_pages)
    save_pdf(args.out / "ungrouped.pdf", singleton_pages)
    save_pdf(args.out / "possible_connections.pdf", suggestion_pages)
    write_csv(args.out / "photo_review.csv", photos, list(photos[0]))
    write_csv(args.out / "group_review.csv", group_rows, list(group_rows[0]))
    connection_fields = [
        "pair_id",
        "group_a",
        "group_b",
        "file_a",
        "file_b",
        "evidence_level",
        "evidence_score",
        "manual_label",
        "notes",
        "suggestion_pdf_page",
    ]
    write_csv(args.out / "possible_connections.csv", connections, connection_fields)
    write_csv(args.out / "pair_audit.csv", audit, list(audit[0]))
    report = dict(
        algorithm="agglomerative complete-link; merge highest minimum cross-pair evidence first",
        score="minimum of inliers/threshold, inlier_ratio/threshold, coverage/threshold; exact copies score 10; not a probability",
        strong_thresholds=strong,
        possible_thresholds=possible,
        thresholds_calibrated=False,
        photos=len(names),
        candidate_groups=sum(len(g) > 1 for g in groups),
        singletons=sum(len(g) == 1 for g in groups),
        possible_connections=len(connections),
        grouped_pairs=sum(r["grouped"] for r in audit),
        benchmarks={},
    )
    for mode in ("original_candidate", "grouped"):
        selected = [
            r for r in audit if (r[mode] if mode == "grouped" else r[mode].lower() == "true")
        ]
        correct = sum(r["manual_label"] == "same_document" for r in selected)
        wrong = sum(r["manual_label"] == "different_document" for r in selected)
        report["benchmarks"][mode] = dict(
            correct=correct,
            incorrect=wrong,
            unresolved=len(selected) - correct - wrong,
            precision_resolved=correct / (correct + wrong) if correct + wrong else None,
        )
    (args.out / "run.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
