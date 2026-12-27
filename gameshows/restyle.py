"""Validate, preview or apply editorial formatting without renaming attachments."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from shutil import copy2
from .corpus import Episode, encode
from .dataset import DATA, WORK
from .typography import format_row
from .video import load


def migrate(root, backup, apply=False):
    counts = Counter()
    changes = []
    for path in sorted(root.glob("[0-9]*/questions.json")):
        rows = load(path)
        Episode.validate_python(rows)
        counts["files"] += 1
        counts["questions"] += len(rows)
        # Editions with recorded voice are already curated in the new editor.
        if any("voice" in r["question"] for r in rows):
            continue
        changed = False
        for i, row in enumerate(rows, 1):
            if row["index"] != i:
                raise ValueError(f"{path} index {i}")
            before = encode(row)
            format_row(row)
            if before != encode(row):
                changed = True
                counts["changed_rows"] += 1
        if changed:
            Episode.validate_python(rows)
            changes.append((path, path.stat().st_mtime_ns, encode(rows)))
    counts["changed_files"] = len(changes)
    if apply and changes:
        backup.mkdir(parents=True, exist_ok=False)
        for path, _, _ in changes:
            target = backup / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, target)
        for path, stamp, data in changes:
            if path.stat().st_mtime_ns != stamp:
                raise ValueError(f"Changed during migration: {path}")
            temp = path.with_suffix(".json.restyle")
            with temp.open("xb") as out:
                out.write(data)
            temp.replace(path)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    backup = WORK / "backups" / datetime.now().strftime("restyle-%Y%m%d-%H%M%S")
    print(migrate(DATA, backup, args.apply))
    if args.apply:
        print(backup)
