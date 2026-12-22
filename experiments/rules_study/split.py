"""Subject-level split. Every subject belongs to exactly one group."""

import json
import re
from pathlib import Path

from .config import DATASET_DIR, MIXED_DIR, NORMAL_DIR, SPLIT_PATH

# train: normal only (reserved for a later model); val: study; test: unseen.
SUBJECT_SPLIT: dict[str, list[int]] = {
    "train": [4, 5, 6, 11, 13],
    "val": [1, 9, 12, 14],
    "test": [2, 3, 7, 8, 10],
}


def subject_of(path: str | Path) -> int:
    """Subject id from a session file name (``1_3.csv`` and ``7.csv`` -> 1, 7)."""
    m = re.match(r"(\d+)", Path(path).name)
    if m is None:
        raise ValueError(f"Cannot parse subject id from {path}")
    return int(m.group(1))


def group_of_subject(split: dict[str, list[int]] | None = None) -> dict[int, str]:
    """Invert the split to ``subject -> group``; raise on overlap."""
    split = split or SUBJECT_SPLIT
    mapping: dict[int, str] = {}
    for group, subjects in split.items():
        for s in subjects:
            if s in mapping:
                raise ValueError(f"Subject {s} is in both {mapping[s]} and {group}")
            mapping[s] = group
    return mapping


def discover_files() -> list[dict]:
    """List every session CSV (normal and mixed, including subject folders)."""
    files = []
    for source, root in (("normal", NORMAL_DIR), ("mixed", MIXED_DIR)):
        for p in sorted(root.rglob("*.csv")):
            files.append({"source": source, "path": p, "subject": subject_of(p)})
    return files


def assign_files(split: dict[str, list[int]] | None = None) -> list[dict]:
    """Attach the group to every discovered file; every subject must be assigned."""
    mapping = group_of_subject(split)
    files = discover_files()
    unassigned = {f["subject"] for f in files} - set(mapping)
    if unassigned:
        raise ValueError(f"Subjects without a group: {sorted(unassigned)}")
    for f in files:
        f["group"] = mapping[f["subject"]]
    return files


def write_split(path: Path = SPLIT_PATH) -> dict:
    """Persist the split and the files per group (relative to dataset/raw)."""
    files = assign_files()
    info = {
        "subjects": SUBJECT_SPLIT,
        "files": {
            g: sorted(
                str(f["path"].relative_to(DATASET_DIR))
                for f in files
                if f["group"] == g
            )
            for g in SUBJECT_SPLIT
        },
    }
    path.write_text(json.dumps(info, indent=2) + "\n")
    return info
