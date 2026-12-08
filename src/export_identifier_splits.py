#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exports licence-safe, identifier-level versions of the scenario train/test splits.

The original scenario files contain review text and product titles taken from the Amazon
Reviews 2023 corpus. Redistributing that text publicly may conflict with the dataset's terms of
use, so this script keeps only the identifiers and fields needed to reproduce the splits
(user_id, parent_asin, rating, timestamp, category_label, negative_samples) and drops all
free-text columns. Text can be re-attached from the official corpus by (user_id, parent_asin,
timestamp).

Outputs (in scenarios_public/):
    <scenario>_{train,test}.csv   identifier-level splits
    MANIFEST.csv                  rows, columns kept/dropped, size, and SHA-256 checksums of
                                  both the public file and the original file (so a rebuilt
                                  file can be verified against the original)

Author:  Andy Supriyadi (andy.supriyadi@staff.uns.ac.id)
License: MIT
"""
import hashlib
from pathlib import Path
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
SRC_DIR = PROJECT_DIR / "scenarios"
DST_DIR = PROJECT_DIR / "scenarios_public"
DST_DIR.mkdir(exist_ok=True)

ID_COLS = ["user_id", "parent_asin", "rating", "timestamp", "category_label", "negative_samples"]
GITHUB_LIMIT_MB = 95          # GitHub rejects files above 100 MB; keep a margin


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = sorted(SRC_DIR.glob("scenario_*_train.csv")) + sorted(SRC_DIR.glob("scenario_*_test.csv"))
    if not files:
        print(f"[!] No scenario files found in {SRC_DIR}")
        return
    manifest = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        keep = [c for c in ID_COLS if c in df.columns]
        drop = [c for c in df.columns if c not in keep]
        out = DST_DIR / f.name
        df[keep].to_csv(out, index=False)
        size_mb = out.stat().st_size / 2**20
        manifest.append({"file": f.name, "rows": len(df), "columns_kept": ";".join(keep),
                         "columns_dropped": ";".join(drop), "size_MB": round(size_mb, 2),
                         "sha256_public": sha256(out), "sha256_original": sha256(f)})
        flag = "  <-- too large for GitHub, upload to Zenodo instead" if size_mb > GITHUB_LIMIT_MB else ""
        print(f"{f.name:32s} rows={len(df):>9,}  {size_mb:7.1f} MB{flag}")
        print(f"    kept   : {keep}")
        print(f"    dropped: {drop}")
        expected = ID_COLS if f.name.endswith("_test.csv") else [c for c in ID_COLS if c != "negative_samples"]
        missing = [c for c in expected if c not in df.columns]
        if missing:
            print(f"    [!] expected column(s) not found: {missing}")

    pd.DataFrame(manifest).to_csv(DST_DIR / "MANIFEST.csv", index=False)
    print(f"\nSaved to {DST_DIR} (with MANIFEST.csv).")
    print("Send the 'dropped' column list above to your collaborator/reviewer notes: those are the")
    print("fields that must be re-attached from the official corpus to rebuild the full files.")


if __name__ == "__main__":
    main()
