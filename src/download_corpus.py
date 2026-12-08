#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 0: builds the per-category input files of the pipeline from the Amazon Reviews 2023
release of the McAuley Lab on the Hugging Face Hub.

For each category the script
  1. downloads the user-item pairs of the official 5-core benchmark
     (benchmark/5core/rating_only/<category>.csv);
  2. keeps the raw reviews (raw_review_<category>) whose (user_id, parent_asin) pair is in the
     5-core benchmark, one review per pair (the first one in the release order);
  3. attaches the item metadata (raw_meta_<category>): title (renamed product_title), price,
     categories (joined with " > "), average_rating, and rating_number;
  4. writes data/Product_<category>.csv, the input of stage 1 in build_scenarios.py.

The full raw review files are large (tens of gigabytes for Clothing, Shoes and Jewelry and for
Electronics), so the reviews are processed in chunks of three million rows, and the filtered
reviews are checkpointed to disk so that an interrupted run can resume.

The release is loaded with a dataset loading script, so the 'datasets' package must be a version
that still supports trust_remote_code (the version listed in requirements.txt).

Usage (from the repository root):
    python src/download_corpus.py                                  # all four categories
    python src/download_corpus.py --category Electronics
    python src/download_corpus.py --cache-dir D:/Cache_HuggingFace_Amazon

Author:  Andy Supriyadi (andy.supriyadi@staff.uns.ac.id)
License: MIT
"""
import argparse
import gc
import os
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
DATA_DIR = PROJECT_DIR / "data"

CATEGORIES = ["Clothing_Shoes_and_Jewelry", "Electronics", "Sports_and_Outdoors",
              "Tools_and_Home_Improvement"]
REPO = "McAuley-Lab/Amazon-Reviews-2023"
FIVE_CORE_URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
                 "resolve/main/benchmark/5core/rating_only/{category}.csv")
REVIEW_CHUNK = 3_000_000
META_CHUNK = 1_000_000
META_COLS = ["parent_asin", "title", "price", "categories", "average_rating", "rating_number"]


def filter_reviews(pairs, chunks):
    """Keeps the reviews whose (user_id, parent_asin) pair is in the 5-core benchmark, one per pair."""
    import pandas as pd
    parts = [pd.merge(pairs, chunk, on=["user_id", "parent_asin"], how="inner")
             .drop_duplicates(subset=["user_id", "parent_asin"]) for chunk in chunks]
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset=["user_id", "parent_asin"])


def select_metadata(chunks, items):
    """Metadata of the given items, with the title renamed and the category path joined."""
    import pandas as pd
    parts = []
    for chunk in chunks:
        if "parent_asin" in chunk.columns:
            chunk = chunk[chunk["parent_asin"].isin(items)]
        chunk = chunk[[c for c in META_COLS if c in chunk.columns]]
        if "title" in chunk.columns:
            chunk = chunk.rename(columns={"title": "product_title"})
        if "categories" in chunk.columns:
            chunk = chunk.assign(categories=chunk["categories"].apply(
                lambda x: " > ".join(x) if isinstance(x, (list, tuple)) else x))
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset=["parent_asin"])


def hf_chunks(dataset, size):
    """Yields a Hugging Face dataset as pandas DataFrames of at most size rows."""
    import pandas as pd
    for i in range(0, len(dataset), size):
        chunk = pd.DataFrame(dataset[i: i + size])
        print(f"      rows {i:,} to {min(i + size, len(dataset)):,}")
        yield chunk
        gc.collect()


def build_category(category, cache_dir, overwrite=False):
    import pandas as pd
    from datasets import DownloadConfig, load_dataset

    out = DATA_DIR / f"Product_{category}.csv"
    checkpoint = DATA_DIR / f"TEMP_FILTERED_{category}.csv"
    if out.exists() and not overwrite:
        print(f"  {out.name} exists, skipped (use --overwrite to rebuild).")
        return
    t0 = time.time()
    config = DownloadConfig(max_retries=20)

    print("  1/4 5-core benchmark pairs")
    pairs = pd.read_csv(FIVE_CORE_URL.format(category=category))[["user_id", "parent_asin"]]
    pairs = pairs.drop_duplicates()
    print(f"      {len(pairs):,} pairs")

    print("  2/4 raw reviews")
    if checkpoint.exists():
        reviews = pd.read_csv(checkpoint)
        print(f"      resumed from checkpoint: {len(reviews):,} reviews")
    else:
        raw = load_dataset(REPO, f"raw_review_{category}", trust_remote_code=True,
                           cache_dir=cache_dir, download_config=config)["full"]
        reviews = filter_reviews(pairs, hf_chunks(raw, REVIEW_CHUNK))
        reviews.to_csv(checkpoint, index=False)
        del raw
        print(f"      {len(reviews):,} reviews kept")

    print("  3/4 item metadata")
    meta_raw = load_dataset(REPO, f"raw_meta_{category}", split="full", trust_remote_code=True,
                            cache_dir=cache_dir, download_config=config)
    meta = select_metadata(hf_chunks(meta_raw, META_CHUNK), set(reviews["parent_asin"].unique()))
    del meta_raw
    print(f"      {len(meta):,} items with metadata")

    print("  4/4 joining reviews and metadata")
    full = pd.merge(reviews, meta, on="parent_asin", how="left")
    full.insert(0, "source_category", category)
    full.to_csv(out, index=False)
    checkpoint.unlink(missing_ok=True)
    print(f"      {out.name}: {len(full):,} rows, {full['user_id'].nunique():,} users, "
          f"{full['parent_asin'].nunique():,} items ({(time.time() - t0) / 60:.1f} min)")


def main():
    ap = argparse.ArgumentParser(description="Stage 0: per-category input files from Amazon Reviews 2023.")
    ap.add_argument("--category", choices=CATEGORIES, help="one category (default: all four)")
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache folder")
    ap.add_argument("--overwrite", action="store_true", help="rebuild existing Product_*.csv files")
    args = ap.parse_args()
    if args.cache_dir:
        for var in ("HF_HOME", "HF_DATASETS_CACHE", "HF_MODULES_CACHE"):
            os.environ[var] = args.cache_dir
    DATA_DIR.mkdir(exist_ok=True)
    for category in ([args.category] if args.category else CATEGORIES):
        print(category)
        build_category(category, args.cache_dir, args.overwrite)


if __name__ == "__main__":
    main()
