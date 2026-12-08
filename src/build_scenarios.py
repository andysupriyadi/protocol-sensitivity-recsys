#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Builds the full scenario files in scenarios/ from the Amazon Reviews 2023 corpus.

The scenarios are built in two stages. Stage 1 reduces each category to a per-category file,
research_<category>.csv: an iterative 10-core filter on the user-item interactions, a random
sample of 10,000 qualifying users (seed 42), extraction of all their interactions with the
retained items, and removal of items left with fewer than three interactions. Stage 2 combines these files
into the nested two-, three-, and four-category scenarios, holds out each user's last interaction
by timestamp as the test instance (users with a single interaction stay in training), and draws
99 negatives per test instance uniformly from the scenario's item catalogue, excluding every item
in the user's training or test history (seed 42).

Three modes are available.

restore (default when scenarios_public/ holds the released splits)
    Reads the identifier-level splits in scenarios_public/ and re-attaches the review text,
    product title, and category path from the corpus files in data/, joining on
    (user_id, parent_asin, timestamp). The users, items, ratings, timestamps, train-test
    assignment, and sampled negatives are taken unchanged from the released files, so the
    rebuilt splits are the ones used in the article. After writing, the script projects each
    rebuilt file back to its identifier columns and compares the SHA-256 checksum with the one
    recorded in scenarios_public/MANIFEST.csv.

research
    Runs stage 2 on existing research_<category>.csv files. Given the per-category files used in
    the article, it writes byte-identical scenario files, which is checked against the
    sha256_original column of MANIFEST.csv.

fresh
    Runs stage 1 and then stage 2, starting from Product_<category>.csv in --data-dir: the
    category's 5-core reviews joined with the item metadata on parent_asin, with the columns
    user_id, parent_asin, rating, title, text, timestamp, helpful_vote, verified_purchase,
    product_title, price, categories, average_rating, and rating_number. The user sample depends
    on the row order of these files, so identical input files give identical scenarios.

Expected input in --data-dir (default data/), for each category key below:
    restore:  <key>.jsonl[.gz] or <key>.csv[.gz]             reviews with a 'text' column
              meta_<key>.jsonl[.gz] or meta_<key>.csv[.gz]   item metadata (title, categories)
    fresh:    Product_<key>.csv                              written by src/download_corpus.py
The file names follow the McAuley Lab release, e.g. Electronics.jsonl and
meta_Electronics.jsonl.

Usage (from the repository root):
    python src/build_scenarios.py                 # restore if released splits exist, else fresh
    python src/build_scenarios.py --mode restore
    python src/build_scenarios.py --mode research --research-dir research_dataset
    python src/build_scenarios.py --mode fresh [--users-per-category 10000] [--k-core 10]
    python src/build_scenarios.py --out scenarios_rebuilt   # write elsewhere, e.g. to compare
    python src/build_scenarios.py --data-dir "D:/amazon/2023"   # corpus outside data/

Existing files in the output folder are never overwritten unless --overwrite is given.

Author:  Andy Supriyadi (andy.supriyadi@staff.uns.ac.id)
License: MIT
"""
import argparse
import hashlib
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
DATA_DIR = PROJECT_DIR / "data"
OUT_DIR = PROJECT_DIR / "scenarios"
PUBLIC_DIR = PROJECT_DIR / "scenarios_public"

# Corpus file key -> category_label used in the scenario files
CATEGORIES = {
    "Clothing_Shoes_and_Jewelry": "Clothing",
    "Electronics": "Electronics",
    "Sports_and_Outdoors": "Sports",
    "Tools_and_Home_Improvement": "Tools",
}
SCENARIOS = {
    "scenario_2cat": ["Clothing_Shoes_and_Jewelry", "Electronics"],
    "scenario_3cat": ["Clothing_Shoes_and_Jewelry", "Electronics", "Sports_and_Outdoors"],
    "scenario_4cat": ["Clothing_Shoes_and_Jewelry", "Electronics", "Sports_and_Outdoors",
                      "Tools_and_Home_Improvement"],
}
# Training interactions reported in the article (Section 3.2), used as a check in fresh mode
REPORTED_TRAIN_ROWS = {"scenario_2cat": 177_959, "scenario_3cat": 321_102, "scenario_4cat": 433_169}

K_CORE = 10
USERS_PER_CATEGORY = 10_000
N_NEG = 99
RANDOM_SEED = 42
CHUNKSIZE = 1_000_000

KEY = ["user_id", "parent_asin", "timestamp"]
ID_COLS = ["user_id", "parent_asin", "rating", "timestamp", "category_label", "negative_samples"]
TEXT_COLS = ["text", "product_title", "categories"]


# ---------------------------------------------------------------- corpus readers
def find_file(stem):
    for ext in (".jsonl", ".jsonl.gz", ".csv", ".csv.gz"):
        p = DATA_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def iter_chunks(path, columns):
    """Yields DataFrame chunks of the requested columns (missing columns are created empty)."""
    if ".jsonl" in path.name:
        reader = pd.read_json(path, lines=True, chunksize=CHUNKSIZE, dtype=False,
                              convert_dates=False, keep_default_dates=False)
    else:
        reader = pd.read_csv(path, chunksize=CHUNKSIZE, dtype=str, keep_default_na=False,
                             low_memory=False)
    for chunk in reader:
        chunk.columns = [str(c).strip().lower() for c in chunk.columns]
        for c in columns:
            if c not in chunk.columns:
                chunk[c] = ""
        yield chunk[columns]


def iter_chunks_header(path):
    """Yields the lower-cased column names of a corpus file without reading it whole."""
    if ".jsonl" in path.name:
        first = next(pd.read_json(path, lines=True, chunksize=1, dtype=False,
                                  convert_dates=False, keep_default_dates=False))
    else:
        first = pd.read_csv(path, nrows=0)
    yield [str(c).strip().lower() for c in first.columns]


def normalise_keys(df):
    df["user_id"] = df["user_id"].astype(str)
    df["parent_asin"] = df["parent_asin"].astype(str)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").astype("Int64")
    return df.dropna(subset=["timestamp"]).astype({"timestamp": "int64"})


def category_path(value):
    """Turns the corpus 'categories' field (a list in JSONL, a string in CSV) into plain text."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return " | ".join(str(v) for v in value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def read_review_text(cat_key, keys=None):
    """Review text for one category, optionally restricted to a set of (user, item, time) keys."""
    path = find_file(cat_key)
    if path is None:
        raise FileNotFoundError(f"No review file for {cat_key} in {DATA_DIR}")
    header = next(iter_chunks_header(path))
    if "text" not in header:
        raise SystemExit(f"[!] {path.name} has no 'text' column (columns: {header}). This looks like a\n"
                         "    rating-only file. Use the full review files (<category>.jsonl[.gz]) and the\n"
                         "    metadata files (meta_<category>.jsonl[.gz]) of Amazon Reviews 2023.")
    parts, n, t0 = [], 0, time.time()
    cols = KEY + ["rating"] + TEXT_COLS          # product_title/categories are used if present
    for chunk in iter_chunks(path, cols):
        chunk = normalise_keys(chunk)
        if keys is not None:
            chunk = chunk.merge(keys, on=KEY, how="inner")
        parts.append(chunk)
        n += CHUNKSIZE
        print(f"    {path.name}: {n:,} rows read ({time.time() - t0:.0f}s)", end="\r")
    print()
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    for c in TEXT_COLS:
        df[c] = df[c].fillna("").astype(str)
    return df


def read_item_metadata(cat_key, items):
    """Product title and category path for the given items; empty strings if no metadata file."""
    path = find_file(f"meta_{cat_key}")
    if path is None:
        print(f"    [!] no metadata file for {cat_key}; using any product_title/categories columns in the review file")
        return pd.DataFrame(columns=["parent_asin", "product_title", "categories"])
    parts = []
    for chunk in iter_chunks(path, ["parent_asin", "title", "categories"]):
        chunk["parent_asin"] = chunk["parent_asin"].astype(str)
        chunk = chunk[chunk["parent_asin"].isin(items)]
        if len(chunk):
            parts.append(pd.DataFrame({"parent_asin": chunk["parent_asin"].values,
                                       "product_title": chunk["title"].fillna("").astype(str).values,
                                       "categories": [category_path(v) for v in chunk["categories"]]}))
    meta = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["parent_asin", "product_title", "categories"])
    return meta.drop_duplicates("parent_asin", keep="first")


# ---------------------------------------------------------------- helpers
def fill_from_meta(df):
    """Uses the metadata file's title and category path where the review file has none."""
    for c in ("product_title", "categories"):
        own = df[c].fillna("").astype(str) if c in df.columns else ""
        meta = df.pop(f"{c}_meta").fillna("").astype(str) if f"{c}_meta" in df.columns else ""
        df[c] = own.where(own != "", meta) if isinstance(own, pd.Series) else meta
    return df


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def public_projection_hash(path):
    """Checksum of a scenario file reduced to its identifier columns, computed exactly as
    export_identifier_splits.py computes sha256_public."""
    df = pd.read_csv(path, low_memory=False)
    keep = [c for c in ID_COLS if c in df.columns]
    buf = io.StringIO()
    df[keep].to_csv(buf, index=False)
    return sha256_bytes(buf.getvalue().encode("utf-8"))


# ---------------------------------------------------------------- restore mode
def check_output(names, overwrite):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clash = [n for n in names if (OUT_DIR / n).exists()]
    if clash and not overwrite:
        raise SystemExit(f"[!] {OUT_DIR} already contains {len(clash)} scenario file(s), e.g. {clash[0]}.\n"
                         "    Use --out <folder> to write elsewhere, or --overwrite to replace them.")


def restore(overwrite=False):
    files = sorted(PUBLIC_DIR.glob("scenario_*_train.csv")) + sorted(PUBLIC_DIR.glob("scenario_*_test.csv"))
    if not files:
        raise SystemExit(f"[!] No released splits in {PUBLIC_DIR}; run with --mode fresh.")
    manifest_path = PUBLIC_DIR / "MANIFEST.csv"
    manifest = pd.read_csv(manifest_path).set_index("file") if manifest_path.exists() else None

    # Released files are read as text so that every value is written back unchanged.
    check_output([f.name for f in files], overwrite)
    public = {f.name: pd.read_csv(f, dtype=str, keep_default_na=False) for f in files}
    keys = pd.concat([normalise_keys(d[KEY].copy()) for d in public.values()]).drop_duplicates()
    items = set(keys["parent_asin"])
    print(f"Released splits: {len(files)} files, {len(keys):,} distinct (user, item, time) keys, "
          f"{len(items):,} items")

    text_parts, meta_parts = [], []
    for cat_key in CATEGORIES:
        print(f"  Reading {cat_key} ...")
        text_parts.append(read_review_text(cat_key, keys)[KEY + TEXT_COLS])
        meta_parts.append(read_item_metadata(cat_key, items))
    text = pd.concat(text_parts, ignore_index=True).drop_duplicates(KEY, keep="first")
    meta = pd.concat(meta_parts, ignore_index=True).drop_duplicates("parent_asin", keep="first")

    all_ok = True
    for name, pub in public.items():
        k = normalise_keys(pub[KEY].copy())
        add = k.merge(text, on=KEY, how="left").merge(meta, on="parent_asin", how="left",
                                                     suffixes=("", "_meta"))
        missing_text = int(add["text"].isna().sum())     # key absent from the corpus files
        add = fill_from_meta(add)
        missing_meta = int((add["product_title"] == "").sum())
        out = pub.copy()
        for c in TEXT_COLS:
            out[c] = add[c].fillna("").values
        cols = [c for c in pub.columns if c != "negative_samples"] + TEXT_COLS + \
               (["negative_samples"] if "negative_samples" in pub.columns else [])
        path = OUT_DIR / name
        out[cols].to_csv(path, index=False)

        recomputed = public_projection_hash(path)
        expected = manifest.loc[name, "sha256_public"] if manifest is not None and name in manifest.index \
            else sha256_file(PUBLIC_DIR / name)
        ok = recomputed == expected
        all_ok &= ok and missing_text == 0
        print(f"  {name:28s} rows={len(out):>8,}  missing text={missing_text:,}  "
              f"missing metadata={missing_meta:,}  identifier checksum {'OK' if ok else 'MISMATCH'}")

    print()
    if all_ok:
        print("All rebuilt files reproduce the released splits.")
    else:
        print("[!] Some keys were not found in the corpus files or a checksum differs. Check that")
        print("    data/ holds the full Amazon Reviews 2023 files for the four categories.")
    print("The full-file checksum (sha256_original in MANIFEST.csv) may still differ, because the")
    print("text fields are re-extracted from the corpus; the evaluation uses only the identifier")
    print("columns, the review text, the product title, and the category path.")


# ---------------------------------------------------------------- research mode (stage 2)
# Category label -> name of the per-category file written by stage 1
RESEARCH_FILES = {label: f"research_{key}.csv" for key, label in CATEGORIES.items()}


def temporal_leave_last_out(df):
    """Each user's last interaction by timestamp becomes the test instance; the rest is training.
    Users with a single interaction stay in the training set only."""
    df_sorted = df.sort_values(["user_id", "timestamp"])
    counts = df_sorted.groupby("user_id").cumcount(ascending=False)   # 0 = the user's last interaction
    is_last = counts == 0
    user_total = df_sorted.groupby("user_id")["user_id"].transform("count")
    is_test = is_last & (user_total >= 2)
    return df_sorted[~is_test].copy(), df_sorted[is_test].copy()


def generate_negative_samples(test_df, all_items, user_interacted_items, n_neg=N_NEG, seed=RANDOM_SEED):
    """For each test row, n_neg items drawn uniformly from the scenario's item catalogue, excluding
    every item the user interacted with (training or test)."""
    rng = np.random.default_rng(seed)
    all_items_arr = np.array(all_items)
    neg_samples = []
    for _, row in test_df.iterrows():
        interacted = user_interacted_items.get(row["user_id"], set())
        candidates = np.setdiff1d(all_items_arr, np.array(list(interacted)), assume_unique=False)
        if len(candidates) < n_neg:
            sampled = candidates
        else:
            sampled = rng.choice(candidates, size=n_neg, replace=False)
        neg_samples.append(list(sampled))
    return neg_samples


def build_from_research(research_dir, overwrite=False):
    """Stage 2: combines the per-category files into the nested scenarios, applies the per-user
    temporal leave-last-out split, and samples the negatives. This is the procedure that produced
    the files used in the article."""
    names = [f"{s}_{p}.csv" for s in SCENARIOS for p in ("train", "test")]
    check_output(names, overwrite)
    print(f"Per-category files: {research_dir}")
    manifest_path = PUBLIC_DIR / "MANIFEST.csv"
    manifest = pd.read_csv(manifest_path).set_index("file") if manifest_path.exists() else None
    summary = []
    for scen, keys in SCENARIOS.items():
        dfs = []
        for key in keys:
            label = CATEGORIES[key]
            fpath = research_dir / RESEARCH_FILES[label]
            if not fpath.exists():
                raise SystemExit(f"[!] Missing per-category file: {fpath}")
            df_cat = pd.read_csv(fpath, low_memory=False)
            df_cat["category_label"] = label
            dfs.append(df_cat)
        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.dropna(subset=["user_id", "parent_asin", "rating", "timestamp"])
        train_df, test_df = temporal_leave_last_out(combined)
        user_interacted = combined.groupby("user_id")["parent_asin"].apply(set).to_dict()
        all_items = combined["parent_asin"].unique().tolist()
        neg = generate_negative_samples(test_df, all_items, user_interacted)
        test_df = test_df.copy()
        test_df["negative_samples"] = [",".join(map(str, ns)) for ns in neg]
        for part, df in (("train", train_df), ("test", test_df)):
            path = OUT_DIR / f"{scen}_{part}.csv"
            df.to_csv(path, index=False)
            status = ""
            if manifest is not None and path.name in manifest.index:
                full_ok = sha256_file(path) == manifest.loc[path.name, "sha256_original"]
                id_ok = public_projection_hash(path) == manifest.loc[path.name, "sha256_public"]
                status = (f"  full-file checksum {'OK' if full_ok else 'differs'}, "
                          f"identifier checksum {'OK' if id_ok else 'MISMATCH'}")
            ref = f" (article: {REPORTED_TRAIN_ROWS[scen]:,})" if part == "train" else ""
            print(f"  {path.name:28s} rows={len(df):>8,}{ref}{status}")
        summary.append({"scenario": scen, "categories": "+".join(CATEGORIES[k] for k in keys),
                        "n_train": len(train_df), "n_test": len(test_df),
                        "n_users": combined["user_id"].nunique(),
                        "n_items": combined["parent_asin"].nunique(),
                        "n_users_evaluable": test_df["user_id"].nunique()})
    pd.DataFrame(summary).to_csv(OUT_DIR / "scenarios_summary.csv", index=False)


# ---------------------------------------------------------------- fresh mode (stage 1 + stage 2)
# Stage 1 reads, for each category, the corpus review file joined with the item metadata
# (Product_<category>.csv in --data-dir), restricted to the 5-core interactions released by
# the McAuley Lab. The functions below follow the procedure used for the article step by step.
MIN_ITEM_INTERACTIONS_FINAL = 3
MAX_KCORE_ITERATIONS = 20
EDGE_COLS = ["user_id", "parent_asin"]
FULL_COLS = ["user_id", "parent_asin", "rating", "title", "text", "timestamp",
             "helpful_vote", "verified_purchase", "product_title", "price",
             "categories", "average_rating", "rating_number"]


def full_scan_edges(fpath):
    chunks = []
    reader = pd.read_csv(fpath, usecols=lambda c: c in EDGE_COLS, chunksize=CHUNKSIZE,
                         on_bad_lines="skip", engine="c", low_memory=False)
    for chunk in reader:
        chunks.append(chunk.dropna(subset=EDGE_COLS))
    if not chunks:
        return pd.DataFrame(columns=EDGE_COLS)
    df = pd.concat(chunks, ignore_index=True)
    df["user_id"] = df["user_id"].astype("category")
    df["parent_asin"] = df["parent_asin"].astype("category")
    return df


def iterative_kcore(df, k, max_iterations=MAX_KCORE_ITERATIONS):
    current = df
    for _ in range(max_iterations):
        uc = current["user_id"].value_counts()
        ic = current["parent_asin"].value_counts()
        nxt = current[current["user_id"].isin(uc[uc >= k].index) &
                      current["parent_asin"].isin(ic[ic >= k].index)]
        if len(nxt) == len(current) or len(nxt) == 0:
            return nxt
        current = nxt
    return current


def extract_full_rows(fpath, users, items, out_path):
    """Rescans the file and keeps every column for the rows of the sampled users and items."""
    first, n = True, 0
    reader = pd.read_csv(fpath, usecols=lambda c: c in FULL_COLS, chunksize=CHUNKSIZE,
                         on_bad_lines="skip", engine="c", low_memory=False)
    for chunk in reader:
        matched = chunk[chunk["user_id"].isin(users) & chunk["parent_asin"].isin(items)]
        if len(matched):
            matched.to_csv(out_path, mode="w" if first else "a", header=first, index=False)
            first, n = False, n + len(matched)
    return n


def stage1_category(fpath, out_path, k, n_users):
    """Iterative k-core, random user sample (a new generator with seed 42 per category), full-row
    extraction, and removal of items left with fewer than three interactions."""
    edges = full_scan_edges(fpath)
    print(f"    {len(edges):,} rows, {edges['user_id'].nunique():,} users, "
          f"{edges['parent_asin'].nunique():,} items")
    core = iterative_kcore(edges, k)
    rng = np.random.default_rng(RANDOM_SEED)
    qualified = core["user_id"].unique()
    size = min(n_users, len(qualified))
    users = set(rng.choice(qualified, size=size, replace=False).astype(str))
    items = set(core[core["user_id"].astype(str).isin(users)]["parent_asin"].astype(str).unique())
    print(f"    {k}-core: {len(qualified):,} users; sample: {len(users):,} users, {len(items):,} items")
    if extract_full_rows(fpath, users, items, out_path) == 0:
        raise SystemExit(f"[!] No rows extracted from {fpath}")
    df = pd.read_csv(out_path, low_memory=False)
    counts = df["parent_asin"].value_counts()
    df = df[df["parent_asin"].isin(counts[counts >= MIN_ITEM_INTERACTIONS_FINAL].index)]
    df.to_csv(out_path, index=False)
    print(f"    final: {len(df):,} rows, {df['user_id'].nunique():,} users, "
          f"{df['parent_asin'].nunique():,} items")
    return {"kategori": fpath.stem.replace("Product_", ""), "baris_final": len(df),
            "user_final": df["user_id"].nunique(), "item_final": df["parent_asin"].nunique()}


def fresh(k, n_users, research_dir, overwrite=False):
    print(f"Stage 1: {k}-core, {n_users:,} users per category, seed {RANDOM_SEED}")
    research_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for cat_key in CATEGORIES:
        fpath = DATA_DIR / f"Product_{cat_key}.csv"
        out = research_dir / f"research_{cat_key}.csv"
        if not fpath.exists():
            raise SystemExit(f"[!] Missing {fpath}")
        if out.exists() and not overwrite:
            raise SystemExit(f"[!] {out} exists; use --overwrite or another --research-dir.")
        print(f"  {cat_key}")
        summary.append(stage1_category(fpath, out, k, n_users))
    pd.DataFrame(summary).to_csv(research_dir / "research_dataset_summary.csv", index=False)
    print("\nStage 2: scenarios, temporal split, and negatives")
    build_from_research(research_dir, overwrite)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("auto", "restore", "research", "fresh"), default="auto")
    ap.add_argument("--k-core", type=int, default=K_CORE)
    ap.add_argument("--users-per-category", type=int, default=USERS_PER_CATEGORY)
    ap.add_argument("--data-dir", default=None, help="folder with the corpus files (default: data/)")
    ap.add_argument("--research-dir", default=None,
                    help="folder with research_<category>.csv (default: research_dataset/)")
    ap.add_argument("--out", default=None, help="output folder (default: scenarios/)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing scenario files")
    args = ap.parse_args()
    global OUT_DIR, DATA_DIR
    if args.data_dir:
        DATA_DIR = Path(args.data_dir).resolve()
    if args.out:
        OUT_DIR = Path(args.out).resolve()
    mode = args.mode
    if mode == "auto":
        mode = "restore" if any(PUBLIC_DIR.glob("scenario_*_train.csv")) else "fresh"
    t0 = time.time()
    research_dir = Path(args.research_dir).resolve() if args.research_dir else PROJECT_DIR / "research_dataset"
    if mode == "restore":
        restore(args.overwrite)
    elif mode == "research":
        build_from_research(research_dir, args.overwrite)
    else:
        fresh(args.k_core, args.users_per_category, research_dir, args.overwrite)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes. Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
