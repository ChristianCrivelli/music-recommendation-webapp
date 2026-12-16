"""
Adaptivity check: before/after recommendation snapshots.
----------------------------------------------------------
Recommender Systems Handbook "beyond accuracy" chapter's Adaptivity
property (claude/beyond-accuracy-metrics-proposal-2026-12-14.md, item 4):
"evidence needed before a change propagates" and "list change after new
data" both have real, already-occurred natural experiments in this
project (the 2026-11-18 tag-hierarchy backfill, any future FULL_SYNC) to
measure against, instead of a synthetic one.

This script snapshots EVERY album's current top-N result list, keyed by a
STABLE identity — mbid when the album has one, else "title::artist" for
the fully-manual entries that don't — rather than Supabase's internal
`id`. Supabase ids are stable too as far as we know, but mbid is this
project's own hard-won lesson about what "stable identity" actually means
here: issue #22/#24 was exactly a case where an id-shaped thing (a
release id, not a release-group id) quietly wasn't stable across re-syncs
five months apart. Following that precedent on purpose beats re-learning
it a second time, in a script whose entire point is comparing two runs
months apart.

Deliberately reuses fetch_data/build_feature_matrix/topn_indices from
eval_recommender.py rather than a fourth copy of the same scoring logic
(eval_recommender.py's own module docstring already flags three copies —
main.py's inline version, this file's, and eval_recommender's — as a
known, not-yet-urgent cleanup; a new script importing the existing one
is the version of "don't make it worse" that's actually available today).

Usage:
    python -m scripts.snapshot_recommendations
        Take a snapshot of the current live library, written to
        snapshots/recs_<UTC timestamp>.json.

    python -m scripts.snapshot_recommendations --diff OLD.json NEW.json
        Compare two snapshots: mean Jaccard overlap of each query's top-N
        result set (by stable key, unordered), how many queries didn't
        move at all vs. changed completely, and which query keys are new
        or gone between the two runs (new/removed albums can't be diffed
        and are reported separately, not folded into the overlap stats).
"""
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd

from scripts.eval_recommender import (
    SUPABASE_URL,
    SUPABASE_KEY,
    build_feature_matrix,
    fetch_data,
    topn_indices,
)
from supabase import create_client, Client

SNAPSHOT_DIR = os.path.join(os.path.dirname(__file__), "..", "snapshots")


def stable_key(row) -> str:
    """mbid when present (this project's real identity key for
    MusicBrainz-backed rows); "title::artist" (lowercased) for the
    fully-manual entries that have no mbid at all, since title+artist is
    the closest thing those rows have to a durable identity — good
    enough for this script's purpose (did a known album's result list
    change), not meant as a general-purpose dedup key.

    pd.notna() rather than a bare truthiness check on purpose: a missing
    mbid comes back from pandas as float('nan'), and bool(float('nan')) is
    True — a plain `if row.get("mbid"):` would treat every no-mbid album
    as having the literal string mbid "nan" and collapse all of them onto
    one shared key. Caught by testing this against the real 1,265-album
    library before shipping it (316 albums have no mbid; without this fix
    they silently became 1 key instead of 316)."""
    mbid = row.get("mbid")
    if pd.notna(mbid) and mbid:
        return f"mbid:{mbid}"
    return f"ta:{str(row.get('title', '')).strip().lower()}::{str(row.get('artist_names', '')).strip().lower()}"


def take_snapshot() -> dict:
    if not SUPABASE_URL or not SUPABASE_KEY:
        print("SUPABASE_URL / SUPABASE_KEY not set (check your .env).", file=sys.stderr)
        sys.exit(1)
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    df = fetch_data(supabase)
    feature_matrix = build_feature_matrix(df)
    return snapshot_from_df(df, feature_matrix)


def snapshot_from_df(df, feature_matrix) -> dict:
    """Separated from take_snapshot() so a caller that already has df/
    feature_matrix in hand (e.g. a one-off script, or a future test)
    doesn't have to pay for a second live fetch just to reuse this."""
    queries = {}
    for idx in df.index:
        query_row = df.loc[idx]
        result_indices = topn_indices(df, feature_matrix, idx)
        queries[stable_key(query_row)] = {
            "query_title": query_row["title"],
            "query_artist": query_row.get("artist_names"),
            "results": [stable_key(df.loc[ri]) for ri in result_indices],
        }
    return {
        "taken_at": datetime.now(timezone.utc).isoformat(),
        "library_size": len(df),
        "n_queries": len(queries),
        "queries": queries,
    }


def save_snapshot(snapshot: dict) -> str:
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    ts = snapshot["taken_at"].replace(":", "").replace("+00:00", "Z")
    path = os.path.join(SNAPSHOT_DIR, f"recs_{ts}.json")
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=1)
    return path


def jaccard(a: list, b: list) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def diff_snapshots(old_path: str, new_path: str) -> None:
    with open(old_path) as f:
        old = json.load(f)
    with open(new_path) as f:
        new = json.load(f)

    old_queries, new_queries = old["queries"], new["queries"]
    common_keys = set(old_queries) & set(new_queries)
    only_old = set(old_queries) - set(new_queries)
    only_new = set(new_queries) - set(old_queries)

    print(f"Old snapshot: {old['taken_at']} — {old['library_size']} albums")
    print(f"New snapshot: {new['taken_at']} — {new['library_size']} albums")
    print(f"\n{len(common_keys)} queries present in both snapshots "
          f"({len(only_old)} only in old [likely removed], "
          f"{len(only_new)} only in new [likely added since baseline — "
          f"can't be diffed, not counted below])\n")

    if not common_keys:
        print("Nothing in common to diff.")
        return

    scores = {k: jaccard(old_queries[k]["results"], new_queries[k]["results"]) for k in common_keys}
    mean_overlap = sum(scores.values()) / len(scores)
    unchanged = sum(1 for s in scores.values() if s == 1.0)
    completely_changed = sum(1 for s in scores.values() if s == 0.0)

    print(f"mean top-N Jaccard overlap (1.0 = list identical, 0.0 = no overlap at all): {mean_overlap:.3f}")
    print(f"  completely unchanged: {unchanged}/{len(scores)} ({unchanged / len(scores):.1%})")
    print(f"  completely changed:   {completely_changed}/{len(scores)} ({completely_changed / len(scores):.1%})")

    # The 5 queries whose result list moved the most — concrete, inspectable
    # examples rather than just the aggregate number, same spirit as this
    # project's other eval output.
    most_changed = sorted(scores.items(), key=lambda kv: kv[1])[:5]
    print("\nMost-changed queries (lowest overlap):")
    for key, score in most_changed:
        title = new_queries.get(key, old_queries.get(key))["query_title"]
        print(f"  {score:.2f}  {title!r}")


def main():
    if "--diff" in sys.argv:
        idx = sys.argv.index("--diff")
        try:
            old_path, new_path = sys.argv[idx + 1], sys.argv[idx + 2]
        except IndexError:
            print("Usage: python -m scripts.snapshot_recommendations --diff OLD.json NEW.json", file=sys.stderr)
            sys.exit(1)
        diff_snapshots(old_path, new_path)
        return

    snapshot = take_snapshot()
    path = save_snapshot(snapshot)
    print(f"Snapshot of {snapshot['library_size']} albums / {snapshot['n_queries']} queries written to {path}")
    print("Run this again after the next FULL_SYNC or tag backfill, then:")
    print(f"  python -m scripts.snapshot_recommendations --diff {path} <new_snapshot>.json")


if __name__ == "__main__":
    main()
