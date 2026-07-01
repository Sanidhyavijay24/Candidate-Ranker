#!/usr/bin/env python3
"""
rank.py  --  Timed ranking step (Layer 3)

The ONLY script that runs under competition constraints:
  - 5 minute wall clock limit
  - 16 GB RAM, CPU only, no network

How it works:
  1. Loads cache/l2_cache.json (built by precompute.py)
  2. Rounds scores FIRST, then sorts by score DESC + candidate_id ASC
     (rounding before sorting is critical -- sorting on full-precision
     floats then rounding can produce tie-break violations in the CSV)
  3. Takes top 100, writes validator-compliant CSV

Runtime: ~3 seconds.

Usage (run from the project root):
    python scripts/rank.py --output submissions/team_xxx.csv
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CACHE = str(PROJECT_ROOT / "cache" / "l2_cache.json")

TOP_N = 100


def load_cache(cache_path):
    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f)


def rank_candidates(cache_data, top_n=TOP_N):
    shortlist = cache_data["shortlist"]

    entries = []
    for cid, result in shortlist.items():
        entries.append({
            "candidate_id": cid,
            # Round BEFORE sorting. If we sort on full-precision floats and
            # round only when writing the CSV, two candidates with slightly
            # different raw scores can round to the same 4-decimal value but
            # end up in the wrong candidate_id order -- which the validator
            # rejects as a tie-break violation.
            "combined_score":        round(result.get("combined_score", 0.0), 4),
            "behavioral_score":      result.get("behavioral_score", 0.0),
            "behavioral_components": result.get("behavioral_components", {}),
            "reasoning_draft":       result.get("reasoning_draft", ""),
            "score_components":      result.get("score_components", {}),
            "signals":               result.get("signals", {}),
        })

    # Primary: rounded score descending.
    # Tie-break: candidate_id ascending (validator rule, Section 2).
    # Both sort keys now match exactly what the validator sees in the CSV.
    entries.sort(key=lambda x: (-x["combined_score"], x["candidate_id"]))

    top = entries[:top_n]

    rows = []
    for rank_idx, entry in enumerate(top, start=1):
        rows.append({
            "candidate_id": entry["candidate_id"],
            "rank":         rank_idx,
            "score":        entry["combined_score"],  # already rounded
            "reasoning":    _finalize_reasoning(entry),
        })

    # Sanity guard: verify monotonicity (should always hold after sort-on-rounded)
    for i in range(len(rows) - 1):
        if rows[i]["score"] < rows[i + 1]["score"]:
            rows[i]["score"] = rows[i + 1]["score"]

    return rows


def _finalize_reasoning(entry):
    base = entry.get("reasoning_draft", "")
    b_components = entry.get("behavioral_components", {})
    b_score = entry.get("behavioral_score", 0.5)

    highlights = []
    if b_score >= 0.75:
        highlights.append("high engagement")
    if b_components.get("availability_score", 0) >= 0.9:
        highlights.append("immediately available")
    if b_components.get("external_validation", 0) >= 0.7:
        highlights.append("strong external validation")

    reasoning = f"{base} [{', '.join(highlights)}]" if highlights else base
    return reasoning[:200].strip()


def write_csv(rows, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Layer 3 timed ranker")
    ap.add_argument("--cache", default=DEFAULT_CACHE,
                    help=f"Path to precomputed cache (default: {DEFAULT_CACHE})")
    ap.add_argument("--output", required=True,
                    help="Output CSV path  e.g. submissions/team_xxx.csv")
    ap.add_argument("--top-n", type=int, default=TOP_N)
    args = ap.parse_args()

    t0 = time.time()

    if not Path(args.cache).exists():
        print(f"ERROR: Cache not found at {args.cache}")
        print("Run precompute.py first.")
        sys.exit(1)

    print(f"Loading cache: {args.cache}")
    cache_data = load_cache(args.cache)
    meta = cache_data.get("metadata", {})
    print(f"  Shortlisted: {meta.get('n_shortlisted','?'):,}  |  "
          f"Scored: {meta.get('n_scored','?'):,}  |  "
          f"Cache date: {meta.get('run_date','?')}")

    print(f"Ranking top {args.top_n}...")
    rows = rank_candidates(cache_data, top_n=args.top_n)

    print(f"Writing: {args.output}")
    write_csv(rows, args.output)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.2f}s  ✓")
    print("\nTop 5 preview:")
    for r in rows[:5]:
        print(f"  #{r['rank']:3d}  {r['candidate_id']}  "
              f"score={r['score']:.4f}  {r['reasoning'][:80]}...")
    print(f"\nValidate:  python validate_submission.py {args.output}")


if __name__ == "__main__":
    main()