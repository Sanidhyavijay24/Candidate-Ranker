#!/usr/bin/env python3
"""
precompute.py  --  Offline precomputation pipeline (Layer 1 + Layer 2)

NOT part of the timed ranking step. Per submission_spec Section 10.3,
pre-computed artifacts are allowed. This produces cache/l2_cache.json
which rank.py loads and finalizes in ~3 seconds.

Usage (run from the project root):
    python scripts/precompute.py --candidates data/candidates.jsonl
    python scripts/precompute.py --candidates data/candidates.jsonl.gz
"""

import argparse
import gzip
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

# Resolve paths relative to this script file -- works regardless of cwd
SCRIPT_DIR  = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR     = PROJECT_ROOT / "src"
DEFAULT_CACHE = str(PROJECT_ROOT / "cache" / "l2_cache.json")

sys.path.insert(0, str(SRC_DIR))

from layer1_filter import run_filter
from layer2_scorer import score_candidate
from behavioral_signals import behavioral_score


def build_cache(candidates_path, output_path, verbose=True):
    start = time.time()

    # ------------------------------------------------------------------
    # Layer 1: fast full-pool filter
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[Layer 1] Scanning full pool: {candidates_path}")
    shortlisted_ids, exclusion_counts = run_filter(candidates_path, verbose=verbose)
    shortlisted_set = set(shortlisted_ids)

    l1_elapsed = time.time() - start
    if verbose:
        print(f"[Layer 1] Done in {l1_elapsed:.1f}s. Shortlist: {len(shortlisted_ids):,}")

    # ------------------------------------------------------------------
    # Layer 2: deep-score the shortlist only
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[Layer 2] Scoring {len(shortlisted_ids):,} shortlisted candidates...")

    cache = {}
    n_processed = 0
    l2_start = time.time()

    opener = gzip.open if str(candidates_path).endswith(".gz") else open
    with opener(candidates_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue

            cid = candidate.get("candidate_id")
            if cid not in shortlisted_set:
                continue

            n_processed += 1

            l2_result = score_candidate(candidate)

            b_score, b_components = behavioral_score(candidate)
            l2_result["behavioral_score"] = b_score
            l2_result["behavioral_components"] = b_components

            # Final combined score: 75% structural evidence + 25% behavioral
            # Structural dominates because it's grounded in actual work history.
            # Behavioral is the primary differentiator for the 27.3% of candidates
            # who share identical career fingerprints (career-history twins).
            final = 0.75 * (l2_result["layer2_score"] / 100.0) + 0.25 * b_score
            l2_result["combined_score"] = round(final, 6)

            cache[cid] = l2_result

            if verbose and n_processed % 50 == 0:
                elapsed = time.time() - l2_start
                rate = n_processed / max(elapsed, 0.001)
                remaining = (len(shortlisted_ids) - n_processed) / max(rate, 0.001)
                print(f"  Layer 2: {n_processed}/{len(shortlisted_ids)} "
                      f"[{elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining]",
                      end="\r", flush=True)

    l2_elapsed = time.time() - l2_start
    if verbose:
        print(f"\n[Layer 2] Done in {l2_elapsed:.1f}s. Scored: {len(cache):,}")

    # ------------------------------------------------------------------
    # Write cache
    # ------------------------------------------------------------------
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            "n_shortlisted": len(shortlisted_ids),
            "n_scored": len(cache),
            "run_date": str(date.today()),
            "l1_elapsed_s": round(l1_elapsed, 1),
            "l2_elapsed_s": round(l2_elapsed, 1),
            "exclusion_counts": dict(exclusion_counts),
        },
        "shortlist": cache,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    total = time.time() - start
    if verbose:
        print(f"\nCache written to: {out_path}")
        print(f"Total precompute time: {total:.1f}s")

    return output


def main():
    ap = argparse.ArgumentParser(description="Precompute Layer 1 + Layer 2 cache")
    ap.add_argument("--candidates", required=True,
                    help="Path to candidates.jsonl or candidates.jsonl.gz")
    ap.add_argument("--output", default=DEFAULT_CACHE,
                    help=f"Output cache path (default: {DEFAULT_CACHE})")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    build_cache(args.candidates, args.output, verbose=not args.quiet)


if __name__ == "__main__":
    main()
