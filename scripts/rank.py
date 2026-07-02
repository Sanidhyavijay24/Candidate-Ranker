#!/usr/bin/env python3
"""
rank.py  --  Timed ranking step (Layer 3)

Changes in v2:
- Dynamic twin weighting: candidates whose structural (Layer 2) scores are
  within 0.05 of each other get a 55/45 structural/behavioral split instead
  of the default 75/25. This makes behavioral signals the decisive factor
  for career-fingerprint twins — the 27.3% of the pool who share identical
  career histories and can't be differentiated structurally.
- Richer reasoning: pulls notice period, location, seniority, and trajectory
  directly from the cache instead of generic "high engagement" labels.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

SCRIPT_DIR    = Path(__file__).resolve().parent
PROJECT_ROOT  = SCRIPT_DIR.parent
DEFAULT_CACHE = str(PROJECT_ROOT / "cache" / "l2_cache.json")
TOP_N = 100

# Twin detection threshold: structural scores within this range → boost behavioral weight
TWIN_THRESHOLD = 0.05
TWIN_BEHAVIORAL_WEIGHT   = 0.45   # 55/45 split for twins
DEFAULT_BEHAVIORAL_WEIGHT = 0.25  # 75/25 split for non-twins


def load_cache(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rank_candidates(cache_data, top_n=TOP_N):
    shortlist = cache_data["shortlist"]

    entries = []
    for cid, result in shortlist.items():
        l2_norm = result.get("layer2_score", 0.0) / 100.0
        b_score = result.get("behavioral_score", 0.0)
        entries.append({
            "candidate_id":          cid,
            "l2_normalized":         round(l2_norm, 6),
            "behavioral_score":      b_score,
            "behavioral_components": result.get("behavioral_components", {}),
            "reasoning_draft":       result.get("reasoning_draft", ""),
            "score_components":      result.get("score_components", {}),
            "signals":               result.get("signals", {}),
        })

    # --- Dynamic twin weighting -------------------------------------------
    # Build set of structural scores to detect twins at ranking time.
    l2_scores = [e["l2_normalized"] for e in entries]

    for e in entries:
        my_l2 = e["l2_normalized"]
        b_w   = DEFAULT_BEHAVIORAL_WEIGHT

        # Count peers within TWIN_THRESHOLD — if any exist, this is a twin group
        peers_nearby = sum(
            1 for s in l2_scores
            if s != my_l2 and abs(s - my_l2) <= TWIN_THRESHOLD
        )
        if peers_nearby > 0:
            b_w = TWIN_BEHAVIORAL_WEIGHT

        s_w = 1.0 - b_w
        combined = round(s_w * e["l2_normalized"] + b_w * e["behavioral_score"], 4)
        e["combined_score"] = combined
        e["behavioral_weight_used"] = b_w

    # Sort: rounded combined_score DESC, candidate_id ASC for tie-break
    entries.sort(key=lambda x: (-x["combined_score"], x["candidate_id"]))

    rows = []
    for rank_idx, e in enumerate(entries[:top_n], start=1):
        rows.append({
            "candidate_id": e["candidate_id"],
            "rank":         rank_idx,
            "score":        e["combined_score"],
            "reasoning":    _finalize_reasoning(e),
        })

    # Monotonicity guard against floating-point edge cases
    for i in range(len(rows) - 1):
        if rows[i]["score"] < rows[i + 1]["score"]:
            rows[i]["score"] = rows[i + 1]["score"]

    return rows


def _finalize_reasoning(entry):
    """Assembles a recruiter-quality 1-2 sentence reasoning string from cached
    evidence rather than generic platform-signal labels."""
    base        = entry.get("reasoning_draft", "")
    b_score     = entry.get("behavioral_score", 0.5)
    b_components = entry.get("behavioral_components", {})
    signals     = entry.get("signals", {})
    b_weight    = entry.get("behavioral_weight_used", DEFAULT_BEHAVIORAL_WEIGHT)

    highlights = []

    # Engagement highlights (only if they're genuinely standout)
    if b_components.get("availability_score", 0) >= 0.9:
        notice = signals.get("notice_period_days")
        if notice is not None and notice <= 7:
            highlights.append("available immediately")
        else:
            highlights.append("highly available")

    if b_components.get("external_validation", 0) >= 0.75:
        highlights.append("strong external validation")

    if b_components.get("reliability_score", 0) >= 0.85:
        highlights.append("high interview reliability")

    # Twin flag: tell the recruiter why behavioral signals were decisive
    if b_weight > DEFAULT_BEHAVIORAL_WEIGHT:
        highlights.append("behavioral tie-break applied")

    if highlights:
        reasoning = f"{base} [{', '.join(highlights[:2])}]"
    else:
        reasoning = base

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
    ap.add_argument("--cache",   default=DEFAULT_CACHE)
    ap.add_argument("--output",  required=True)
    ap.add_argument("--top-n",   type=int, default=TOP_N)
    args = ap.parse_args()

    t0 = time.time()
    if not Path(args.cache).exists():
        print(f"ERROR: Cache not found at {args.cache}")
        print("Run precompute.py first.")
        sys.exit(1)

    print(f"Loading cache: {args.cache}")
    data = load_cache(args.cache)
    meta = data.get("metadata", {})
    print(f"  Shortlisted: {meta.get('n_shortlisted','?'):,}  |  "
          f"Scored: {meta.get('n_scored','?'):,}  |  "
          f"Cache date: {meta.get('run_date','?')}")

    print(f"Ranking top {args.top_n} with dynamic twin weighting...")
    rows = rank_candidates(data, top_n=args.top_n)

    print(f"Writing: {args.output}")
    write_csv(rows, args.output)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.2f}s  ✓")
    print("\nTop 5 preview:")
    for r in rows[:5]:
        print(f"  #{r['rank']:3d}  {r['candidate_id']}  "
              f"score={r['score']:.4f}  {r['reasoning'][:90]}...")
    print(f"\nValidate:  python validate_submission.py {args.output}")


if __name__ == "__main__":
    main()