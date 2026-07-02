"""
layer1_filter.py

Full-pool cheap filter. Processes all 100K candidates on CPU in < 60 seconds.

Changes in v2:
- Inclusion logic changed from (title OR ≥2 evidence) to
  (title AND ≥1 evidence) OR (≥2 evidence).

  Previously any "Data Scientist" or "ML Engineer" title passed unconditionally,
  including candidates whose entire career is SQL dashboards and churn models
  with zero retrieval/ranking work. The AND logic requires at least one specific
  retrieval-relevant term to accompany the title. Genuinely strong candidates
  still pass easily — they have both. Pure-title-keyword-stuffers without any
  real evidence don't.

  The OR branch (≥2 evidence hits without a title) ensures we don't drop
  legitimate candidates who happen to have a generic title like "Software Engineer"
  but have done real retrieval work.
"""

import gzip
import json
from collections import Counter
from pathlib import Path
import sys

from company_taxonomy import is_consulting_only_career
from noise_utils import is_honeypot

# Tight retrieval/ranking-specific terms for Layer 1 gate.
# Deliberately excludes "kafka", "spark", "github", "open-source" etc.
# (those are handled in Layer 2 nice-to-haves but are too broad for filtering).
LAYER1_EVIDENCE_TERMS = [
    "embedding", "sentence-transformers", "faiss", "openai embeddings",
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "hybrid search", "hybrid retrieval",
    "retrieval", "rerank", "search relevance",
    "learning-to-rank", "learning to rank",
    "ndcg", "mrr", "a/b test", "offline-online", "offline to online",
    "offline/online correlation",
    "recommendation system", "recommender system", "recommender",
]

ML_AI_TITLE_KEYWORDS = [
    "ml engineer", "machine learning engineer", "ai engineer",
    "ai research engineer", "data scientist", "applied scientist",
    "applied ml engineer", "research engineer", "nlp engineer",
    "recommendation systems engineer", "recommendation engineer",
    "search engineer", "ranking engineer", "senior ml engineer",
]

ANTI_PATTERN_TITLE_KEYWORDS = [
    "computer vision engineer", "speech engineer", "robotics engineer",
]


def _has_ml_ai_title(candidate):
    current    = candidate["profile"].get("current_title", "").lower()
    hist_titles = [h.get("title", "").lower() for h in candidate.get("career_history", [])]
    all_titles  = [current] + hist_titles
    has_core    = any(kw in t for t in all_titles for kw in ML_AI_TITLE_KEYWORDS)
    has_anti_only = (
        not has_core and
        any(kw in t for t in all_titles for kw in ANTI_PATTERN_TITLE_KEYWORDS)
    )
    return has_core and not has_anti_only


def _evidence_hits(candidate):
    """Returns count of distinct LAYER1_EVIDENCE_TERMS found in
    de-duplicated career descriptions + skill names."""
    unique_descs = set(h.get("description", "").lower()
                       for h in candidate.get("career_history", []))
    desc_text  = " ".join(unique_descs)
    skill_text = " ".join(s.get("name", "").lower()
                          for s in candidate.get("skills", []))
    combined   = desc_text + " " + skill_text
    return sum(1 for t in LAYER1_EVIDENCE_TERMS if t in combined)


def should_include(candidate):
    # Hard exclusion 1: honeypot
    hp, hp_reasons = is_honeypot(candidate)
    if hp:
        return False, f"honeypot: {hp_reasons}"

    # Hard exclusion 2: consulting-only career
    if is_consulting_only_career(candidate.get("career_history", [])):
        return False, "consulting_only_career"

    hits      = _evidence_hits(candidate)
    has_title = _has_ml_ai_title(candidate)

    # Inclusion gate: (title AND ≥1 evidence) OR (≥2 evidence without title)
    # This prevents pure-title-keyword-stuffers from bypassing evidence check.
    if has_title and hits >= 1:
        return True, "included"
    if hits >= 2:
        return True, "included"

    return False, "no_relevant_signal"


def run_filter(candidates_path, verbose=True):
    exclusion_counts = Counter()
    included_ids     = []
    n                = 0

    opener = gzip.open if str(candidates_path).endswith(".gz") else open
    with opener(candidates_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                exclusion_counts["parse_error"] += 1
                continue

            n += 1
            include, reason = should_include(candidate)
            if include:
                included_ids.append(candidate["candidate_id"])
            else:
                exclusion_counts[reason] += 1

            if verbose and n % 20000 == 0:
                print(f"  Layer 1: processed {n:,} / included so far: {len(included_ids):,}",
                      flush=True)

    if verbose:
        print(f"\nLayer 1 complete: {n:,} total, {len(included_ids):,} shortlisted "
              f"({100 * len(included_ids) / n:.2f}%)")
        print("Exclusion breakdown:")
        for reason, count in exclusion_counts.most_common():
            print(f"  {reason:40s}: {count:6,}")

    return included_ids, exclusion_counts


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "candidates.jsonl"
    ids, counts = run_filter(path)
    print(f"\nShortlist size: {len(ids)}")