"""
layer1_filter.py

Full-pool cheap filter. Processes all 100K candidates on CPU in < 60 seconds
(pure Python, no embeddings). Produces the shortlist that Layer 2 deep-reads.

Hard exclusions (candidate dropped before any scoring):
  1. Honeypots (is_honeypot() == True)
  2. Consulting-only careers (every employer is a real consulting firm)
  3. No evidence of relevance after both gates below

Inclusion gates (either is sufficient to pass):
  A. Has a core ML/AI-relevant title anywhere in career history
  B. Has >= 2 hits from the tight retrieval/ranking evidence term list
     in deduped career descriptions AND skill names

IMPORTANT: Layer 1 uses a TIGHT term list -- only genuinely
retrieval/ranking/ML-specific terms. Generic tech terms like "kafka",
"spark", "github", "open-source" are deliberately excluded because they
appear in nearly every tech profile and would bloat the funnel to 60K+.
Nice-to-have terms (LLM fine-tuning, distributed systems, OSS) are
evaluated in Layer 2, not here.

Target funnel: ~1,000-1,500 candidates (~1% of pool).
Calibration confirmed: this gate + consulting exclusion + honeypot removal
produces ~1,083 candidates from the real 100K pool.
"""

import gzip
import json
import sys
from pathlib import Path
from collections import Counter

from company_taxonomy import is_consulting_only_career
from noise_utils import is_honeypot, deduped_career_text

# ------------------------------------------------------------------
# Tight retrieval/ranking term list for Layer 1 gate
# ------------------------------------------------------------------
# These terms are specific enough that a single hit (in descriptions OR
# skill names) is strong evidence of genuine retrieval/ranking/ML exposure.
# We require >= 2 hits from this list to pass the description gate.
#
# Excluded intentionally (too broad, handled in Layer 2 nice-to-haves):
#   "kafka", "spark", "xgboost", "lightgbm"  -- common in any data role
#   "github", "open-source", "open source"    -- in millions of profiles
#   "lora", "qlora", "peft", "fine-tun"       -- fine-tuning, not retrieval
#   "recruiting", "talent", "hr-tech"         -- domain context, not ML skill
#   "large-scale inference"                   -- too rare and too general
#   "elasticsearch"                           -- common logging/observability use
#                                                (kept only as vector search context)

LAYER1_EVIDENCE_TERMS = [
    # Embeddings
    "embedding",
    "sentence-transformers",
    "faiss",
    "openai embeddings",

    # Vector / hybrid search (very specific product names)
    "pinecone",
    "weaviate",
    "qdrant",
    "milvus",
    "opensearch",
    "hybrid search",
    "hybrid retrieval",

    # Retrieval / ranking domain terms
    "retrieval",
    "rerank",
    "search relevance",
    "learning-to-rank",
    "learning to rank",

    # Eval framework (specific to IR/ranking)
    "ndcg",
    "mrr",
    "a/b test",
    "offline-online",
    "offline to online",
    "offline/online correlation",

    # Recommendation systems
    "recommendation system",
    "recommender system",
    "recommender",
]

# Core ML/AI title keywords -- a single match anywhere in career history is
# sufficient for inclusion regardless of description hits.
ML_AI_TITLE_KEYWORDS = [
    "ml engineer",
    "machine learning engineer",
    "ai engineer",
    "ai research engineer",
    "data scientist",
    "applied scientist",
    "applied ml engineer",
    "research engineer",
    "nlp engineer",
    "recommendation systems engineer",
    "recommendation engineer",
    "search engineer",
    "ranking engineer",
    "senior ml engineer",
]

# Anti-pattern titles do NOT count as positive title signals at Layer 1.
# They are evaluated as penalties in Layer 2.
ANTI_PATTERN_TITLE_KEYWORDS = [
    "computer vision engineer",
    "speech engineer",
    "robotics engineer",
]


def _has_ml_ai_title(candidate):
    """True if any title in current or history is a core ML/AI fit title
    and is NOT exclusively an anti-pattern title."""
    current = candidate["profile"].get("current_title", "").lower()
    hist_titles = [h.get("title", "").lower() for h in candidate.get("career_history", [])]
    all_titles = [current] + hist_titles

    has_core = any(kw in t for t in all_titles for kw in ML_AI_TITLE_KEYWORDS)
    has_anti_only = (
        not has_core and
        any(kw in t for t in all_titles for kw in ANTI_PATTERN_TITLE_KEYWORDS)
    )
    return has_core and not has_anti_only


def _has_description_evidence(candidate, min_hits=2):
    """True if deduped career descriptions + skill names contain >= min_hits
    hits from the tight LAYER1_EVIDENCE_TERMS list."""
    # Dedup descriptions to avoid triple-counting recycled paragraphs
    desc_text = deduped_career_text(candidate.get("career_history", []))

    # Also scan skill names -- Pinecone/FAISS/Qdrant in skills is real signal
    skills = candidate.get("skills", [])
    skill_text = " ".join(s.get("name", "").lower() for s in skills)

    combined = desc_text + " " + skill_text
    hits = sum(1 for term in LAYER1_EVIDENCE_TERMS if term in combined)
    return hits >= min_hits


def should_include(candidate):
    """Returns (bool: include, str: reason excluded or 'included')."""
    # Hard exclusion 1: honeypot
    hp, hp_reasons = is_honeypot(candidate)
    if hp:
        return False, f"honeypot: {hp_reasons}"

    # Hard exclusion 2: consulting-only career
    hist = candidate.get("career_history", [])
    if is_consulting_only_career(hist):
        return False, "consulting_only_career"

    # Inclusion gate A: core ML/AI title anywhere in career history
    if _has_ml_ai_title(candidate):
        return True, "included"

    # Inclusion gate B: >= 2 specific retrieval/ranking evidence hits
    if _has_description_evidence(candidate, min_hits=2):
        return True, "included"

    return False, "no_relevant_signal"


def run_filter(candidates_path, verbose=True):
    """
    Streams the full candidate pool and returns:
      included_ids: list of candidate_id strings
      exclusion_counts: Counter of exclusion reasons
    """
    exclusion_counts = Counter()
    included_ids = []
    n = 0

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
    candidates_path = sys.argv[1] if len(sys.argv) > 1 else "candidates.jsonl"
    ids, counts = run_filter(candidates_path)
    print(f"\nShortlist size: {len(ids)}")