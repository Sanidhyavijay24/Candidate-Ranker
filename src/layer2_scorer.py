"""
layer2_scorer.py

Structured scoring for the shortlisted candidates. Runs OFFLINE (precompute.py)
against the ~1,083-candidate shortlist produced by Layer 1.

Output per candidate is a dict with:
  - score_components: each sub-score and its raw inputs (fully auditable)
  - layer2_score: weighted composite of sub-scores, 0-100
  - reasoning_draft: 1-2 sentence evidence-grounded string for the CSV

This is the "glass-box" layer -- every rank is traceable to specific
evidence in the candidate's actual profile fields.

Scoring dimensions and weights
-------------------------------
  title_score         (0-25):  core-fit title anywhere in career history
  description_score   (0-35):  must-have and nice-to-have evidence terms in
                               deduped career descriptions
  company_score       (0-20):  best company tier in history (5-tier taxonomy)
  yoe_score           (0-10):  years in [5,9] ideal window
  location_score      (0-10):  Pune/Noida preferred, major metros acceptable

Total layer2_score = sum of above, capped at 100.
"""

import math
from company_taxonomy import (
    classify_company, best_company_tier_in_history,
    is_consulting_only_career, COMPANY_WEIGHTS
)
from jd_rubric import (
    best_title_signal_in_history, score_description_evidence,
    location_fit, IDEAL_YOE_RANGE, NICE_TO_HAVE_EVIDENCE_TERMS
)
from noise_utils import (
    deduped_career_text, is_boilerplate_summary,
    skill_strength, normalize_signal, safe_signal
)


# ------------------------------------------------------------------
# Sub-score: Title (0-25)
# ------------------------------------------------------------------
def _title_score(title_signal):
    score = 0.0

    if title_signal["any_core_fit_title"]:
        score += 20.0

    # Senior/staff/lead is explicitly preferred in the JD
    if "senior" in title_signal["seniority_signals"]:
        score += 5.0
    elif "junior" in title_signal["seniority_signals"]:
        score -= 5.0  # underqualified signal, not disqualifying

    # Anti-pattern: CV/speech engineer without NLP/IR -- the JD explicitly
    # disqualifies these. If this is the ONLY ML signal, treat it as 0 not +20.
    if title_signal["any_anti_pattern_title"] and not title_signal["any_core_fit_title"]:
        score = max(score - 15.0, -5.0)
    elif title_signal["any_anti_pattern_title"]:
        score -= 5.0  # had a CV stint but also has core-fit titles -- just a flag

    return max(0.0, min(25.0, score))


# ------------------------------------------------------------------
# Sub-score: Description evidence (0-35)
# ------------------------------------------------------------------
def _description_score(evidence):
    score = 0.0
    must = evidence["must_have"]
    nice = evidence["nice_to_have"]

    # Must-haves (up to 30 points)
    if must["embeddings_retrieval_production"]:
        score += 12.0
    if must["vector_db_hybrid_search"]:
        score += 10.0
    if must["eval_framework_experience"]:
        score += 8.0

    # Nice-to-haves (up to 5 points total, not gated by must-haves)
    bonus = 0.0
    if nice["learning_to_rank"]:
        bonus += 2.0
    if nice["llm_finetuning"]:
        bonus += 1.0
    if nice["distributed_systems"]:
        bonus += 1.0
    if nice["open_source"]:
        bonus += 0.5
    if nice["hr_tech_exposure"]:
        bonus += 0.5
    score += min(5.0, bonus)

    return min(35.0, score)


# ------------------------------------------------------------------
# Sub-score: Company (0-20)
# ------------------------------------------------------------------
_COMPANY_TIER_POINTS = {
    "ai_native": 20.0,
    "global_bigtech": 16.0,
    "product_mainstream": 14.0,
    "indian_tech": 12.0,
    "other": 8.0,
    "fictional": 5.0,   # can't tell -- trust the industry field
    "consulting": 0.0,  # consulting only contributes 0 (but see disqualifier in L1)
}

def _company_score(career_history):
    best_cat, _ = best_company_tier_in_history(career_history)
    return _COMPANY_TIER_POINTS.get(best_cat, 5.0)


# ------------------------------------------------------------------
# Sub-score: Years of experience (0-10)
# ------------------------------------------------------------------
def _yoe_score(yoe):
    lo, hi = IDEAL_YOE_RANGE  # (5, 9)
    if lo <= yoe <= hi:
        return 10.0
    elif yoe < lo:
        # too junior -- partial credit down to 0 at <2yrs
        return max(0.0, 10.0 * (yoe - 2.0) / (lo - 2.0))
    else:
        # too senior -- mild reduction, not penalizing (>9yrs is fine per JD)
        return max(6.0, 10.0 - (yoe - hi) * 0.5)


# ------------------------------------------------------------------
# Sub-score: Location (0-10)
# ------------------------------------------------------------------
def _location_score(location_str, willing_to_relocate):
    fit = location_fit(location_str)
    if fit == "preferred":
        return 10.0
    elif fit == "acceptable":
        return 7.0
    else:
        # Willing to relocate to Pune/Noida still counts
        return 5.0 if willing_to_relocate else 2.0


# ------------------------------------------------------------------
# Main scorer
# ------------------------------------------------------------------
def score_candidate(candidate):
    """Computes the full Layer 2 score for a single candidate.
    Returns a dict safe to serialize as JSON for the offline cache."""
    p = candidate["profile"]
    hist = candidate.get("career_history", [])
    signals = candidate.get("redrob_signals", {})

    yoe = p.get("years_of_experience", 0)
    yoe_months = yoe * 12

    # Compute all sub-signals
    title_signal = best_title_signal_in_history(p.get("current_title", ""), hist)
    skills = candidate.get("skills", [])
    evidence = score_description_evidence(hist, skills=skills)
    summary_boilerplate = is_boilerplate_summary(p.get("summary", ""))
    best_company_cat, _ = best_company_tier_in_history(hist)
    consulting_only = is_consulting_only_career(hist)

    # Sub-scores
    t_score = _title_score(title_signal)
    d_score = _description_score(evidence)
    c_score = _company_score(hist)
    y_score = _yoe_score(yoe)
    l_score = _location_score(p.get("location", ""), signals.get("willing_to_relocate", False))

    # Consulting-only is a hard disqualifier per JD, but we don't hard-exclude
    # here (Layer 1 already did) -- note it in components for auditability.
    # This value should never reach Layer 2 if Layer 1 ran correctly.
    if consulting_only:
        c_score = 0.0

    layer2_score = min(100.0, t_score + d_score + c_score + y_score + l_score)

    # --- Skill-set evidence (informational, not added to score directly) ---
    # Used to enrich the reasoning string.
    assessment_scores = signals.get("skill_assessment_scores", {})
    skill_names = [s["name"] for s in skills if s.get("proficiency") in ("advanced", "expert")]

    # --- Reasoning draft --------------------------------------------------
    evidence_phrases = []

    # Title evidence
    if title_signal["core_hits"]:
        evidence_phrases.append(title_signal["core_hits"][0].replace("-", " ").title())
    elif p.get("current_title"):
        evidence_phrases.append(p["current_title"])

    # Company evidence
    if best_company_cat in ("ai_native", "product_mainstream", "indian_tech", "global_bigtech"):
        # Find best company name
        for h in sorted(hist, key=lambda x: -_COMPANY_TIER_POINTS.get(
                classify_company(x.get("company", "")), 0)):
            company_name = h.get("company", "")
            cat = classify_company(company_name)
            if cat == best_company_cat:
                evidence_phrases.append(f"exp @ {company_name}")
                break

    # Description evidence
    must_hits = []
    for key, hits in evidence["must_have"].items():
        if hits:
            must_hits.extend(hits[:1])
    if must_hits:
        evidence_phrases.append(f"evidence: {', '.join(must_hits[:3])}")

    # Flags
    flags = []
    if summary_boilerplate:
        flags.append("generic summary")
    if title_signal["any_anti_pattern_title"]:
        flags.append("CV/speech background")
    if consulting_only:
        flags.append("consulting-only career")

    reasoning = "; ".join(evidence_phrases[:3])
    if flags:
        reasoning += f". Note: {', '.join(flags)}."
    if not reasoning.strip():
        reasoning = f"{p.get('current_title', 'Candidate')}, {yoe:.1f}yrs exp, {p.get('location', 'unknown location')}."

    return {
        "candidate_id": candidate["candidate_id"],
        "layer2_score": round(layer2_score, 4),
        "score_components": {
            "title_score": round(t_score, 4),
            "description_score": round(d_score, 4),
            "company_score": round(c_score, 4),
            "yoe_score": round(y_score, 4),
            "location_score": round(l_score, 4),
        },
        "signals": {
            "title_signal": title_signal,
            "evidence_must_have": evidence["must_have"],
            "evidence_nice_to_have": evidence["nice_to_have"],
            "best_company_category": best_company_cat,
            "consulting_only": consulting_only,
            "summary_boilerplate": summary_boilerplate,
            "advanced_skills": skill_names[:10],
            "yoe": yoe,
            "location": p.get("location", ""),
            "willing_to_relocate": signals.get("willing_to_relocate", False),
        },
        "reasoning_draft": reasoning,
    }
