"""
layer2_scorer.py

Structured scoring for the shortlisted candidates. Runs OFFLINE (precompute.py).

Changes in v2:
1. Recency-aware description scoring — evidence in old roles counts less.
2. Must-have completeness bonus (+5 if all three must-haves are hit).
3. Career trajectory sub-score (0-5 bonus): seniority + company-tier progression.
4. Skill assessment scores integrated into structural scoring (not just behavioral).
5. Industry field bonus for fictional companies.
6. Better reasoning string: includes tenure, notice period, seniority level.

Score dimensions (max 100 before cap):
  title_score         0-25   title taxonomy, seniority, anti-pattern penalty
  description_score   0-35   recency-weighted must-have/nice-to-have evidence
                             + assessment bonus (3) + completeness bonus (5)
  company_score       0-20   5-tier taxonomy + fictional industry bonus
  yoe_score           0-7    (reduced from 10 to make room for trajectory)
  location_score      0-8    (reduced from 10 to make room for trajectory)
  trajectory_bonus    0-5    career seniority + company tier progression

Total before cap: 25+35+20+7+8+5 = 100. Cap still applied at 100.
"""

from datetime import date
from company_taxonomy import (
    classify_company, best_company_tier_in_history,
    is_consulting_only_career, COMPANY_WEIGHTS,
    industry_bonus_for_fictional,
)
from jd_rubric import (
    best_title_signal_in_history, score_description_evidence,
    location_fit, skill_assessment_bonus,
    IDEAL_YOE_RANGE, NOTICE_PERIOD_IDEAL_DAYS,
)
from noise_utils import is_boilerplate_summary

TODAY = date(2026, 7, 1)

# ------------------------------------------------------------------
# Title sub-score (0-25)
# ------------------------------------------------------------------
def _title_score(title_signal):
    score = 0.0
    if title_signal["any_core_fit_title"]:
        score += 20.0
    if "senior" in title_signal["seniority_signals"]:
        score += 5.0
    elif "junior" in title_signal["seniority_signals"]:
        score -= 5.0
    if title_signal["any_anti_pattern_title"] and not title_signal["any_core_fit_title"]:
        score = max(score - 15.0, -5.0)
    elif title_signal["any_anti_pattern_title"]:
        score -= 5.0
    return max(0.0, min(25.0, score))


# ------------------------------------------------------------------
# Description sub-score (0-35) with recency + completeness bonus
# ------------------------------------------------------------------
def _description_score(evidence, assessment_bonus):
    score = 0.0
    must = evidence["must_have"]

    # Must-haves: base points × recency multiplier
    score += 12.0 * must["embeddings_retrieval_production"]["recency_multiplier"] \
        if must["embeddings_retrieval_production"]["hits"] else 0.0
    score += 10.0 * must["vector_db_hybrid_search"]["recency_multiplier"] \
        if must["vector_db_hybrid_search"]["hits"] else 0.0
    score +=  8.0 * must["eval_framework_experience"]["recency_multiplier"] \
        if must["eval_framework_experience"]["hits"] else 0.0

    # Completeness bonus: all three must-haves confirmed — full retrieval stack
    all_three = all(
        must[k]["hits"] for k in (
            "embeddings_retrieval_production",
            "vector_db_hybrid_search",
            "eval_framework_experience",
        )
    )
    if all_three:
        score += 5.0

    # Platform assessment bonus (objective evidence of actual skill)
    score += assessment_bonus

    # Nice-to-haves (up to 5 points)
    nice = evidence["nice_to_have"]
    bonus = 0.0
    if nice["learning_to_rank"]["hits"]:     bonus += 2.0
    if nice["llm_finetuning"]["hits"]:       bonus += 1.0
    if nice["distributed_systems"]["hits"]:  bonus += 1.0
    if nice["open_source"]["hits"]:          bonus += 0.5
    if nice["hr_tech_exposure"]["hits"]:     bonus += 0.5
    score += min(5.0, bonus)

    return min(35.0, score)


# ------------------------------------------------------------------
# Company sub-score (0-20)
# ------------------------------------------------------------------
_COMPANY_TIER_POINTS = {
    "ai_native":          20.0,
    "global_bigtech":     16.0,
    "product_mainstream": 14.0,
    "indian_tech":        12.0,
    "other":               8.0,
    "fictional":           5.0,
    "consulting":          0.0,
}

def _company_score(career_history):
    best_cat, _, best_name, _, ind_bonus = best_company_tier_in_history(career_history)
    base = _COMPANY_TIER_POINTS.get(best_cat, 5.0)
    # Industry bonus brings AI/ML fictional companies up to near indian_tech level
    return min(20.0, base + ind_bonus)


# ------------------------------------------------------------------
# YOE sub-score (0-7, reduced from 10 to make room for trajectory)
# ------------------------------------------------------------------
def _yoe_score(yoe):
    lo, hi = IDEAL_YOE_RANGE
    if lo <= yoe <= hi:
        return 7.0
    elif yoe < lo:
        return max(0.0, 7.0 * (yoe - 2.0) / (lo - 2.0))
    else:
        return max(4.0, 7.0 - (yoe - hi) * 0.4)


# ------------------------------------------------------------------
# Location sub-score (0-8, reduced from 10)
# ------------------------------------------------------------------
def _location_score(location_str, willing_to_relocate):
    fit = location_fit(location_str)
    if fit == "preferred":
        return 8.0
    elif fit == "acceptable":
        return 5.5
    else:
        return 3.5 if willing_to_relocate else 1.5


# ------------------------------------------------------------------
# Career trajectory bonus (0-5)
# Compares first half vs second half of career history for seniority
# and company tier progression.
# ------------------------------------------------------------------
_TITLE_SENIORITY = {
    "junior": 1, "associate": 1, "intern": 1,
    "analyst": 2, "engineer": 2, "developer": 2,
    "scientist": 2, "manager": 2, "specialist": 2,
    "senior": 3, "lead": 3, "sr.": 3,
    "staff": 4, "principal": 4,
    "director": 5, "vp": 5, "head of": 5,
}

def _title_seniority_level(title):
    t = (title or "").lower()
    best = 2  # default: mid-level
    for kw, level in _TITLE_SENIORITY.items():
        if kw in t and level > best:
            best = level
    return best

def _trajectory_bonus(career_history):
    if len(career_history) < 2:
        return 2.0   # neutral for very short careers

    hist = sorted(career_history, key=lambda h: h.get("start_date", ""))
    mid  = max(1, len(hist) // 2)
    early  = hist[:mid]
    recent = hist[mid:]

    early_sen  = sum(_title_seniority_level(h["title"]) for h in early)  / len(early)
    recent_sen = sum(_title_seniority_level(h["title"]) for h in recent) / len(recent)

    early_co   = sum(COMPANY_WEIGHTS.get(classify_company(h.get("company", "")), 0.5)
                     for h in early)  / len(early)
    recent_co  = sum(COMPANY_WEIGHTS.get(classify_company(h.get("company", "")), 0.5)
                     for h in recent) / len(recent)

    seniority_up = recent_sen  > early_sen
    company_up   = recent_co   >= early_co

    if seniority_up and company_up:
        return 5.0   # clear upward trajectory on both dimensions
    elif seniority_up or company_up:
        return 3.0   # upward on one dimension
    elif abs(recent_sen - early_sen) < 0.3:
        return 2.0   # flat but stable
    else:
        return 0.5   # declining (could be voluntary, but worth flagging)


# ------------------------------------------------------------------
# Reasoning string (recruiter-quality)
# ------------------------------------------------------------------
def _build_reasoning(p, title_signal, evidence, best_cat, best_name,
                     best_tenure_months, yoe, signals, boilerplate,
                     trajectory_bonus):
    parts = []
    flags = []

    # Title + YOE
    seniority = ""
    if "senior" in title_signal["seniority_signals"]:
        seniority = "Senior "
    elif "junior" in title_signal["seniority_signals"]:
        seniority = "Junior "

    role_label = (title_signal["core_hits"][0].replace("-", " ").title()
                  if title_signal["core_hits"]
                  else p.get("current_title", "Candidate"))

    yoe_str = f"{yoe:.0f}yr" if yoe == int(yoe) else f"{yoe:.1f}yr"
    parts.append(f"{yoe_str} {seniority}{role_label}")

    # Best company + tenure
    if best_name and best_cat not in ("fictional", "consulting", "other"):
        tenure_str = (f"{best_tenure_months // 12}yr"
                      if best_tenure_months >= 12
                      else f"{best_tenure_months}mo")
        parts.append(f"{tenure_str} @ {best_name}")

    # Evidence hits (most recent category first)
    must = evidence["must_have"]
    hit_terms = []
    for key in ("embeddings_retrieval_production", "vector_db_hybrid_search",
                "eval_framework_experience"):
        hits = must[key]["hits"]
        if hits:
            hit_terms.append(hits[0].strip())
    if hit_terms:
        parts.append(f"stack: {', '.join(hit_terms[:3])}")

    # Location + availability
    avail = []
    loc_fit = location_fit(p.get("location", ""))
    if loc_fit == "preferred":
        city = p.get("location", "").split(",")[0]
        avail.append(city)
    notice = signals.get("notice_period_days")
    if notice is not None and notice <= 30:
        avail.append(f"{notice}d notice")
    if avail:
        parts.append(" / ".join(avail))

    # Trajectory
    if trajectory_bonus >= 4.0:
        parts.append("↑ trajectory")

    # Flags
    if boilerplate:
        flags.append("generic summary")
    if title_signal["any_anti_pattern_title"]:
        flags.append("CV/speech background noted")

    reasoning = "; ".join(parts)
    if flags:
        reasoning += f" [note: {', '.join(flags)}]"

    return reasoning


# ------------------------------------------------------------------
# Main scorer
# ------------------------------------------------------------------
def score_candidate(candidate):
    p       = candidate["profile"]
    hist    = candidate.get("career_history", [])
    signals = candidate.get("redrob_signals", {})
    skills  = candidate.get("skills", [])

    yoe        = p.get("years_of_experience", 0)
    boilerplate = is_boilerplate_summary(p.get("summary", ""))

    title_signal = best_title_signal_in_history(p.get("current_title", ""), hist)
    evidence     = score_description_evidence(hist, skills=skills)
    assess_bonus = skill_assessment_bonus(signals)
    best_cat, _, best_name, best_tenure, _ = best_company_tier_in_history(hist)
    consulting_only = is_consulting_only_career(hist)

    t_score   = _title_score(title_signal)
    d_score   = _description_score(evidence, assess_bonus)
    c_score   = _company_score(hist)
    y_score   = _yoe_score(yoe)
    l_score   = _location_score(
        p.get("location", ""), signals.get("willing_to_relocate", False))
    traj_bonus = _trajectory_bonus(hist)

    if consulting_only:
        c_score = 0.0

    layer2_score = min(100.0, t_score + d_score + c_score + y_score + l_score + traj_bonus)

    reasoning = _build_reasoning(
        p, title_signal, evidence, best_cat, best_name, best_tenure,
        yoe, signals, boilerplate, traj_bonus)

    return {
        "candidate_id": candidate["candidate_id"],
        "layer2_score": round(layer2_score, 4),
        "score_components": {
            "title_score":      round(t_score, 4),
            "description_score": round(d_score, 4),
            "company_score":    round(c_score, 4),
            "yoe_score":        round(y_score, 4),
            "location_score":   round(l_score, 4),
            "trajectory_bonus": round(traj_bonus, 4),
            "assessment_bonus": round(assess_bonus, 4),
        },
        "signals": {
            "title_signal":           title_signal,
            "evidence_must_have":     {k: v for k, v in evidence["must_have"].items()},
            "evidence_nice_to_have":  {k: v for k, v in evidence["nice_to_have"].items()},
            "all_three_must_haves":   all(
                evidence["must_have"][k]["hits"]
                for k in ("embeddings_retrieval_production",
                          "vector_db_hybrid_search",
                          "eval_framework_experience")
            ),
            "best_company_category":  best_cat,
            "best_company_name":      best_name,
            "best_tenure_months":     best_tenure,
            "consulting_only":        consulting_only,
            "summary_boilerplate":    boilerplate,
            "yoe":                    yoe,
            "location":               p.get("location", ""),
            "notice_period_days":     signals.get("notice_period_days"),
            "willing_to_relocate":    signals.get("willing_to_relocate", False),
        },
        "reasoning_draft": reasoning,
    }