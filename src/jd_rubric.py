"""
jd_rubric.py

The Senior AI Engineer JD is unusually explicit — almost a pre-written scoring
rubric. This module encodes it directly as structured rules.

Changes in v2:
- score_description_evidence() now returns per-category dicts with both the
  matched terms AND a recency_multiplier (0.45-1.0). Evidence in a role that
  ended 4+ years ago counts for roughly half of current-role evidence.
  Reasoning: a recruiter who found "Pinecone" buried in a 2019 role description
  would treat that very differently from someone using it today.
- Skills are still checked at full recency (they reflect current state).
"""

from datetime import date

TODAY = date(2026, 7, 1)   # competition reference date, matches noise_utils.py

# --- Title taxonomy ---
CORE_FIT_TITLE_KEYWORDS = [
    "ml engineer", "machine learning engineer", "ai engineer",
    "ai research engineer", "data scientist", "applied scientist",
    "applied ml engineer", "research engineer", "nlp engineer",
    "recommendation systems engineer", "recommendation engineer",
    "search engineer", "ranking engineer", "information retrieval",
]

ANTI_PATTERN_TITLE_KEYWORDS = [
    "computer vision engineer", "speech engineer", "robotics engineer",
    "speech recognition engineer",
]

SENIORITY_SIGNAL_KEYWORDS = {
    "junior":  ["junior", "associate"],
    "senior":  ["senior", "staff", "lead", "principal"],
}

# --- Evidence term lists ---
MUST_HAVE_EVIDENCE_TERMS = {
    "embeddings_retrieval_production": [
        "embedding", "sentence-transformers", "bge", "e5 ", "openai embeddings",
    ],
    "vector_db_hybrid_search": [
        "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
        "elasticsearch", "faiss", "hybrid search", "hybrid retrieval",
    ],
    "eval_framework_experience": [
        "ndcg", "mrr", " map ", "a/b test", "offline-online",
        "offline to online", "offline/online correlation",
    ],
}

NICE_TO_HAVE_EVIDENCE_TERMS = {
    "llm_finetuning":     ["lora", "qlora", "peft", "fine-tun"],
    "learning_to_rank":   ["learning-to-rank", "learning to rank", "xgboost", "lightgbm"],
    "hr_tech_exposure":   ["recruiting", "talent", "hr-tech", "hr tech", "ats "],
    "distributed_systems":["distributed system", "large-scale inference", "kafka", "spark"],
    "open_source":        ["open-source", "open source", "github", "oss "],
}

# --- Location rules ---
PREFERRED_LOCATIONS  = {"pune", "noida"}
ACCEPTABLE_LOCATIONS = {"pune", "noida", "hyderabad", "mumbai", "delhi",
                        "delhi ncr", "gurgaon", "gurugram"}
NOTICE_PERIOD_IDEAL_DAYS = 30
IDEAL_YOE_RANGE = (5, 9)

# --- ML/AI-relevant assessment skill names (for Layer 2 assessment bonus) ---
RELEVANT_ASSESSMENT_SKILLS = {
    "nlp", "machine learning", "information retrieval", "deep learning",
    "python", "fine-tuning llms", "image classification", "speech recognition",
    "embeddings", "transformers",
}


def _recency_multiplier(role):
    """Returns a 0.45-1.0 decay factor based on how recently a role ended."""
    if role.get("is_current"):
        return 1.0
    end_str = role.get("end_date")
    if not end_str:
        return 0.8
    try:
        end = date.fromisoformat(end_str)
    except ValueError:
        return 0.7
    years_ago = (TODAY - end).days / 365.0
    if years_ago <= 2:
        return 0.9
    elif years_ago <= 4:
        return 0.7
    else:
        return 0.45


def classify_title(title):
    t = (title or "").lower()
    core_hits  = [kw for kw in CORE_FIT_TITLE_KEYWORDS if kw in t]
    anti_hits  = [kw for kw in ANTI_PATTERN_TITLE_KEYWORDS if kw in t]
    seniority  = None
    for level, kws in SENIORITY_SIGNAL_KEYWORDS.items():
        if any(kw in t for kw in kws):
            seniority = level
    return {
        "is_core_fit":   len(core_hits) > 0 and len(anti_hits) == 0,
        "is_anti_pattern": len(anti_hits) > 0,
        "core_hits":     core_hits,
        "anti_hits":     anti_hits,
        "seniority_signal": seniority,
    }


def best_title_signal_in_history(current_title, career_history):
    titles = [current_title] + [h.get("title", "") for h in career_history]
    any_core_fit, any_anti = False, False
    all_core, all_anti, seniority_signals = set(), set(), set()
    for t in titles:
        c = classify_title(t)
        any_core_fit  = any_core_fit or c["is_core_fit"]
        any_anti      = any_anti     or c["is_anti_pattern"]
        all_core.update(c["core_hits"])
        all_anti.update(c["anti_hits"])
        if c["seniority_signal"]:
            seniority_signals.add(c["seniority_signal"])
    return {
        "any_core_fit_title":   any_core_fit,
        "any_anti_pattern_title": any_anti,
        "core_hits":   sorted(all_core),
        "anti_hits":   sorted(all_anti),
        "seniority_signals": sorted(seniority_signals),
    }


def score_description_evidence(career_history, skills=None):
    """
    Recency-aware evidence scoring.

    For each must-have and nice-to-have category, finds the BEST (most recent)
    role that contains a matching term.  Returns a dict where each category maps
    to:
        { "hits": [matched_term, ...], "recency_multiplier": float }

    Skills are checked at a fixed 0.85 multiplier (current profile, but not
    confirmed to be recent *work* — the candidate may have listed a skill they
    used years ago).

    Descriptions are de-duplicated before checking so that recycled paragraphs
    don't give a candidate artificial recency credit from multiple roles.
    """
    result = {"must_have": {}, "nice_to_have": {}}

    for category, term_dict in [("must_have", MUST_HAVE_EVIDENCE_TERMS),
                                 ("nice_to_have", NICE_TO_HAVE_EVIDENCE_TERMS)]:
        for key, terms in term_dict.items():
            best_hits, best_mult = [], 0.0
            seen_descs = set()

            for role in career_history:
                desc = role.get("description", "").strip().lower()
                if desc in seen_descs:
                    continue
                seen_descs.add(desc)

                role_hits = [t.strip() for t in terms if t in desc]
                if role_hits:
                    mult = _recency_multiplier(role)
                    if mult > best_mult:
                        best_mult = mult
                        best_hits = role_hits

            # Fall back to skills if no description hit
            if not best_hits and skills:
                skill_text = " ".join(s.get("name", "").lower() for s in skills)
                skill_hits = [t.strip() for t in terms if t in skill_text]
                if skill_hits:
                    best_hits = skill_hits
                    best_mult = 0.85  # skills are current but not confirmed recent work

            result[category][key] = {
                "hits":               best_hits,
                "recency_multiplier": round(best_mult, 2),
            }

    return result


def skill_assessment_bonus(signals):
    """Returns 0-3 additional points based on platform assessment scores for
    ML/retrieval-relevant skills.  These are objective, validated measures —
    stronger evidence than self-reported proficiency or endorsement counts.
    Added to description score before the 35-point cap."""
    assessments = signals.get("skill_assessment_scores", {})
    if not assessments:
        return 0.0
    relevant = [
        score for skill, score in assessments.items()
        if any(r in skill.lower() for r in RELEVANT_ASSESSMENT_SKILLS)
    ]
    if not relevant:
        return 0.0
    avg = sum(relevant) / len(relevant)
    if avg >= 80:
        return 3.0
    if avg >= 60:
        return 1.5
    return 0.5


def location_fit(location_str):
    loc = (location_str or "").lower()
    if any(p in loc for p in PREFERRED_LOCATIONS):
        return "preferred"
    if any(a in loc for a in ACCEPTABLE_LOCATIONS):
        return "acceptable"
    return "other"