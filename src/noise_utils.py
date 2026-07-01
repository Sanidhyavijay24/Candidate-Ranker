"""
noise_utils.py

Utilities for handling the two kinds of data issues in the candidate pool:

  1. Background noise (~13-72% of candidates depending on the field) --
     things like salary inversion, skill_duration > yoe, duplicate
     descriptions, edu-career gaps. These are NOT signals; treat them
     defensively (cap, skip, ignore) rather than penalizing.

  2. True honeypots (~68 candidates, ~0.068%) -- subtly impossible
     profiles built to disqualify submissions that don't look carefully.
     These are hard-excluded before any scoring.
"""

from datetime import date

# ------------------------------------------------------------------
# Honeypot detection
# ------------------------------------------------------------------
# Two independent signals (zero overlap in the full 100K scan):
#   Signal A: >=2 skills claimed as expert/advanced with <=2 months duration
#   Signal B: years_of_experience vs sum(career_history durations) mismatch > 2.5 yrs
#
# Per the spec, honeypots in top 100 > 10% = disqualification.
# With ~68 true honeypots in 100K, the risk is real but manageable with
# a hard-exclude rule.  We recompute fresh from the data on every Layer 1
# run rather than hardcoding the 68 IDs, so the rule is auditable.

def is_honeypot(candidate):
    """Returns (bool, list[str] of reasons).
    Hard-excludes from ALL downstream scoring -- never reaches Layer 2/3."""
    reasons = []

    # Signal A: implausible skill claims
    high_prof_zero_dur = [
        s["name"] for s in candidate.get("skills", [])
        if s.get("proficiency") in ("expert", "advanced")
        and s.get("duration_months", 0) <= 2
    ]
    if len(high_prof_zero_dur) >= 2:
        reasons.append(f"skill_pattern({high_prof_zero_dur})")

    # Signal B: YOE vs career history sum
    yoe = candidate["profile"].get("years_of_experience", 0)
    total_months = sum(h.get("duration_months", 0) for h in candidate.get("career_history", []))
    if abs(total_months / 12 - yoe) > 2.5:
        reasons.append(f"yoe_mismatch(yoe={yoe:.1f}, sum={total_months/12:.1f})")

    return len(reasons) > 0, reasons


# ------------------------------------------------------------------
# Description deduplication
# ------------------------------------------------------------------
# 36% of candidates have recycled descriptions across career_history entries.
# Counting duplicates would artificially inflate the evidence score for
# candidates whose single good description happens to be attached to 3 roles.

def deduped_career_text(career_history):
    """Returns a single lowercased string built from the SET of unique
    description texts across the full career history."""
    unique_descs = set(h.get("description", "").strip() for h in career_history)
    return " ".join(unique_descs).lower()


def is_boilerplate_summary(summary):
    """Detects templated summary text that carries no real signal.
    A summary matching any of these patterns should be discounted from
    the 'narrative quality' scoring component (but NOT penalized --
    plenty of genuine candidates have generic summaries)."""
    if not summary:
        return True
    BOILERPLATE_FRAGMENTS = [
        "my professional background is in marketing manager",
        "i've spent my career in marketing manager roles",
        "open to roles where i can apply my domain expertise alongside emerging ai",
        "i've experimented with chatgpt and a few other tools for productivity",
    ]
    s = summary.lower().strip()
    return any(fragment in s for fragment in BOILERPLATE_FRAGMENTS)


# ------------------------------------------------------------------
# Skill signal normalization
# ------------------------------------------------------------------
# skill.duration_months > yoe*12 is common noise (13.4% of pool).
# skill.duration_months = -1 doesn't exist per schema, but 0 is real and
# means "used briefly" (not "never used"). Don't treat 0-month skills
# as worthless -- proficiency + endorsements carry more signal anyway.

def safe_skill_duration(skill, yoe_months):
    """Returns a capped, trustworthy skill duration in months.
    Caps at the candidate's total experience to prevent inflation."""
    raw = skill.get("duration_months", 0) or 0
    return min(raw, max(yoe_months, 1))


def skill_strength(skill, yoe_months):
    """Returns a 0-1 normalized skill strength combining proficiency,
    endorsements, and (capped) duration. Used for skill-set matching
    in Layer 2, NOT as a standalone ranking signal."""
    PROFICIENCY_SCORES = {"beginner": 0.2, "intermediate": 0.5, "advanced": 0.8, "expert": 1.0}
    prof = PROFICIENCY_SCORES.get(skill.get("proficiency", "beginner"), 0.2)

    # Endorsements: log-scaled, saturates around 50 endorsements
    import math
    endorsements = max(0, skill.get("endorsements", 0))
    endorse_score = min(1.0, math.log1p(endorsements) / math.log1p(50))

    # Duration: fraction of total career spent on this skill, capped at 0.5
    dur = safe_skill_duration(skill, yoe_months)
    dur_score = min(0.5, dur / max(yoe_months, 1))

    # Also use platform assessment scores if available (caller should pass these in)
    return 0.5 * prof + 0.3 * endorse_score + 0.2 * dur_score


# ------------------------------------------------------------------
# Redrob signal sentinel handling
# ------------------------------------------------------------------
# github_activity_score = -1 means "no GitHub linked" (not "terrible engineer")
# offer_acceptance_rate = -1 means "no offer history" (not "rejects all offers")
# These must be treated as MISSING, not as 0 or worst-case.

SENTINEL_MISSING = -1

def safe_signal(value, sentinel=SENTINEL_MISSING, default=None):
    """Returns None if the value is the sentinel, else the value.
    Callers should handle None as 'skip this signal, don't penalize'."""
    if value == sentinel:
        return default
    return value


def normalize_signal(value, lo, hi, sentinel=SENTINEL_MISSING):
    """Normalizes a redrob signal to [0, 1]. Returns None if sentinel."""
    v = safe_signal(value, sentinel)
    if v is None:
        return None
    return max(0.0, min(1.0, (v - lo) / (hi - lo) if hi > lo else 0.0))


# ------------------------------------------------------------------
# Recency scoring
# ------------------------------------------------------------------
TODAY = date(2026, 7, 1)  # locked to competition date

def last_active_recency_score(last_active_date_str):
    """Returns a 0-1 score for how recently a candidate was active.
    Decays linearly from 1.0 (active today) to 0.0 (inactive 365+ days)."""
    if not last_active_date_str:
        return 0.2  # unknown, mild penalty
    try:
        last = date.fromisoformat(last_active_date_str)
    except ValueError:
        return 0.2
    days_ago = (TODAY - last).days
    return max(0.0, 1.0 - days_ago / 365.0)
