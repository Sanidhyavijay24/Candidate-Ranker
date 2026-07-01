"""
behavioral_signals.py

Normalizes the 23 redrob_signals fields into a 0-1 behavioral score.

This layer is critical for two reasons:
  1. 27.3% of candidates share identical career fingerprints (same company+title
     sequence) -- for these behavioral twins, behavioral signals ARE the only
     legitimate differentiator.
  2. The JD explicitly calls out engagement and availability signals:
     "notice period < 30 days preferred", "open to work", "actively applying".

Sentinel handling:
  github_activity_score = -1   -> not linked, skip (not "no activity")
  offer_acceptance_rate = -1   -> no offer history, skip (not "rejects everything")
  open_to_work_flag = False    -> real signal (not seeking), mild penalty
"""

from noise_utils import normalize_signal, last_active_recency_score, safe_signal
from jd_rubric import NOTICE_PERIOD_IDEAL_DAYS

# ------------------------------------------------------------------
# Component weights (must sum to 1.0)
# ------------------------------------------------------------------
# Weights reflect how explicitly the JD mentions each dimension.
# Behavioral engagement signals weight most heavily because:
#   - The JD says active platform engagement is a positive signal
#   - They're the primary differentiator for the 27% career-fingerprint twins

BEHAVIORAL_WEIGHTS = {
    "availability_score":      0.25,  # open_to_work + notice_period + willing_to_relocate
    "engagement_score":        0.25,  # recency, applications_submitted_30d, response_rate
    "reliability_score":       0.20,  # interview_completion_rate, offer_acceptance_rate
    "profile_quality_score":   0.15,  # completeness, verified contact, linkedin_connected
    "external_validation":     0.15,  # github_activity, saved_by_recruiters, connections
}


def _availability_score(signals, location_str):
    """How ready/available is this candidate?"""
    score = 0.0
    weight = 0.0

    # open_to_work (boolean, real signal not sentinel)
    score += 1.0 if signals.get("open_to_work_flag") else 0.2
    weight += 1.0

    # notice_period_days: <30 ideal, <=60 acceptable, >90 mild penalty
    notice = signals.get("notice_period_days")
    if notice is not None:
        if notice <= NOTICE_PERIOD_IDEAL_DAYS:
            np_score = 1.0
        elif notice <= 60:
            np_score = 0.7
        elif notice <= 90:
            np_score = 0.45
        else:
            np_score = 0.2
        score += np_score
        weight += 1.0

    # willing_to_relocate (binary but important for Pune/Noida requirement)
    if signals.get("willing_to_relocate"):
        score += 0.8
    else:
        score += 0.5  # not penalizing -- they might already be in the right city
    weight += 0.5

    return score / weight if weight > 0 else 0.5


def _engagement_score(signals):
    """How actively engaged is this candidate on the platform?"""
    scores = []

    # Recency of last activity
    recency = last_active_recency_score(signals.get("last_active_date"))
    scores.append(recency)

    # Recruiter response rate (real 0-1, no sentinel)
    response_rate = signals.get("recruiter_response_rate")
    if response_rate is not None:
        scores.append(response_rate)

    # avg_response_time_hours: lower is better; >200hrs is sluggish
    # normalize inverse: 0hrs -> 1.0, 200+hrs -> 0.0
    response_time = signals.get("avg_response_time_hours")
    if response_time is not None and response_time >= 0:
        scores.append(max(0.0, 1.0 - response_time / 200.0))

    # applications_submitted_30d: some activity is good; extreme spray-apply
    # (>10 in 30d) is slightly concerning. Score peaks around 2-5.
    apps = signals.get("applications_submitted_30d", 0)
    if apps == 0:
        app_score = 0.2  # passive/inactive
    elif apps <= 5:
        app_score = 0.8
    elif apps <= 10:
        app_score = 1.0
    else:
        app_score = 0.7  # spray-apply pattern, mild discount
    scores.append(app_score)

    return sum(scores) / len(scores) if scores else 0.5


def _reliability_score(signals):
    """Does this candidate follow through?"""
    scores = []

    # interview_completion_rate: fraction of scheduled interviews attended
    icr = signals.get("interview_completion_rate")
    if icr is not None:
        scores.append(float(icr))

    # offer_acceptance_rate: -1 is sentinel (no history), not bad
    oar = safe_signal(signals.get("offer_acceptance_rate"), sentinel=-1)
    if oar is not None:
        scores.append(float(oar))

    return sum(scores) / len(scores) if scores else 0.5


def _profile_quality_score(signals):
    """Profile completeness and contact verification."""
    score = 0.0
    weight = 0.0

    # Profile completeness 0-100
    completeness = signals.get("profile_completeness_score", 0)
    score += completeness / 100.0
    weight += 1.0

    # Verified contact adds trust
    verified = (
        (1.0 if signals.get("verified_email") else 0.0) +
        (1.0 if signals.get("verified_phone") else 0.0)
    ) / 2.0
    score += verified
    weight += 1.0

    # LinkedIn connected adds external verifiability
    score += 0.8 if signals.get("linkedin_connected") else 0.4
    weight += 0.8

    return score / weight if weight > 0 else 0.5


def _external_validation_score(signals):
    """External signals of technical credibility."""
    scores = []

    # GitHub activity score: -1 = no GitHub linked (not zero)
    github = safe_signal(signals.get("github_activity_score"), sentinel=-1)
    if github is not None:
        scores.append(github / 100.0)
    # If no GitHub: don't add to scores at all (pure missing, no penalty)

    # Saved by recruiters in last 30d -- others found them worth shortlisting
    saved = signals.get("saved_by_recruiters_30d", 0)
    # log-scaled, peaks around 10 saves
    import math
    scores.append(min(1.0, math.log1p(saved) / math.log1p(10)))

    # Connection count: proxy for network depth, log-scaled
    connections = signals.get("connection_count", 0)
    scores.append(min(1.0, math.log1p(connections) / math.log1p(500)))

    # Endorsements received (platform-level)
    endorsements = signals.get("endorsements_received", 0)
    scores.append(min(1.0, math.log1p(endorsements) / math.log1p(50)))

    # skill_assessment_scores: if any completed, average them as a real signal
    assessments = signals.get("skill_assessment_scores", {})
    if assessments:
        avg_assessment = sum(assessments.values()) / len(assessments)
        scores.append(avg_assessment / 100.0)

    return sum(scores) / len(scores) if scores else 0.5


# ------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------
def behavioral_score(candidate):
    """Returns a 0-1 behavioral score and its component breakdown."""
    signals = candidate.get("redrob_signals", {})
    location = candidate["profile"].get("location", "")

    components = {
        "availability_score": _availability_score(signals, location),
        "engagement_score":   _engagement_score(signals),
        "reliability_score":  _reliability_score(signals),
        "profile_quality_score": _profile_quality_score(signals),
        "external_validation":   _external_validation_score(signals),
    }

    composite = sum(
        components[k] * BEHAVIORAL_WEIGHTS[k]
        for k in BEHAVIORAL_WEIGHTS
    )

    return round(composite, 6), {k: round(v, 4) for k, v in components.items()}
