"""
company_taxonomy.py

Built directly from the exhaustive 63-company list found via calibration_scan_v2
against the real 100K candidate pool. Five clean frequency bands that map directly
to expected real-world relevance.

Changes in v2:
- Added industry_bonus_for_fictional(): the 59.7% fictional-company pool is not
  uniformly uninformative. A fictional company in "Machine Learning" or "Search"
  industry carries real signal that gets completely lost if we treat all fictional
  companies as neutral. This function extracts that signal.
"""

CONSULTING_COMPANIES = {
    "infosys", "wipro", "tcs", "accenture", "capgemini", "hcl", "mindtree",
    "cognizant", "tech mahindra", "mphasis",
}

FICTIONAL_COMPANIES = {
    "wayne enterprises", "initech", "pied piper", "globex inc", "acme corp",
    "dunder mifflin", "hooli", "stark industries",
}

PRODUCT_MAINSTREAM_COMPANIES = {
    "swiggy", "cred", "razorpay", "zomato", "flipkart",
}

INDIAN_TECH_COMPANIES = {
    "meesho", "inmobi", "nykaa", "zoho", "freshworks", "vedantu", "ola",
    "paytm", "byju's", "upgrad", "policybazaar", "dream11", "pharmeasy",
    "phonepe", "unacademy",
}

AI_NATIVE_COMPANIES = {
    "genpact ai", "sarvam ai", "aganitha", "rephrase.ai", "niramai",
    "glance", "haptik", "wysa", "krutrim", "saarthi.ai", "verloop.io",
    "mad street den", "yellow.ai", "locobuzz", "observe.ai",
}

GLOBAL_BIGTECH_COMPANIES = {
    "meta", "google", "netflix", "amazon", "microsoft", "salesforce",
    "linkedin", "apple", "adobe", "uber",
}

COMPANY_WEIGHTS = {
    "consulting":          -1.0,
    "fictional":            0.0,
    "product_mainstream":   1.0,
    "indian_tech":          1.0,
    "ai_native":            2.5,
    "global_bigtech":       1.5,
    "other":                0.5,
}

# Industries that suggest real ML/retrieval work, used to give fictional
# companies a non-zero signal when their industry tag is informative.
_ML_AI_INDUSTRIES = {
    "machine learning", "artificial intelligence", "information retrieval",
    "search", "recommendation systems", "natural language processing",
    "deep learning", "data science", "ai", "nlp",
}


def classify_company(name):
    n = (name or "").lower().strip()
    if n in CONSULTING_COMPANIES:
        return "consulting"
    if n in FICTIONAL_COMPANIES:
        return "fictional"
    if n in PRODUCT_MAINSTREAM_COMPANIES:
        return "product_mainstream"
    if n in INDIAN_TECH_COMPANIES:
        return "indian_tech"
    if n in AI_NATIVE_COMPANIES:
        return "ai_native"
    if n in GLOBAL_BIGTECH_COMPANIES:
        return "global_bigtech"
    return "other"


def company_weight(name):
    return COMPANY_WEIGHTS[classify_company(name)]


def industry_bonus_for_fictional(career_history_entry):
    """Returns a 0-5 point bonus for fictional-company roles whose industry
    tag indicates genuine ML/AI work. Used in Layer 2's company score to
    avoid treating every fictional-company role as equally uninformative.
    The bonus brings the effective score up to indian_tech tier (5+5=10 vs 12).
    """
    industry = (career_history_entry.get("industry") or "").lower()
    if any(kw in industry for kw in _ML_AI_INDUSTRIES):
        return 5.0
    return 0.0


def best_company_tier_in_history(career_history):
    """Returns the highest-weight company classification found anywhere in
    the candidate's full career history, plus the best company name and its
    associated industry bonus (for fictional companies)."""
    best_cat, best_w = "other", float("-inf")
    best_name = ""
    best_industry_bonus = 0.0
    best_tenure_months = 0

    for h in career_history:
        cat = classify_company(h.get("company", ""))
        w = COMPANY_WEIGHTS[cat]
        ind_bonus = industry_bonus_for_fictional(h) if cat == "fictional" else 0.0

        # Effective weight includes industry bonus for fictional companies
        eff_w = w + (ind_bonus / 10.0)  # normalised so bonus doesn't dominate

        if eff_w > best_w:
            best_cat, best_w = cat, eff_w
            best_name = h.get("company", "")
            best_industry_bonus = ind_bonus
            best_tenure_months = h.get("duration_months", 0)

    return best_cat, best_w, best_name, best_tenure_months, best_industry_bonus


def is_consulting_only_career(career_history):
    """True only if EVERY employer in the candidate's full history is a
    real consulting/IT-services firm. Currently-at-consulting-but-has-prior-
    product-experience is explicitly fine per the JD and NOT flagged here."""
    cats = [classify_company(h.get("company", "")) for h in career_history]
    return len(cats) > 0 and all(c == "consulting" for c in cats)