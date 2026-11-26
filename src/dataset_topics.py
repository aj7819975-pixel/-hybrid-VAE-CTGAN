"""Conservative topic labels for the bundled pretrained dataset catalog.

These labels organize the Combine datasets picker. They do not establish a
record-level relationship; fusion still checks shared fields and values.
"""

from __future__ import annotations

import re


TOPIC_RULES: dict[str, tuple[tuple[str, str], ...]] = {
    "finance": (
        (r"\bloan\b|\bloandata\b", "Loan"),
        (r"\bcredit\b", "Credit"),
    ),
    "agriculture": (
        (r"\bcrop\b|\bfertilizer\b", "Crops"),
        (r"\bapple\b|\bbanana\b|\bbean\b", "Produce quality"),
        (r"\biot\b|\bsensor\b|\bactuator\b", "Farm sensors"),
        (r"\bfarm\b", "Farm planning"),
    ),
    "ecommerce": (
        (r"\bfraud\b", "Fraud"),
        (r"\bbakery\b", "Bakery"),
        (r"customer orders revenue and products", "Customer orders"),
        (r"\bcustomer\b|\bshopping\b", "Customers"),
        (r"\breview\b", "Reviews"),
        (r"\bcourse\b|\bcommunity\b", "Community and courses"),
        (r"\border\b|\borders\b", "Orders"),
        (r"\bsales\b|\btransaction\b|\bfmcg\b", "Sales and transactions"),
    ),
    "education": (
        (r"\bdropout\b|\bgraduation\b|\bsuccess\b", "Student outcomes"),
        (r"\bperformance\b|\bachievement\b", "Student performance"),
        (r"\bcareer\b", "Careers"),
        (r"\bcollege\b|\bmajor\b", "College studies"),
    ),
    "healthcare": (
        (r"\bheart\b|\bcardiovascular\b", "Heart health"),
        (r"\bdiabetes\b", "Diabetes"),
        (r"\bcancer\b", "Cancer"),
        (r"\bliver\b|\bkidney\b", "Organ disease"),
        (r"\bstroke\b", "Stroke"),
        (r"\bvision\b|\beye\b", "Eye health"),
        (r"\bcovid\b", "Infectious disease"),
        (r"\bhospital\b", "Hospitals"),
        (r"\brecord\b|\bpatient\b|\bmedical data\b", "Patient records"),
        (r"\bhealth risk\b", "Health risk"),
    ),
    "weather_environment": (
        (r"\bcharging\b|\bev\b", "EV charging"),
        (r"\bweather\b|\brain\b", "Weather"),
    ),
    "entertainment": ((r"\btitle\b|\bdisney\b", "Streaming titles"),),
}


def dataset_topic(domain: str, name: str) -> str:
    """Return a stable, user-facing topic within a domain."""
    normalized = re.sub(r"[_-]+", " ", str(name).casefold())
    for pattern, label in TOPIC_RULES.get(str(domain).casefold(), ()):
        if re.search(pattern, normalized):
            return label
    return "Other datasets"
