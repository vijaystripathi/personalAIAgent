import re

PII_PATTERNS = [
    re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"),                # SSN-ish
    re.compile(r"\b(?:\+?\d{1,3}[-\s]?)?\d{10}\b"),                # phone (with optional country code)
    re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w{2,}\b"),                  # email
    re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),                    # credit card 4-4-4-4
    re.compile(r"\b(?:\d[ -]?){13,19}\d\b"),                       # generic long digit sequences
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I),                   # PAN (India)
]

def scrub_pii(text: str) -> str:
    redacted = text
    for pat in PII_PATTERNS:
        redacted = pat.sub("[REDACTED]", redacted)
    return redacted
