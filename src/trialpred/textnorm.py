"""Text normalisation: drug-name keys, sponsor keys, and stop-reason classification."""

from __future__ import annotations

import re

# ------------------------------------------------------------------ drugs

_NON_DRUG = re.compile(
    r"placebo|vehicle|sham|saline|standard of care|standard care|best supportive|"
    r"usual care|soc\b|observation|no treatment|no intervention|control\b|dummy|matching",
    re.I,
)
_DOSE = re.compile(r"\b\d+(\.\d+)?\s*(mg|mcg|ug|µg|g|ml|iu|units?|%|mg/kg|mg/m2)\b", re.I)
_STOP_WORDS = {
    "tablet", "tablets", "capsule", "capsules", "injection", "infusion", "oral", "solution",
    "suspension", "cream", "gel", "ointment", "hydrochloride", "hcl", "sodium", "potassium",
    "phosphate", "sulfate", "mesylate", "maleate", "acetate", "citrate", "tartrate", "besylate",
    "succinate", "fumarate", "calcium", "dihydrate", "monohydrate", "extended", "release", "er",
    "xr", "sr", "ir", "dose", "doses", "low", "high", "mid", "arm", "cohort", "part", "regimen",
    "iv", "sc", "subcutaneous", "intravenous", "film", "coated", "drug", "study", "the", "of",
    "and", "with", "plus", "combination", "for", "in", "a", "b", "c", "level", "fixed", "once",
    "daily", "weekly", "twice", "biological", "product", "kit", "powder", "for", "use",
}


def drug_key(name: str | None) -> str | None:
    """Normalise one drug name to a matching key ('Sitagliptin Phosphate 100 mg' -> 'sitagliptin')."""
    if not name or _NON_DRUG.search(name):
        return None
    s = _DOSE.sub(" ", re.sub("[™®©]", " ", name).lower())  # strip TM / (R) / (C)
    words = [w for w in re.split(r"[^a-z0-9\-]+", s) if w and w not in _STOP_WORDS]
    key = "".join(re.sub(r"[^a-z0-9]", "", w) for w in words)
    if len(key) < 4 or key.isdigit():
        return None
    return key


def drug_keys(name: str | None, other_names: list[str] | None = None) -> set[str]:
    """All keys for an intervention, splitting combos and parentheticals ('X (MK-1) + Y')."""
    keys: set[str] = set()
    for n in [name, *(other_names or [])]:
        if not n or _NON_DRUG.search(n):
            continue
        for piece in re.split(r"[()\[\]/+,;]| and | plus | with ", n, flags=re.I):
            k = drug_key(piece)
            if k:
                keys.add(k)
    return keys


# ------------------------------------------------------------------ sponsors

_CORP = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|plc|ag|sa|nv|gmbh|kg|"
    r"a/s|as|ab|spa|bv|kk|pharmaceuticals?|pharma|therapeutics|biosciences?|biotech(nology)?|"
    r"biopharma(ceuticals)?|laboratories|labs?|holdings?|group|international|research|"
    r"development|global|usa|us|the)\b\.?",
    re.I,
)


def sponsor_key(name: str | None) -> str | None:
    """'Merck Sharp & Dohme LLC' -> 'merck sharp dohme'. Used to group a sponsor's trials."""
    if not name:
        return None
    s = _CORP.sub(" ", name.lower())
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = " ".join(s.split())
    return s or name.lower().strip()


# ------------------------------------------------------------------ stop reasons

_NEGATED = re.compile(
    r"\b(not|no|non|unrelated|without|nor|never|absence of|neither)\b[^.;]{0,60}?"
    r"(?:safety|efficacy|toxicit\w*|tolerab\w*|futility|adverse\w*)"
    r"(?:\s*(?:,|/|or|and|nor)\s*(?:safety|efficacy|toxicit\w*|tolerab\w*|futility|adverse\w*))*",
    re.I,
)
_RULES: list[tuple[str, re.Pattern]] = [
    ("efficacy", re.compile(
        r"futil|lack of (efficacy|effect|benefit|response)|insufficient (efficacy|effect|benefit|response|activity)|"
        r"(did not|does not|failed to|unlikely to|not likely to) (meet|achieve|demonstrate|reach|show)|"
        r"negative (efficacy|results|outcome|data)|efficacy|primary endpoint (was )?not (met|achieved)|"
        r"ineffective|no (clinical )?benefit|benefit[- ]risk|risk[- ]benefit|lack of activity|"
        r"inferior|interim analysis showed|did not show", re.I)),
    ("safety", re.compile(
        r"safety|toxicit|adverse (event|reaction|effect)|clinical hold|death|deaths|fatal|"
        r"side effects?|tolerab|hepatotox|cardiotox|dose.limiting", re.I)),
    ("enrollment", re.compile(r"enrol|accru|recruit|inclusion|eligible|participants? (were )?not", re.I)),
    ("covid", re.compile(r"covid|pandemic|sars-cov", re.I)),
    ("business", re.compile(
        r"business|strateg|sponsor|company|commercial|funding|financ|portfolio|priorit|"
        r"administrative|development (plan|program)|acqui|merger|logistic|budget|resource|"
        r"supply|manufactur|regulatory|feasib|pipeline|license|licence|partner", re.I)),
]


def classify_why_stopped(text: str | None) -> str:
    """Return efficacy | safety | enrollment | covid | business | other | none."""
    if not isinstance(text, str) or not text.strip():
        return "none"
    cleaned = _NEGATED.sub(" ", text)
    for cat, pat in _RULES:
        if pat.search(cleaned):
            return cat
    return "other"
