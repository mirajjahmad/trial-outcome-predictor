"""Rule-based readout-sentiment classifier for headlines, press releases and abstracts.

Returns +1 (positive readout), -1 (negative / failed / discontinued) or 0 (unclear / not a readout).
Deliberately conservative: negative phrases are checked first and a text that contains both
positive and negative cues counts as unclear. Used for (a) tagging news attached to catalysts and
(b) checking the proxy outcome labels against published results. It is never a model feature
(publications appear after the readout, so that would be look-ahead leakage).
"""

from __future__ import annotations

import re

# "within the same sentence": any char but a full stop, though decimal points ($2.7B) are fine
G = r"(?:[^.]|\.(?=\d))"

NEGATIVE = [
    r"(did not|didn't|does not|failed to|fails? to|failing to) (meet|achieve|reach|show|demonstrate|hit)",
    r"\bmiss(es|ed)?\b" + G + r"{0,40}\b(primary|endpoint|goal)",
    r"\bfail(s|ed|ure)?\b" + G + r"{0,40}\b(trial|study|endpoint|phase)",
    r"\b(trial|study|phase \w+)" + G + r"{0,30}\bfail(s|ed)?\b",
    r"\b(discontinu\w+|halt(s|ed)?|scrap(s|ped)?|axe[sd]?|terminat\w+|abandon\w*|shelve[sd]?)\b" + G + r"{0,60}"
    r"\b(trial|study|program|programme|development|drug|candidate|asset)",
    r"\bfutility\b",
    r"no (statistically )?significant (difference|improvement|benefit|effect)",
    r"not statistically significant",
    r"\bflop(s|ped)?\b",
    r"\bsetback\b",
    r"\b(clinical|partial) hold\b",
    r"\b(drops?|dropped|culls?|culled|pares back|cuts?)\b" + G + r"{0,40}\b(candidate|program|programme|asset|drug)",
    r"\b(disappoint\w*|underwhelm\w*|stumbles?)\b",
]
POSITIVE = [
    r"\b(met|meets|meeting|achiev(ed|es|ing)|hit(s)?|reach(ed|es)?|clear(s|ed)?)\b" + G
    + r"{0,30}\b(primary|co-primary|main|phase \w+) "
    r"(efficacy )?(end ?points?|goal|outcome)",
    # not 'HER2-positive' / 'PD-L1 positive' / 'positive breast cancer' (biomarker status, not a result)
    r"(?<![-\w])(?<!PD-L1 )(?<!HER2 )positive\b(?! (breast|lung|non|patients|disease|tumou?rs?|for|early|advanced))"
    + G + r"{0,40}\b(topline|top-line|results?|data|readout|phase|trial|study|outcome)",
    r"\b(topline|top-line)\b" + G + r"{0,30}\bpositive\b",
    r"statistically significant (improvement|reduction|benefit|increase|difference)",
    r"significantly (improved|reduced|increased|prolonged|lowered)",
    r"\b(superior(ity)? to|outperform(s|ed)?)\b",
    r"\b(fda )?approv(al|es|ed)\b",
    r"\bsurvival benefit\b",
    r"\b(extends?|prolongs?|improves?) (overall |progression-free )?survival\b",
    r"\b(win|wins|success)\b" + G + r"{0,20}\b(trial|study|phase|readout|data)",
    r"\b(phase|ph\.?) ?(2|3|ii|iii)\b" + G + r"{0,30}\bwins?\b",
    r"\b(beats?|bests?|tops?)\b" + G + r"{0,30}\b(placebo|standard|comparator|rival)",
]
_NEG = [re.compile(p, re.I) for p in NEGATIVE]
_POS = [re.compile(p, re.I) for p in POSITIVE]
# "did not meet" style negations would otherwise also trigger the positive "meet ... primary endpoint"
_NEGATED = re.compile(r"\b(not|n't|failed to|fails? to)\s+(\w+\s+){0,2}$", re.I)


def classify(text: str | None) -> tuple[int, str]:
    """(sentiment, matched phrase). sentiment in {+1, 0, -1}."""
    if not text:
        return 0, ""
    neg = next((m.group(0) for p in _NEG if (m := p.search(text))), None)
    pos = None
    for p in _POS:
        for m in p.finditer(text):
            if not _NEGATED.search(text[max(0, m.start() - 30) : m.start()]):
                pos = m.group(0)
                break
        if pos:
            break
    if neg and pos:
        return 0, f"mixed: {neg} / {pos}"
    if neg:
        return -1, neg
    if pos:
        return 1, pos
    return 0, ""


def label(text: str | None) -> str:
    return {1: "positive", -1: "negative", 0: "unclear"}[classify(text)[0]]
