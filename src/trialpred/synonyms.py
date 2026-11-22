"""Drug synonym linking from ClinicalTrials.gov itself.

Sponsors list a drug's other names next to its main name (e.g. 'Tofacitinib' with 'CP-690,550',
'Everolimus' with 'RAD001'). Union-find over the keys that appear together in one intervention entry
gives a free code-name <-> generic <-> brand map, so a Phase 3 run under a code name can be matched
to the FDA approval under the generic / brand name.

Safety valves: intervention entries that list many names (usually combination regimens) are skipped,
and components larger than MAX_COMPONENT keys are dropped (a sign that combos chained unrelated drugs).

Used on the outcome-label side only. Features keep the raw names, so a model input never relies on a
name link that may only have become public later.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable

from trialpred.textnorm import _NON_DRUG, drug_key

MAX_ENTRY_KEYS = 4
MAX_COMPONENT = 8
_COMBO = re.compile(r"\+| and | plus | with |/|;", re.I)
DRUG_TYPES = {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"}


def _entry_keys(iv: dict) -> set[str]:
    keys = set()
    for n in [iv.get("name"), *(iv.get("other_names") or [])]:
        if not n or _NON_DRUG.search(n) or _COMBO.search(n):
            continue  # a combination name would link its components to each other
        n = re.sub(r"\(([^)]*)\)", r" , \1", n)  # 'Tofacitinib (CP-690,550)' -> both names
        for piece in re.split(r"\s,\s|,\s(?=[A-Za-z])", n):
            k = drug_key(piece)
            if k:
                keys.add(k)
    return keys


def build(interventions_json: Iterable[str | None]) -> dict[str, str]:
    """key -> canonical key (alphabetically smallest member of its component). Singletons omitted."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in interventions_json:
        for iv in json.loads(s or "[]"):
            if iv.get("type") not in DRUG_TYPES:
                continue
            keys = sorted(_entry_keys(iv))
            if 2 <= len(keys) <= MAX_ENTRY_KEYS:
                for k in keys[1:]:
                    ra, rb = find(keys[0]), find(k)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    comps: dict[str, list[str]] = defaultdict(list)
    for k in list(parent):
        comps[find(k)].append(k)
    out = {}
    for members in comps.values():
        if 2 <= len(members) <= MAX_COMPONENT:
            canon = min(members)
            out.update({m: canon for m in members})
    return out
