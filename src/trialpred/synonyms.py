"""Drug synonym linking from ClinicalTrials.gov itself.

Sponsors list a drug's other names next to its main name (e.g. 'Tofacitinib' with 'CP-690,550',
'Everolimus' with 'RAD001'). Union-find over the keys that appear together in one intervention entry
gives a free code-name <-> generic <-> brand map, so a Phase 3 run under a code name can be matched
to the FDA approval under the generic / brand name.

Safety valves: intervention entries that list many names (usually combination regimens) are skipped,
and components larger than MAX_COMPONENT keys are dropped (a sign that combos chained unrelated drugs).

Labels use the full map (`build`). Features use `dated_approvals`, which only lets a name link count
from the first-posted date of the earliest trial that listed both names, so a model input does not
rely on a link that was not public at prediction time. (Caveat: CT.gov returns the *current* version
of each record, so an other_name added in a later update is dated to first posting.)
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


def dated_approvals(
    interventions_json: Iterable[str | None],
    post_dates: Iterable[str | None],
    first_approval: dict[str, str],
) -> dict[str, str]:
    """key -> earliest date by which the key was publicly known to be an FDA-approved drug, either
    directly or through a one-hop synonym: max(link date, synonym's approval date). Only links inside
    components accepted by `build` count."""
    interventions_json, post_dates = list(interventions_json), list(post_dates)
    canon = build(interventions_json)
    link: dict[tuple[str, str], str] = {}
    for s, d in zip(interventions_json, post_dates):
        if not isinstance(d, str) or not d:
            continue
        for iv in json.loads(s or "[]"):
            if iv.get("type") not in DRUG_TYPES:
                continue
            keys = sorted(_entry_keys(iv))
            if not 2 <= len(keys) <= MAX_ENTRY_KEYS:
                continue
            for a in keys:
                for b in keys:
                    if a != b and a in canon and canon.get(a) == canon.get(b):
                        if (a, b) not in link or d < link[(a, b)]:
                            link[(a, b)] = d
    out = dict(first_approval)
    for (a, b), d in link.items():
        if b in first_approval:
            when = max(d, first_approval[b])
            if a not in out or when < out[a]:
                out[a] = when
    return out
