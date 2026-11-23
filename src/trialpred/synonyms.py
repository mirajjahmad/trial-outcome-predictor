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

import bisect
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


# ------------------------------------------------------------------ combination products

# keys that are arm labels or placeholders rather than drug names
_JUNK_KEY = re.compile(
    r"^(active|experimental|test|reference|investigational|comparator|treatment|fdc|fixeddose|"
    r"combo|combination|arm|group|product|regimen|tablet|capsule)", re.I
)


def _is_known(k: str, known: set[str], known_sorted: list[str]) -> bool:
    """k is an approved name, or a prefix of one ('tenofovir' vs 'tenofovirdisoproxil')."""
    if k in known:
        return True
    i = bisect.bisect_left(known_sorted, k)
    return i < len(known_sorted) and known_sorted[i].startswith(k)


def combo_links(
    interventions_json: Iterable[str | None],
    post_dates: Iterable[str | None],
    combos: list[tuple[str, str, list[str], list[str]]],
    known: set[str] | None = None,
) -> list[tuple[str, str, str, str]]:
    """Link code names to approved combination products.

    `combos`: (application, approval date, brand keys, ingredient keys). An intervention entry that
    lists a combination string whose ingredient keys equal an approved product's ingredients exactly
    (e.g. 'LCZ696' with other name 'sacubitril/valsartan') links its other single names to that
    application. A code name linked to more than one distinct ingredient set is ambiguous, and one listed elsewhere
    as a plain synonym of a single ingredient is a code for that ingredient: both are dropped.
    Returns (code key, application, approval date, link date = first posting of the earliest trial
    showing the link). Names in `known` (keys already in the FDA approvals list, e.g. a single-drug
    brand listed next to a combo) are not linked."""
    from trialpred.textnorm import drug_keys

    known = known or set()
    known_sorted = sorted(known)
    by_ingr: dict[frozenset, list[tuple[str, str]]] = defaultdict(list)
    for app, d, _brands, ingr in combos:
        by_ingr[frozenset(ingr)].append((app, d))
    seen: dict[str, dict[frozenset, str]] = defaultdict(dict)  # code -> ingredient set -> link date
    co_listed: dict[str, set] = defaultdict(set)  # key -> name sets of the entries it appears in
    for s, posted in zip(interventions_json, post_dates):
        for iv in json.loads(s or "[]"):
            if iv.get("type") not in DRUG_TYPES:
                continue
            single = _entry_keys(iv)
            if 2 <= len(single) <= MAX_ENTRY_KEYS:
                for k in single:
                    co_listed[k].add(frozenset(single - {k}))
            names = [n for n in [iv.get("name"), *(iv.get("other_names") or [])] if n]
            sets = {frozenset(drug_keys(n)) for n in names if _COMBO.search(n) and not _NON_DRUG.search(n)}
            sets = {c for c in sets if len(c) >= 2 and c in by_ingr}
            if len(sets) != 1:
                continue
            ingr = next(iter(sets))
            codes = {k for k in single
                     if k not in ingr and not _JUNK_KEY.match(k) and not _is_known(k, known, known_sorted)}
            if not 1 <= len(codes) <= MAX_ENTRY_KEYS:
                continue
            d = posted if isinstance(posted, str) and posted else "9999-12-31"
            for k in codes:
                if ingr not in seen[k] or d < seen[k][ingr]:
                    seen[k][ingr] = d
    out = []
    for code, m in seen.items():
        if len(m) != 1:
            continue
        ingr, link = next(iter(m.items()))
        if any(len(e & ingr) == 1 for e in co_listed[code]):  # code for one ingredient (AD-4833 = pioglitazone)
            continue
        for app, d in by_ingr[ingr]:
            out.append((code, app, d, link))
    return out


def combo_approval_rows(conn, trials, dated: bool) -> "pd.DataFrame | None":
    """Extra approval rows (drug_key, approval_date, application_number) for code names linked to an
    approved combination product. dated=True (features): the row only counts from the later of the
    approval and the first public link; dated=False (labels, hindsight allowed): approval date."""
    import pandas as pd

    try:
        c = pd.read_sql("SELECT * FROM fda_combos", conn)
    except Exception:
        return None
    if c.empty:
        return None
    combos = [(a, d, json.loads(b), json.loads(i)) for a, d, b, i in
              zip(c["application_number"], c["approval_date"], c["brand_keys"], c["ingredient_keys"])]
    posted = trials["first_post_date"] if "first_post_date" in trials else [None] * len(trials)
    known = {r[0] for r in conn.execute("SELECT DISTINCT drug_key FROM fda_approvals")}
    known -= {b for _a, _d, brands, _i in combos for b in brands}  # brand of the combo itself may link
    links = combo_links(trials["interventions"], posted, combos, known)
    rows = [(code, max(d, link) if dated else d, app) for code, app, d, link in links if d]
    return pd.DataFrame(rows, columns=["drug_key", "approval_date", "application_number"])
