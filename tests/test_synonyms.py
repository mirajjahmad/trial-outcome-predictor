import json

from trialpred.synonyms import dated_approvals
from trialpred.textnorm import drug_key


def iv(name, *others):
    return json.dumps([{"type": "DRUG", "name": name, "other_names": list(others)}])


def test_link_counts_only_from_first_posting():
    gen, code = drug_key("Xanomeline"), drug_key("KarX-1")
    appr = {gen: "2024-09-26"}
    out = dated_approvals([iv("KarX-1", "Xanomeline")], ["2025-03-01"], appr)
    # link posted after the approval: code name known as approved only from the link date
    assert out[code] == "2025-03-01"
    out = dated_approvals([iv("KarX-1", "Xanomeline")], ["2019-01-01"], appr)
    assert out[code] == "2024-09-26"  # link earlier: approval date governs
    assert out[gen] == "2024-09-26"


def test_combination_names_do_not_link():
    appr = {drug_key("Aspirin"): "1990-01-01"}
    out = dated_approvals([iv("Foo-123 + Aspirin")], ["2000-01-01"], appr)
    assert drug_key("Foo-123") not in out
