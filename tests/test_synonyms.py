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


def _iv(name, *others, type_="DRUG"):
    return {"type": type_, "name": name, "other_names": list(others)}


def test_combo_links_code_name_to_brand():
    from trialpred.synonyms import combo_links
    combos = [("NDA1", "2015-07-07", ["entresto"], ["sacubitril", "valsartan"])]
    ivs = [
        json.dumps([_iv("LCZ696", "sacubitril/valsartan")]),
        json.dumps([_iv("LCZ696")]),
        json.dumps([_iv("Experimental arm", "sacubitril/valsartan")]),  # placeholder name: no link
        json.dumps([_iv("AD4833", "valsartan + sacubitril")]),
        json.dumps([_iv("AD4833", "Valsartan")]),  # AD4833 is a code for valsartan alone: dropped
        json.dumps([_iv("Diovan", "sacubitril/valsartan")]),  # already-approved name: dropped
    ]
    posted = ["2012-01-01", "2011-01-01", "2012-01-01", "2012-01-01", "2012-01-01", "2012-01-01"]
    links = combo_links(ivs, posted, combos, known={"diovan", "valsartan", "sacubitril", "entresto"})
    assert links == [("lcz696", "NDA1", "2015-07-07", "2012-01-01")]


def test_combo_links_require_exact_ingredients_and_unambiguous_code():
    from trialpred.synonyms import combo_links
    combos = [("NDA2", "2010-01-01", ["breztri"], ["budesonide", "formoterol", "glycopyrrolate"])]
    ivs = [json.dumps([_iv("PT010", "budesonide/formoterol")])]  # two of three ingredients
    assert combo_links(ivs, ["2015-01-01"], combos) == []
    combos.append(("NDA3", "2009-01-01", ["symbicort"], ["budesonide", "formoterol"]))
    ivs.append(json.dumps([_iv("PT010", "budesonide/glycopyrrolate/formoterol")]))
    assert combo_links(ivs, ["2015-01-01", "2016-01-01"], combos) == []  # two different products
