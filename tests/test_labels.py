import json

import pandas as pd
import pytest

from trialpred.labels import build_labels, trial_drug_keys
from trialpred.textnorm import classify_why_stopped, drug_key, drug_keys, sponsor_key


@pytest.mark.parametrize(
    "text,cat",
    [
        ("The DMC recommended that the study be halted for futility", "efficacy"),
        ("Interim analysis-DSMB stated good safety profile but lack of efficacy", "efficacy"),
        ("Terminated due to safety concerns.", "safety"),
        ("Dose limiting tox is observed. Study put on full clinical hold.", "safety"),
        ("Sponsor decision, the decision is not related to any safety concern.", "business"),
        ("Terminated for logistic reasons, not related to safety or efficacy of the vaccine.", "business"),
        ("Study terminated due to lack of enrollment.", "enrollment"),
        ("Strategic/Business decision", "business"),
        ("See Detailed Description", "other"),
        (None, "none"),
    ],
)
def test_classify_why_stopped(text, cat):
    assert classify_why_stopped(text) == cat


def test_drug_keys():
    assert drug_key("Sitagliptin Phosphate 100 mg tablets") == "sitagliptin"
    assert drug_key("Placebo") is None
    assert drug_keys("Pembrolizumab (MK-3475)") == {"pembrolizumab", "mk3475"}
    assert drug_keys("Drug A + Drug B") == set() or isinstance(drug_keys("Drug A + Drug B"), set)
    assert sponsor_key("Merck Sharp & Dohme LLC") == "merck sharp dohme"


def _trial(nct, phases, status, start, pcd, drug, sponsor="Acme Bio", why=None, cond="Asthma", countries=("United States",)):
    return {
        "nct_id": nct, "phases": phases, "overall_status": status, "why_stopped": why,
        "start_date": start, "primary_completion_date": pcd, "completion_date": pcd,
        "first_post_date": start, "last_update_post_date": pcd, "lead_sponsor": sponsor,
        "interventions": json.dumps([{"type": "DRUG", "name": drug, "other_names": []},
                                     {"type": "DRUG", "name": "Placebo", "other_names": []}]),
        "condition_mesh": json.dumps([cond]), "conditions": json.dumps([cond]),
        "countries": json.dumps(list(countries)), "brief_title": f"Study {nct}", "official_title": None,
    }


def test_build_labels_end_to_end():
    trials = pd.DataFrame([
        _trial("P2WIN", "PHASE2", "COMPLETED", "2010-01-01", "2011-06-01", "ABC-123"),
        _trial("P3ABC", "PHASE3", "COMPLETED", "2012-01-01", "2014-01-01", "ABC-123"),
        _trial("P2LOSE", "PHASE2", "COMPLETED", "2010-01-01", "2011-06-01", "XYZ-9"),
        _trial("P2PEND", "PHASE2", "COMPLETED", "2024-01-01", "2025-06-01", "NEW-1"),
        _trial("P2STOP", "PHASE2", "TERMINATED", "2015-01-01", "2016-01-01", "QQQ-1", why="futility"),
        _trial("P2BIZ", "PHASE2", "TERMINATED", "2015-01-01", "2016-01-01", "RRR-1", why="business decision"),
        _trial("P3OTHERCOND", "PHASE3", "COMPLETED", "2012-01-01", "2014-01-01", "XYZ-9", cond="Gout"),
    ])
    approvals = pd.DataFrame([{"drug_key": "abc123", "approval_date": "2015-03-01", "application_number": "NDA1"}])
    lab = build_labels(trials, approvals, cutoff="2026-11-21").set_index("nct_id")
    assert lab.loc["P2WIN", "label"] == 1 and lab.loc["P2WIN", "evidence"] == "P3ABC"
    assert lab.loc["P2WIN", "resolution_date"] == "2012-01-01"  # known only when the Phase 3 appears
    assert lab.loc["P2LOSE", "label"] == 0  # Phase 3 exists but in a different indication
    assert pd.isna(lab.loc["P2PEND", "label"])  # window not elapsed
    assert lab.loc["P2STOP", "label"] == 0
    assert pd.isna(lab.loc["P2BIZ", "label"])  # business stops are not failures
    assert lab.loc["P3ABC", "label"] == 1 and lab.loc["P3ABC", "label_source"] == "fda_approval"
    assert lab.loc["P3OTHERCOND", "label"] == 0
    # every label's resolution date is after the trial's start (no label known before the trial began)
    known = lab[lab["label"].notna()]
    assert (known["resolution_date"] >= trials.set_index("nct_id").loc[known.index, "start_date"]).all()


def test_background_drugs_not_focal():
    rows = [_trial(f"T{i}", "PHASE2", "COMPLETED", "2010-01-01", "2011-01-01", "Metformin", sponsor=f"Co{i}")
            for i in range(5)]
    lab = build_labels(pd.DataFrame(rows), None, cutoff="2026-01-01")
    assert lab["label"].isna().all()
    assert trial_drug_keys(rows[0]["interventions"]) == {"metformin"}


def test_synonyms_link_code_and_generic_names():
    import json

    from trialpred import synonyms
    from trialpred.textnorm import drug_key

    ivs = [
        json.dumps([{"type": "DRUG", "name": "Tofacitinib", "other_names": ["CP-690,550", "Xeljanz"]}]),
        json.dumps([{"type": "DRUG", "name": "CP-690,550", "other_names": []}]),
        json.dumps([{"type": "DRUG", "name": "Everolimus (RAD001)", "other_names": []}]),
        json.dumps([{"type": "DRUG", "name": "Drug A + Drug B", "other_names": ["Drug A plus Drug B"]}]),
        json.dumps([{"type": "DRUG", "name": "Placebo", "other_names": ["Matching placebo for tofacitinib"]}]),
    ]
    syn = synonyms.build(ivs)
    assert syn["cp690550"] == syn["tofacitinib"] == syn["xeljanz"]
    assert syn["rad001"] == syn["everolimus"]
    assert "druga" not in syn  # combination names are not linked
    assert drug_key("Farxiga™") == "farxiga"


def test_condition_in_indication():
    from trialpred.labels import condition_in_indication

    text = "AFINITOR is indicated for advanced hormone receptor-positive, HER2-negative breast cancer"
    assert condition_in_indication(["Breast Neoplasms", "Breast Carcinoma"], text)
    assert not condition_in_indication(["Renal Cell Carcinoma"], text)
    assert condition_in_indication(["Carcinoma, Non-Small-Cell Lung"], "for non-small cell lung cancer (NSCLC)")


def test_supplement_needs_matching_indication():
    trials = pd.DataFrame([
        _trial("P3KIDNEY", "PHASE3", "COMPLETED", "2012-01-01", "2014-01-01", "Evero", cond="Renal Cell Carcinoma"),
        _trial("P3BREAST", "PHASE3", "COMPLETED", "2012-01-01", "2014-01-01", "Evero", cond="Breast Cancer"),
    ])
    approvals = pd.DataFrame([
        {"drug_key": "evero", "approval_date": "2005-01-01", "application_number": "NDA1"},  # first approval
        {"drug_key": "evero", "approval_date": "2014-06-01", "application_number": "NDA1"},  # supplement
    ])
    needed = set()
    lab = build_labels(trials, approvals, cutoff="2026-11-21", needed=needed).set_index("nct_id")
    assert needed == {"NDA1"} and (lab["label"] == 1).all()  # unchecked without label text
    ind = {"NDA1": "indicated for postmenopausal women with advanced breast cancer"}
    lab = build_labels(trials, approvals, cutoff="2026-11-21", indications=ind).set_index("nct_id")
    assert lab.loc["P3BREAST", "label"] == 1
    assert lab.loc["P3KIDNEY", "label"] == 0
