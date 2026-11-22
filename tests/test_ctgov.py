import json
from datetime import date

from trialpred import db, queries
from trialpred.ingest import ctgov

STUDY = {
    "hasResults": False,
    "protocolSection": {
        "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Drug X in Disease Y"},
        "statusModule": {
            "overallStatus": "RECRUITING",
            "startDateStruct": {"date": "2024-03", "type": "ACTUAL"},
            "primaryCompletionDateStruct": {"date": "2026-12-15", "type": "ESTIMATED"},
            "lastUpdatePostDateStruct": {"date": "2026-10-01"},
        },
        "sponsorCollaboratorsModule": {
            "leadSponsor": {"name": "Acme Bio", "class": "INDUSTRY"},
            "collaborators": [{"name": "Uni Hospital", "class": "OTHER"}],
        },
        "designModule": {
            "phases": ["PHASE2", "PHASE3"],
            "designInfo": {"allocation": "RANDOMIZED", "maskingInfo": {"masking": "DOUBLE"}},
            "enrollmentInfo": {"count": 300, "type": "ESTIMATED"},
        },
        "armsInterventionsModule": {
            "armGroups": [{"type": "EXPERIMENTAL"}, {"type": "PLACEBO_COMPARATOR"}],
            "interventions": [{"type": "DRUG", "name": "X-101"}],
        },
        "outcomesModule": {"primaryOutcomes": [{"measure": "ORR", "timeFrame": "24 weeks"}]},
        "conditionsModule": {"conditions": ["Disease Y"]},
        "contactsLocationsModule": {"locations": [{"country": "US"}, {"country": "DE"}, {"country": "US"}]},
    },
    "derivedSection": {"conditionBrowseModule": {"meshes": [{"term": "Y Disease"}]}},
}


def test_norm_date():
    assert ctgov.norm_date("2024") == "2024-01-01"
    assert ctgov.norm_date("2024-03") == "2024-03-01"
    assert ctgov.norm_date("2024-03-09") == "2024-03-09"
    assert ctgov.norm_date(None) is None


def test_parse_study():
    r = ctgov.parse_study(STUDY)
    assert r["nct_id"] == "NCT00000001"
    assert r["phases"] == "PHASE2|PHASE3"
    assert r["start_date"] == "2024-03-01"
    assert r["n_arms"] == 2
    assert json.loads(r["arm_types"]) == ["EXPERIMENTAL", "PLACEBO_COMPARATOR"]
    assert json.loads(r["countries"]) == ["DE", "US"]
    assert r["n_locations"] == 3
    assert r["masking"] == "DOUBLE"
    assert json.loads(r["condition_mesh"]) == ["Y Disease"]
    assert r["has_results"] == 0


def test_parse_empty_study_does_not_crash():
    r = ctgov.parse_study({})
    assert r["nct_id"] is None and r["n_arms"] == 0


def test_filter_since():
    assert "LastUpdatePostDate]RANGE[2026-01-01,MAX]" in ctgov.build_filter("2026-01-01")


def test_db_roundtrip_and_upcoming(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    db.upsert_trials(conn, [ctgov.parse_study(STUDY)])
    db.upsert_trials(conn, [ctgov.parse_study(STUDY)])  # idempotent
    assert queries.summary(conn)["total"] == 1
    rows = queries.upcoming_readouts(conn, days=60, today=date(2026, 11, 21))
    assert [r["nct_id"] for r in rows] == ["NCT00000001"]
    assert queries.upcoming_readouts(conn, days=10, today=date(2026, 11, 21)) == []
    assert queries.get_trial(conn, "nct00000001")["lead_sponsor"] == "Acme Bio"
