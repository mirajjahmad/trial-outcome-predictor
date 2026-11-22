import sqlite3

from trialpred.ingest.tickers import TickerMatcher, company_key, parse_symbol_file

SAMPLE = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
LLY|Eli Lilly and Company Common Stock|N|LLY|N|10|N|LLY
PFE|Pfizer, Inc. Common Stock|N|PFE|N|100|N|PFE
XYZW|Xyz Bio Warrants|N|XYZW|N|100|N|XYZW
SPY|SPDR S&P 500|P|SPY|Y|100|N|SPY
File Creation Time: 1121202612:00|||||||"""


def test_company_key_matches_sponsor_names():
    assert company_key("Eli Lilly and Company Common Stock") == company_key("Eli Lilly and Company")
    assert company_key("Pfizer, Inc. Common Stock") == company_key("Pfizer")
    assert company_key("Bristol-Myers Squibb Company Common Stock") == company_key("Bristol-Myers Squibb")


def test_parse_symbol_file_skips_etfs_and_warrants():
    rows = parse_symbol_file(SAMPLE)
    assert [r["ticker"] for r in rows] == ["LLY", "PFE"]


def test_matcher(tmp_path):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE listed_companies (ticker TEXT, name TEXT, key TEXT, exchange TEXT)")
    for r in parse_symbol_file(SAMPLE):
        conn.execute("INSERT INTO listed_companies VALUES (?,?,?,?)", (r["ticker"], r["name"], r["key"], "x"))
    ov = tmp_path / "ov.csv"
    ov.write_text("sponsor_pattern,ticker\n^Janssen,JNJ\n^Boehringer,\n", encoding="utf-8")
    m = TickerMatcher(conn, ov)
    assert m.match("Pfizer") == "PFE"
    assert m.match("Eli Lilly and Company") == "LLY"
    assert m.match("Janssen Research & Development, LLC") == "JNJ"
    assert m.match("Boehringer Ingelheim") is None
    assert m.match("Tiny Private Bio") is None
