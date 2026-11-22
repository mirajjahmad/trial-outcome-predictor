import json
import sqlite3

from trialpred import enrich, readout
from trialpred.ingest import news, pubmed, sec


def test_readout_classifier():
    assert readout.classify("Acme's phase 3 trial met its primary endpoint")[0] == 1
    assert readout.classify("Positive topline results from Phase 2 study of X")[0] == 1
    assert readout.classify("Drug X failed to meet primary endpoint in phase 3")[0] == -1
    assert readout.classify("The study did not meet its primary endpoint")[0] == -1
    assert readout.classify("Merck axes $2.7B BTK inhibitor program after seeing phase 3 data")[0] == -1
    assert readout.classify("No significant difference was observed between arms.")[0] == -1
    assert readout.classify("Merck's TROP2 ADC extends survival in pivotal gastroesophageal cancer trial")[0] == 1
    assert readout.classify("Vir's ph. 3 hepatitis delta win fuels push to eclipse Gilead")[0] == 1
    assert readout.classify("Pfizer pares back obesity pipeline, drops phase 2-stage lung disease candidate")[0] == -1
    assert readout.classify("AbbVie's lutikizumab clears Phase III goal in hidradenitis suppurativa")[0] == 1
    assert readout.classify("Acme announces first patient dosed")[0] == 0
    assert readout.classify("DiaMedica Reports Third Quarter 2026 Financial Results")[0] == 0
    assert readout.classify("")[0] == 0
    assert readout.classify("T-DM1 in HER2-positive early breast cancer: an open-label, phase 3 study")[0] == 0
    assert readout.classify("Everolimus in HER2 positive advanced breast cancer (BOLERO-1): a phase 3 trial")[0] == 0


PUBMED_XML = """<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
<Journal><JournalIssue><PubDate><Year>2020</Year><Month>Mar</Month></PubDate></JournalIssue><Title>NEJM</Title></Journal>
<ArticleTitle>Drug X versus placebo in asthma</ArticleTitle>
<Abstract><AbstractText Label="METHODS">We randomised (NCT00000001).</AbstractText>
<AbstractText Label="CONCLUSIONS">Drug X significantly reduced exacerbations.</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>222</PMID><Article>
<Journal><JournalIssue><PubDate><Year>2018</Year></PubDate></JournalIssue><Title>Trials</Title></Journal>
<ArticleTitle>Rationale and design of the X trial</ArticleTitle>
<Abstract><AbstractText>Met primary endpoint hopefully.</AbstractText></Abstract>
<DataBankList><DataBank><AccessionNumberList><AccessionNumber>NCT00000001</AccessionNumber>
<AccessionNumber>NCT99999999</AccessionNumber></AccessionNumberList></DataBank></DataBankList>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def test_parse_pubmed():
    rows = pubmed.parse_articles(PUBMED_XML, wanted={"NCT00000001"})
    assert [(r["pmid"], r["nct_id"]) for r in rows] == [("111", "NCT00000001"), ("222", "NCT00000001")]
    assert rows[0]["sentiment"] == 1 and rows[0]["pub_date"] == "2020-03-01"
    assert rows[1]["is_design"] == 1 and rows[1]["sentiment"] == 0


RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>GN</title>
<item><title>Acme's ACM-101 flops in phase 3 - Fierce Biotech</title><link>https://x/1</link>
<pubDate>Mon, 16 Nov 2026 10:00:00 GMT</pubDate><description>&lt;a href="x"&gt;Acme&lt;/a&gt;</description>
<source url="https://www.fiercebiotech.com">Fierce Biotech</source></item>
<item><title>Beta Bio (NASDAQ: BETA) reports positive topline data</title><link>https://x/2</link>
<pubDate>Sun, 15 Nov 2026 10:00:00 GMT</pubDate></item>
</channel></rss>"""


def test_parse_feed_and_related_news():
    items = news.parse_feed(RSS, "Google News")
    assert items[0]["title"] == "Acme's ACM-101 flops in phase 3" and items[0]["source"] == "Fierce Biotech"
    assert items[0]["sentiment"] == -1 and items[1]["sentiment"] == 1
    assert items[0]["published"] == "2026-11-16"
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    news.store(conn, items)
    hits = enrich.related_news(conn, {"sponsor": "Acme", "drugs": ["ACM-101"], "nct_id": "NCT1"}, since="2026-01-01")
    assert [h["match"] for h in hits] == ["drug"]
    hits = enrich.related_news(conn, {"sponsor": None, "drugs": [], "nct_id": None}, ticker="BETA", since="2026-01-01")
    assert len(hits) == 1 and hits[0]["match"] == "company"
    assert enrich.related_news(conn, {"sponsor": "Beta", "drugs": [], "nct_id": None}, since="2026-01-01")
    assert not enrich.related_news(conn, {"sponsor": "Topline", "drugs": [], "nct_id": None}, since="2026-01-01")


def test_terms():
    assert enrich.sponsor_short("Sellas Life Sciences Group") == "Sellas"
    assert enrich.sponsor_short("Merck Sharp & Dohme LLC") == "Merck"
    iv = json.dumps([{"type": "DRUG", "name": "Clesrovimab (MK-1654) 105 mg", "other_names": ["MK-1654"]},
                     {"type": "DRUG", "name": "Placebo", "other_names": []}])
    assert enrich.drug_terms(iv, "CLEVER") == ["Clesrovimab", "MK-1654", "CLEVER"]


def test_parse_sec_submissions():
    js = {"cik": "123", "filings": {"recent": {
        "form": ["8-K", "10-Q", "8-K"], "filingDate": ["2026-11-01", "2026-10-01", "2025-01-01"],
        "accessionNumber": ["0001-26-000001", "0001-26-000002", "0001-25-000003"],
        "primaryDocument": ["a.htm", "b.htm", "c.htm"], "items": ["8.01,9.01", "", "2.05"]}}}
    rows = sec.parse_submissions(js, "ACME", since="2026-01-01")
    assert len(rows) == 1 and rows[0]["url"].endswith("/123/000126000001/a.htm")
    assert sec.describe_items(rows[0]["items"]) == "other events"
