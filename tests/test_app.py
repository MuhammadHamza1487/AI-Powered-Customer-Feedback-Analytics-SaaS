"""API, ingestion, insight and report tests, using a fake NLP engine."""
import io
import sqlite3
import time

import pandas as pd
import pytest

from feedback_analytics import config
from feedback_analytics.api import create_app
from feedback_analytics.ingest import IngestError, detect_columns, extract_reviews, read_table
from feedback_analytics.insights import build_insights
from feedback_analytics.reports import insights_pdf, reviews_csv
from feedback_analytics.storage import Storage

CSV = ("date,product,rating,review\n"
       "2025-01-05,Watch,5,Great battery\n"
       "2025-02-10,Watch,1,Bad delivery\n"
       "not a date,Case,,Plain case\n"
       "2025-03-01,Case,2,\n")


class FakeEngine:
    fail = False

    def count_tokens(self, texts):
        return sum(len(text.split()) for text in texts)

    def analyze(self, texts, progress=None):
        if self.fail:
            raise RuntimeError("boom")
        results = []
        for text in texts:
            mood = ("positive" if "great" in text.lower()
                    else "negative" if "bad" in text.lower() else "neutral")
            results.append({"sentiment": mood, "confidence": 0.9, "topic": "General",
                            "score": {"positive": .9, "negative": -.9, "neutral": 0}[mood],
                            "keywords": text.lower().split()[1:]})
        return results


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(tmp_path, engine):
    return create_app(tmp_path / "test.db", engine).test_client()


def sign_up(client, email="a@example.com"):
    response = client.post("/api/auth/register", json={
        "email": email, "company": "Acme", "password": "password1"})
    assert response.status_code == 201
    return {"Authorization": f"Bearer {response.json['token']}"}


def upload(client, auth, content=CSV, filename="reviews.csv", **form):
    data = content.encode() if isinstance(content, str) else content
    return client.post("/api/datasets", headers=auth,
                       data={"file": (io.BytesIO(data), filename), **form})


def wait(client, auth, dataset_id):
    for _ in range(100):
        dataset = client.get(f"/api/datasets/{dataset_id}", headers=auth).json["dataset"]
        if dataset["status"] != "processing":
            return dataset
        time.sleep(0.05)
    raise AssertionError("analysis did not finish")


# --- accounts
def test_auth_flow(client):
    auth = sign_up(client)
    assert client.get("/api/datasets").status_code == 401
    assert client.get("/api/datasets", headers={"Authorization": "Bearer x"}).status_code == 401
    assert client.get("/api/datasets", headers=auth).json == {"datasets": []}
    login = {"email": "A@example.com", "password": "password1"}
    assert client.post("/api/auth/login", json=login).status_code == 200
    login["password"] = "wrong"
    assert client.post("/api/auth/login", json=login).status_code == 401
    assert client.post("/api/auth/logout", headers=auth).status_code == 204
    assert client.get("/api/datasets", headers=auth).status_code == 401


@pytest.mark.parametrize("body", [
    None, [], {"email": "bad", "company": "A", "password": "password1"},
    {"email": "a@b.co", "company": "", "password": "password1"},
    {"email": "a@b.co", "company": "A", "password": "short"},
    {"email": 5, "company": "A", "password": "password1"}])
def test_register_rejects_bad_input(client, body):
    assert client.post("/api/auth/register", json=body).status_code == 400


def test_duplicate_email(client):
    sign_up(client)
    response = client.post("/api/auth/register", json={
        "email": "a@example.com", "company": "B", "password": "password1"})
    assert response.status_code == 409


# --- datasets
def test_upload_to_export(client):
    auth = sign_up(client)
    response = upload(client, auth, name="Q1")
    assert response.status_code == 202
    dataset = wait(client, auth, response.json["dataset"]["id"])
    assert dataset["status"] == "ready"
    assert (dataset["review_count"], dataset["skipped"]) == (3, 1)
    base = f"/api/datasets/{dataset['id']}"

    insights = client.get(f"{base}/insights", headers=auth).json
    assert insights["summary"]["positive"] == insights["summary"]["negative"] == 1
    assert insights["summary"]["avg_rating"] == 3
    assert insights["options"] == {"products": ["Case", "Watch"],
                                   "min_date": "2025-01-05", "max_date": "2025-02-10"}
    filtered = client.get(f"{base}/insights?start=2025-02-01&product=Watch", headers=auth).json
    assert filtered["summary"]["total"] == 1
    assert client.get(f"{base}/insights?start=nope", headers=auth).status_code == 400
    assert client.get(f"{base}/reviews?sentiment=nope", headers=auth).status_code == 400

    exported = client.get(f"{base}/export.csv", headers=auth)
    assert len(pd.read_csv(io.BytesIO(exported.data))) == 3
    assert client.get(f"{base}/report.pdf", headers=auth).data.startswith(b"%PDF")
    empty = client.get(f"{base}/report.pdf?product=None", headers=auth)
    assert empty.data.startswith(b"%PDF")

    assert client.delete(base, headers=auth).status_code == 204
    assert client.get(base, headers=auth).status_code == 404


def test_tenants_are_isolated(client):
    owner, other = sign_up(client), sign_up(client, "b@example.com")
    dataset_id = upload(client, owner).json["dataset"]["id"]
    wait(client, owner, dataset_id)
    base = f"/api/datasets/{dataset_id}"
    for path in ("", "/insights", "/reviews", "/export.csv", "/report.pdf"):
        assert client.get(base + path, headers=other).status_code == 404
    assert client.delete(base, headers=other).status_code == 404
    assert client.get("/api/datasets", headers=other).json["datasets"] == []


def test_failed_analysis_is_reported(client, engine):
    engine.fail = True
    auth = sign_up(client)
    dataset = wait(client, auth, upload(client, auth).json["dataset"]["id"])
    assert dataset["status"] == "failed"
    response = client.get(f"/api/datasets/{dataset['id']}/insights", headers=auth)
    assert response.status_code == 409


def test_bad_uploads(client):
    auth = sign_up(client)
    assert client.post("/api/datasets", headers=auth).status_code == 400
    assert upload(client, auth, "hello", "a.exe").status_code == 400
    assert upload(client, auth, "", "a.csv").status_code == 400
    assert upload(client, auth, b"not excel", "a.xlsx").status_code == 400
    assert upload(client, auth, text_column="missing").status_code == 400
    assert upload(client, auth, "x" * 11 * 1024 * 1024).status_code == 413


def test_analyze_endpoint(client):
    auth = sign_up(client)
    response = client.post("/api/analyze", headers=auth, json={"texts": ["Great stuff"]})
    assert response.json["results"][0]["sentiment"] == "positive"
    for texts in (None, [], [""], [1], ["x"] * 51):
        assert client.post("/api/analyze", headers=auth, json={"texts": texts}).status_code == 400


def test_restart_marks_interrupted_jobs(tmp_path):
    store = Storage(tmp_path / "x.db")
    user = store.create_user("a@b.co", "A", "password1")
    review = {"text": "hi", "date": None, "rating": None, "product": None}
    dataset = store.create_dataset(user["id"], "d", [review], 0)
    assert Storage(tmp_path / "x.db").get_dataset(user["id"], dataset["id"])["status"] == "failed"


# --- token usage
def usage(client, auth):
    return client.get("/api/usage", headers=auth).json["usage"]


def test_tokens_are_counted_per_account(client, monkeypatch):
    monkeypatch.setattr(config, "MONTHLY_TOKEN_LIMIT", 100)
    auth, other = sign_up(client), sign_up(client, "b@example.com")
    assert client.get("/api/usage").status_code == 401
    dataset = wait(client, auth, upload(client, auth).json["dataset"]["id"])
    assert dataset["tokens_used"] == 6
    body = client.post("/api/analyze", headers=auth, json={"texts": ["Great stuff"]}).json
    assert body["tokens_used"] == 2
    result = usage(client, auth)
    assert (result["used"], result["remaining"], result["limit"]) == (8, 92, 100)
    assert result["resets_on"].endswith("-01")
    client.delete(f"/api/datasets/{dataset['id']}", headers=auth)
    assert usage(client, auth)["used"] == 8  # deleting data does not refund tokens
    assert usage(client, other)["used"] == 0


def test_token_limit_is_enforced(client, monkeypatch):
    monkeypatch.setattr(config, "MONTHLY_TOKEN_LIMIT", 5)
    auth = sign_up(client)
    dataset = wait(client, auth, upload(client, auth).json["dataset"]["id"])  # needs 6
    assert dataset["status"] == "failed" and "needs 6" in dataset["error"]
    assert usage(client, auth)["used"] == 0
    post = lambda text: client.post("/api/analyze", headers=auth, json={"texts": [text]})
    assert post("one two three four five six").status_code == 429
    assert post("one two three four five").status_code == 200
    assert usage(client, auth)["remaining"] == 0
    assert upload(client, auth).status_code == 429


def test_failed_analysis_is_not_charged(client, engine):
    engine.fail = True
    auth = sign_up(client)
    wait(client, auth, upload(client, auth).json["dataset"]["id"])
    assert usage(client, auth)["used"] == 0


def test_old_database_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    Storage(path)
    db = sqlite3.connect(path)
    db.execute("ALTER TABLE datasets DROP COLUMN tokens_used")
    db.execute("DROP TABLE token_usage")
    db.commit()
    db.close()
    store = Storage(path)
    user = store.create_user("a@b.co", "A", "password1")
    review = {"text": "hi", "date": None, "rating": None, "product": None}
    assert store.create_dataset(user["id"], "d", [review], 0)["tokens_used"] is None
    assert store.tokens_this_month(user["id"]) == 0


# --- ingestion
def test_column_detection():
    frame = pd.DataFrame({"When": ["1"], "Opinion": ["A fairly long sentence about it"]})
    assert detect_columns(frame)["text"] == "Opinion"
    with pytest.raises(IngestError):
        extract_reviews(pd.DataFrame({"a": ["1"], "b": ["2"]}))


def test_xlsx_and_encodings():
    buffer = io.BytesIO()
    pd.DataFrame({"review": ["Nice one"], "date": [pd.Timestamp("2025-04-01")],
                  "rating": [4]}).to_excel(buffer, index=False)
    reviews, _ = extract_reviews(read_table(buffer.getvalue(), "r.xlsx"))
    assert reviews[0] == {"text": "Nice one", "date": "2025-04-01", "rating": 4.0, "product": None}
    frame = read_table("review\ncafé was good\n".encode("cp1252"), "r.csv")
    assert frame["review"][0] == "café was good"


def test_review_limit():
    with pytest.raises(IngestError, match="limit is 2"):
        extract_reviews(pd.DataFrame({"review": ["abc"] * 3}), max_reviews=2)


# --- insights and reports
def row(**values):
    return {"text": "t", "date": None, "rating": None, "product": None, "sentiment": "neutral",
            "score": 0.0, "confidence": 1.0, "topic": "T", "keywords": [], **values}


def test_trend_keeps_empty_periods():
    result = build_insights([row(date="2025-01-01"), row(date="2025-01-04")])
    assert result["trend_unit"] == "day"
    assert [t["total"] for t in result["trend"]] == [1, 0, 0, 1]
    assert build_insights([row(date="2024-01-01"), row(date="2025-01-04")])["trend_unit"] == "month"
    assert build_insights([])["summary"]["total"] == 0


def test_csv_neutralises_formulas():
    assert "'=HYPERLINK" in reviews_csv([row(text="=HYPERLINK(1)")]).decode("utf-8-sig")


def test_pdf_handles_unicode_and_long_text():
    rows = [row(text="很好 😀 “great” " + "x" * 900, sentiment="positive", score=.9,
                topic="Very long topic " * 10, product="p", date="2025-01-01")] * 5
    assert insights_pdf("名前", "Acme", build_insights(rows), rows).startswith(b"%PDF")
