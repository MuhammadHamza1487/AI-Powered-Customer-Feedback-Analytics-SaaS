"""SQLite storage. Dataset lookups are scoped to the owning user."""
import hashlib
import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    company TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tokens (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    status TEXT NOT NULL,          -- processing | ready | failed
    progress REAL NOT NULL DEFAULT 0,
    review_count INTEGER NOT NULL,
    skipped INTEGER NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    tokens_used INTEGER
);
CREATE TABLE IF NOT EXISTS token_usage (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    month TEXT NOT NULL,           -- YYYY-MM, UTC
    tokens INTEGER NOT NULL,
    PRIMARY KEY (user_id, month)
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    date TEXT, rating REAL, product TEXT,
    sentiment TEXT, score REAL, confidence REAL, topic TEXT,
    keywords TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_reviews_dataset ON reviews(dataset_id);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Storage:
    def __init__(self, path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)
            # Databases created before token tracking lack this column.
            columns = {row["name"] for row in db.execute("PRAGMA table_info(datasets)")}
            if "tokens_used" not in columns:
                db.execute("ALTER TABLE datasets ADD COLUMN tokens_used INTEGER")
            # Jobs live in this process, so any left over were interrupted.
            db.execute("UPDATE datasets SET status='failed', "
                       "error='Interrupted by a server restart. Upload the file again.' "
                       "WHERE status='processing'")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # --- accounts -------------------------------------------------------
    def create_user(self, email, company, password) -> dict | None:
        """Return the new user, or None if the email is taken."""
        try:
            with self._db() as db:
                cur = db.execute(
                    "INSERT INTO users(email, company, password_hash, created_at) VALUES (?,?,?,?)",
                    (email, company, generate_password_hash(password), _now().isoformat()))
                return {"id": cur.lastrowid, "email": email, "company": company}
        except sqlite3.IntegrityError:
            return None

    def verify_user(self, email, password) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            return {"id": row["id"], "email": row["email"], "company": row["company"]}
        return None

    def issue_token(self, user_id, days) -> str:
        token = secrets.token_urlsafe(32)
        with self._db() as db:
            db.execute("DELETE FROM tokens WHERE expires_at < ?", (_now().isoformat(),))
            db.execute("INSERT INTO tokens VALUES (?,?,?)",
                       (_hash(token), user_id, (_now() + timedelta(days=days)).isoformat()))
        return token

    def user_for_token(self, token) -> dict | None:
        with self._db() as db:
            row = db.execute(
                "SELECT u.id, u.email, u.company FROM tokens t JOIN users u ON u.id=t.user_id "
                "WHERE t.token_hash=? AND t.expires_at > ?",
                (_hash(token), _now().isoformat())).fetchone()
        return dict(row) if row else None

    def revoke_token(self, token):
        with self._db() as db:
            db.execute("DELETE FROM tokens WHERE token_hash=?", (_hash(token),))

    # --- token usage ----------------------------------------------------
    def tokens_this_month(self, user_id) -> int:
        with self._db() as db:
            row = db.execute("SELECT tokens FROM token_usage WHERE user_id=? AND month=?",
                             (user_id, f"{_now():%Y-%m}")).fetchone()
        return row["tokens"] if row else 0

    def add_tokens(self, user_id, tokens):
        with self._db() as db:
            self._add_tokens(db, user_id, tokens)

    @staticmethod
    def _add_tokens(db, user_id, tokens):
        db.execute("INSERT INTO token_usage VALUES (?,?,?) ON CONFLICT(user_id, month) "
                   "DO UPDATE SET tokens = tokens + excluded.tokens",
                   (user_id, f"{_now():%Y-%m}", tokens))

    # --- datasets -------------------------------------------------------
    def create_dataset(self, user_id, name, reviews, skipped) -> dict:
        with self._db() as db:
            cur = db.execute(
                "INSERT INTO datasets(user_id, name, status, review_count, skipped, created_at) "
                "VALUES (?,?,'processing',?,?,?)",
                (user_id, name, len(reviews), skipped, _now().isoformat()))
            dataset_id = cur.lastrowid
            db.executemany(
                "INSERT INTO reviews(dataset_id, text, date, rating, product) VALUES (?,?,?,?,?)",
                [(dataset_id, r["text"], r["date"], r["rating"], r["product"]) for r in reviews])
        return self.get_dataset(user_id, dataset_id)

    def list_datasets(self, user_id) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM datasets WHERE user_id=? ORDER BY id DESC",
                              (user_id,)).fetchall()
        return [self._public(r) for r in rows]

    def get_dataset(self, user_id, dataset_id) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM datasets WHERE id=? AND user_id=?",
                             (dataset_id, user_id)).fetchone()
        return self._public(row) if row else None

    @staticmethod
    def _public(row) -> dict:
        return {k: row[k] for k in row.keys() if k != "user_id"}

    def delete_dataset(self, user_id, dataset_id):
        with self._db() as db:
            db.execute("DELETE FROM datasets WHERE id=? AND user_id=?", (dataset_id, user_id))

    def set_progress(self, dataset_id, progress):
        with self._db() as db:
            db.execute("UPDATE datasets SET progress=? WHERE id=?", (progress, dataset_id))

    def fail_dataset(self, dataset_id, error):
        with self._db() as db:
            db.execute("UPDATE datasets SET status='failed', error=? WHERE id=?",
                       (error, dataset_id))

    def review_texts(self, dataset_id) -> list[tuple[int, str]]:
        with self._db() as db:
            return [tuple(r) for r in db.execute(
                "SELECT id, text FROM reviews WHERE dataset_id=? ORDER BY id", (dataset_id,))]

    def save_results(self, user_id, dataset_id, ids, results, tokens):
        """Store the results and charge the tokens together, so failures cost nothing."""
        with self._db() as db:
            self._add_tokens(db, user_id, tokens)
            db.executemany(
                "UPDATE reviews SET sentiment=?, score=?, confidence=?, topic=?, keywords=? "
                "WHERE id=?",
                [(r["sentiment"], r["score"], r["confidence"], r["topic"],
                  json.dumps(r["keywords"], ensure_ascii=False), i)
                 for i, r in zip(ids, results)])
            db.execute("UPDATE datasets SET status='ready', progress=1, tokens_used=? WHERE id=?",
                       (tokens, dataset_id))

    def get_reviews(self, dataset_id, start=None, end=None, product=None,
                    sentiment=None, topic=None) -> list[dict]:
        sql = ("SELECT id, text, date, rating, product, sentiment, score, confidence, topic, "
               "keywords FROM reviews WHERE dataset_id=?")
        args = [dataset_id]
        for clause, value in ((" AND date >= ?", start), (" AND date <= ?", end),
                              (" AND product = ?", product), (" AND sentiment = ?", sentiment),
                              (" AND topic = ?", topic)):
            if value:
                sql += clause
                args.append(value)
        with self._db() as db:
            rows = [dict(r) for r in db.execute(sql + " ORDER BY id", args)]
        for row in rows:
            row["keywords"] = json.loads(row["keywords"])
        return rows

    def filter_options(self, dataset_id) -> dict:
        with self._db() as db:
            products = [r[0] for r in db.execute(
                "SELECT DISTINCT product FROM reviews WHERE dataset_id=? AND product IS NOT NULL "
                "ORDER BY product", (dataset_id,))]
            low, high = db.execute("SELECT MIN(date), MAX(date) FROM reviews WHERE dataset_id=?",
                                   (dataset_id,)).fetchone()
        return {"products": products, "min_date": low, "max_date": high}
