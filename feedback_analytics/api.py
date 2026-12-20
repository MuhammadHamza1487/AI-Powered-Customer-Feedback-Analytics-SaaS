"""Flask REST API."""
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import wraps

from flask import Flask, Response, g, jsonify, request
from werkzeug.exceptions import HTTPException

from . import config, reports
from .ingest import FIELDS, IngestError, extract_reviews, read_table
from .insights import SENTIMENTS, build_insights
from .nlp import NLPEngine
from .storage import Storage

log = logging.getLogger(__name__)
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message, self.status = message, status


def create_app(db_path=None, engine=None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
    store = Storage(db_path or config.DB_PATH)
    engine = engine or NLPEngine()
    # One worker: the models are CPU-bound, so parallel jobs would only compete.
    jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")

    # --- helpers --------------------------------------------------------
    def run_analysis(dataset_id):
        try:
            pairs = store.review_texts(dataset_id)
            if not pairs:
                return  # deleted while queued
            ids, texts = zip(*pairs)
            results = engine.analyze(list(texts),
                                     lambda f: store.set_progress(dataset_id, f * 0.99))
            store.save_results(dataset_id, ids, results)
        except Exception:
            log.exception("Analysis of dataset %s failed", dataset_id)
            store.fail_dataset(dataset_id, "Analysis failed. See the API server log for details.")

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            scheme, _, token = request.headers.get("Authorization", "").partition(" ")
            g.user = store.user_for_token(token) if scheme == "Bearer" and token else None
            if g.user is None:
                raise ApiError("Sign in required.", 401)
            g.token = token
            return view(*args, **kwargs)
        return wrapped

    def json_body() -> dict:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ApiError("Send a JSON object.")
        return body

    def text_field(body, name) -> str:
        value = body.get(name, "")
        if not isinstance(value, str):
            raise ApiError(f"'{name}' must be text.")
        return value

    def dataset_or_404(dataset_id, ready=False) -> dict:
        dataset = store.get_dataset(g.user["id"], dataset_id)
        if dataset is None:
            raise ApiError("Dataset not found.", 404)
        if ready and dataset["status"] != "ready":
            raise ApiError(f"Dataset is not ready (status: {dataset['status']}).", 409)
        return dataset

    def filters() -> dict:
        chosen = {k: request.args.get(k) or None
                  for k in ("start", "end", "product", "sentiment", "topic")}
        for key in ("start", "end"):
            if chosen[key]:
                try:
                    chosen[key] = date.fromisoformat(chosen[key]).isoformat()
                except ValueError:
                    raise ApiError(f"'{key}' must be a date like 2025-01-31.") from None
        if chosen["sentiment"] and chosen["sentiment"] not in SENTIMENTS:
            raise ApiError(f"'sentiment' must be one of {', '.join(SENTIMENTS)}.")
        return chosen

    def download(data, mimetype, dataset, suffix) -> Response:
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", dataset["name"]).strip("_") or "dataset"
        return Response(data, mimetype=mimetype, headers={
            "Content-Disposition": f'attachment; filename="{stem}_{suffix}"'})

    # --- errors ---------------------------------------------------------
    @app.errorhandler(ApiError)
    def on_api_error(exc):
        return jsonify(error=exc.message), exc.status

    @app.errorhandler(IngestError)
    def on_ingest_error(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(413)
    def on_too_large(_):
        return jsonify(error=f"File is larger than {config.MAX_UPLOAD_MB} MB."), 413

    @app.errorhandler(HTTPException)
    def on_http_error(exc):
        return jsonify(error=exc.description), exc.code

    @app.errorhandler(Exception)
    def on_unexpected(_):
        log.exception("Unhandled error")
        return jsonify(error="Internal server error."), 500

    # --- accounts -------------------------------------------------------
    @app.get("/api/health")
    def health():
        return jsonify(status="ok")

    @app.post("/api/auth/register")
    def register():
        body = json_body()
        email = text_field(body, "email").strip().lower()
        company = text_field(body, "company").strip()
        password = text_field(body, "password")
        if not EMAIL.fullmatch(email):
            raise ApiError("Enter a valid email address.")
        if not company:
            raise ApiError("Enter your company name.")
        if len(password) < 8:
            raise ApiError("Password must be at least 8 characters.")
        user = store.create_user(email, company, password)
        if user is None:
            raise ApiError("An account with that email already exists.", 409)
        return jsonify(user=user, token=store.issue_token(user["id"], config.TOKEN_DAYS)), 201

    @app.post("/api/auth/login")
    def login():
        body = json_body()
        user = store.verify_user(text_field(body, "email").strip().lower(),
                                 text_field(body, "password"))
        if user is None:
            raise ApiError("Wrong email or password.", 401)
        return jsonify(user=user, token=store.issue_token(user["id"], config.TOKEN_DAYS))

    @app.post("/api/auth/logout")
    @login_required
    def logout():
        store.revoke_token(g.token)
        return "", 204

    # --- analysis -------------------------------------------------------
    @app.post("/api/analyze")
    @login_required
    def analyze():
        """Analyse up to 50 texts immediately, without storing them."""
        texts = json_body().get("texts")
        if (not isinstance(texts, list) or not 1 <= len(texts) <= 50
                or not all(isinstance(t, str) and t.strip() for t in texts)):
            raise ApiError("'texts' must be a list of 1 to 50 non-empty strings.")
        results = engine.analyze([t[:5000] for t in texts])
        return jsonify(results=[{"text": t, **r} for t, r in zip(texts, results)])

    @app.get("/api/datasets")
    @login_required
    def list_datasets():
        return jsonify(datasets=store.list_datasets(g.user["id"]))

    @app.post("/api/datasets")
    @login_required
    def upload():
        file = request.files.get("file")
        if file is None or not file.filename:
            raise ApiError("Attach a file in the 'file' field.")
        frame = read_table(file.read(), file.filename)
        mapping = {f: request.form[f"{f}_column"] for f in FIELDS if f"{f}_column" in request.form}
        reviews, skipped = extract_reviews(frame, mapping, config.MAX_REVIEWS)
        name = (request.form.get("name", "").strip() or file.filename)[:120]
        dataset = store.create_dataset(g.user["id"], name, reviews, skipped)
        jobs.submit(run_analysis, dataset["id"])
        return jsonify(dataset=dataset), 202

    @app.get("/api/datasets/<int:dataset_id>")
    @login_required
    def get_dataset(dataset_id):
        return jsonify(dataset=dataset_or_404(dataset_id))

    @app.delete("/api/datasets/<int:dataset_id>")
    @login_required
    def delete_dataset(dataset_id):
        dataset_or_404(dataset_id)
        store.delete_dataset(g.user["id"], dataset_id)
        return "", 204

    @app.get("/api/datasets/<int:dataset_id>/insights")
    @login_required
    def insights(dataset_id):
        dataset_or_404(dataset_id, ready=True)
        result = build_insights(store.get_reviews(dataset_id, **filters()))
        return jsonify(**result, options=store.filter_options(dataset_id))

    @app.get("/api/datasets/<int:dataset_id>/reviews")
    @login_required
    def reviews(dataset_id):
        dataset_or_404(dataset_id, ready=True)
        return jsonify(reviews=store.get_reviews(dataset_id, **filters()))

    @app.get("/api/datasets/<int:dataset_id>/export.csv")
    @login_required
    def export_csv(dataset_id):
        dataset = dataset_or_404(dataset_id, ready=True)
        rows = store.get_reviews(dataset_id, **filters())
        return download(reports.reviews_csv(rows), "text/csv", dataset, "analysis.csv")

    @app.get("/api/datasets/<int:dataset_id>/report.pdf")
    @login_required
    def export_pdf(dataset_id):
        dataset = dataset_or_404(dataset_id, ready=True)
        chosen = filters()
        rows = store.get_reviews(dataset_id, **chosen)
        note = ", ".join(f"{k} = {v}" for k, v in chosen.items() if v)
        pdf = reports.insights_pdf(dataset["name"], g.user["company"],
                                   build_insights(rows), rows, note)
        return download(pdf, "application/pdf", dataset, "report.pdf")

    return app
