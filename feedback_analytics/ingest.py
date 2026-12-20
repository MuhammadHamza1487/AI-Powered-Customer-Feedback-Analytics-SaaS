"""Turn an uploaded CSV/XLSX into clean review rows."""
import io
import math

import pandas as pd

MAX_TEXT_CHARS = 5000
FIELDS = ("text", "date", "rating", "product")

# Checked in order, so more specific names come first.
COLUMN_HINTS = {
    "text": ["review_text", "review text", "review_body", "review", "feedback",
             "comment", "comments", "text", "body", "content", "message"],
    "date": ["review_date", "date", "created_at", "timestamp", "submitted_at", "time"],
    "rating": ["rating", "stars", "star_rating", "score"],
    "product": ["product", "product_name", "category", "service", "location", "source"],
}


class IngestError(ValueError):
    """The upload cannot be used; the message is safe to show to the user."""


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    try:
        if name.endswith(".xlsx"):
            frame = pd.read_excel(io.BytesIO(data), dtype=object)
        elif name.endswith(".csv"):
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1252", errors="replace")
            frame = pd.read_csv(io.StringIO(text), dtype=str)
        else:
            raise IngestError("Unsupported file type. Upload a .csv or .xlsx file.")
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"Could not read the file: {exc}") from exc
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.empty:
        raise IngestError("The file has no data rows.")
    if frame.columns.has_duplicates:
        raise IngestError("The file has two columns with the same name.")
    return frame


def detect_columns(frame: pd.DataFrame) -> dict:
    """Guess which column holds each field; None where nothing matches."""
    by_lower = {c.lower(): c for c in frame.columns}
    found = {
        field: next((by_lower[h] for h in hints if h in by_lower), None)
        for field, hints in COLUMN_HINTS.items()
    }
    if found["text"] is None:
        # Fall back to the wordiest column that is not already claimed.
        taken = set(found.values())
        lengths = {
            c: frame[c].dropna().astype(str).str.len().mean()
            for c in frame.columns if c not in taken
        }
        lengths = {c: v for c, v in lengths.items() if v >= 15}
        if lengths:
            found["text"] = max(lengths, key=lengths.get)
    return found


def _rating(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def extract_reviews(frame: pd.DataFrame, mapping: dict | None = None,
                    max_reviews: int = 5000) -> tuple[list[dict], int]:
    """Return (reviews, number of rows skipped because the text was blank).

    `mapping` overrides detection per field. A field mapped to "" is ignored.
    """
    columns = detect_columns(frame)
    for field, column in (mapping or {}).items():
        if column and column not in frame.columns:
            raise IngestError(f"Column '{column}' is not in the file.")
        columns[field] = column or None
    if not columns["text"]:
        raise IngestError("Could not find a review text column. Choose one explicitly.")

    texts = frame[columns["text"]].fillna("").astype(str).str.strip()
    # Keep anything with visible content, including emoji-only reviews.
    keep = texts != ""
    skipped = int((~keep).sum())
    if not keep.any():
        raise IngestError("No usable review text was found in that column.")
    if keep.sum() > max_reviews:
        raise IngestError(
            f"The file has {int(keep.sum())} reviews; the limit is {max_reviews} per upload."
        )

    dates = None
    if columns["date"]:
        dates = pd.to_datetime(
            frame[columns["date"]], errors="coerce", format="mixed", utc=True
        )

    reviews = []
    for index in frame.index[keep]:
        date = dates[index] if dates is not None else None
        product = frame.at[index, columns["product"]] if columns["product"] else None
        reviews.append({
            "text": texts[index][:MAX_TEXT_CHARS],
            "date": None if date is None or pd.isna(date) else date.strftime("%Y-%m-%d"),
            "rating": _rating(frame.at[index, columns["rating"]]) if columns["rating"] else None,
            "product": None if product is None or pd.isna(product) else str(product).strip() or None,
        })
    return reviews, skipped
