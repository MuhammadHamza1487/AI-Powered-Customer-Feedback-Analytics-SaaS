"""Aggregate analysed reviews into the numbers the dashboard and reports show."""
from collections import Counter, defaultdict

import pandas as pd

SENTIMENTS = ("positive", "neutral", "negative")
MIN_GROUP = 3  # smallest group worth calling out in a highlight


def _summary(rows) -> dict:
    total = len(rows)
    counts = Counter(r["sentiment"] for r in rows)
    ratings = [r["rating"] for r in rows if r["rating"] is not None]
    return {
        "total": total,
        **{s: counts[s] for s in SENTIMENTS},
        **{f"{s}_pct": round(100 * counts[s] / total, 1) if total else 0.0 for s in SENTIMENTS},
        "net_sentiment": (round(100 * (counts["positive"] - counts["negative"]) / total, 1)
                          if total else 0.0),
        "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
    }


def _grouped(rows, key) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row[key]:
            groups[row[key]].append(row)
    result = [{key: name, **_summary(members)} for name, members in groups.items()]
    return sorted(result, key=lambda g: (-g["total"], g[key]))


def _trend(rows) -> tuple[str | None, list[dict]]:
    dated = [r for r in rows if r["date"]]
    if not dated:
        return None, []
    days = pd.to_datetime(pd.Series([r["date"] for r in dated]))
    span = (days.max() - days.min()).days
    unit, freq = (("day", "D") if span <= 31 else
                  ("week", "W") if span <= 182 else ("month", "M"))
    periods = days.dt.to_period(freq)
    buckets = defaultdict(list)
    for row, period in zip(dated, periods):
        buckets[period].append(row)
    # Include empty periods so gaps in feedback stay visible.
    return unit, [
        {"period": p.start_time.strftime("%Y-%m-%d"), **_summary(buckets.get(p, []))}
        for p in pd.period_range(periods.min(), periods.max(), freq=freq)
    ]


def period_label(period: str, unit: str) -> str:
    """'2025-03-01' -> 'Mar 2025' for months; days and weeks keep the day."""
    return pd.Timestamp(period).strftime("%b %Y" if unit == "month" else "%d %b %Y")


def _keywords(rows, sentiment, top_n=10) -> list[dict]:
    counts = Counter(k for r in rows if r["sentiment"] == sentiment for k in r["keywords"])
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"keyword": k, "count": c} for k, c in ranked[:top_n]]


def _highlights(summary, topics, products, unit, trend) -> list[str]:
    if not summary["total"]:
        return []
    notes = [f"{summary['positive_pct']:.0f}% of {summary['total']} reviews are positive and "
             f"{summary['negative_pct']:.0f}% are negative."]
    sized = [t for t in topics if t["total"] >= MIN_GROUP]
    if len(sized) > 1:
        worst = max(sized, key=lambda t: t["negative_pct"])
        best = max(sized, key=lambda t: t["positive_pct"])
        if worst["negative"]:
            notes.append(f"Biggest pain point: \"{worst['topic']}\". "
                         f"{worst['negative_pct']:.0f}% of its {worst['total']} reviews are negative.")
        if best["positive"] and best is not worst:
            notes.append(f"Strongest area: \"{best['topic']}\". "
                         f"{best['positive_pct']:.0f}% of its {best['total']} reviews are positive.")
    sized = [p for p in products if p["total"] >= MIN_GROUP]
    if len(sized) > 1:
        low = min(sized, key=lambda p: p["net_sentiment"])
        notes.append(f"Product with the lowest net sentiment: {low['product']} "
                     f"({low['net_sentiment']:+.0f}).")
    filled = [t for t in trend if t["total"] >= MIN_GROUP]
    if len(filled) > 1:
        change = filled[-1]["net_sentiment"] - filled[0]["net_sentiment"]
        if abs(change) >= 5:
            notes.append(f"Net sentiment {'rose' if change > 0 else 'fell'} {abs(change):.0f} points "
                         f"between {'the weeks of ' if unit == 'week' else ''}"
                         f"{period_label(filled[0]['period'], unit)} and "
                         f"{period_label(filled[-1]['period'], unit)}.")
    return notes


def build_insights(rows: list[dict]) -> dict:
    summary = _summary(rows)
    topics = _grouped(rows, "topic")
    products = _grouped(rows, "product")
    unit, trend = _trend(rows)
    return {
        "summary": summary,
        "trend_unit": unit,
        "trend": trend,
        "topics": topics,
        "products": products,
        "keywords": {s: _keywords(rows, s) for s in ("positive", "negative")},
        "highlights": _highlights(summary, topics, products, unit, trend),
    }
