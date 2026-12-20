"""Streamlit dashboard. Talks to the Flask API only, never to the database."""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from feedback_analytics.config import API_URL  # noqa: E402
from feedback_analytics.ingest import IngestError, detect_columns, read_table  # noqa: E402

SAMPLE = ROOT / "sample_data" / "reviews.csv"
# Polarity, not identity: two opposite hues around a neutral gray.
COLORS = {"positive": "#257de0", "neutral": "#b8b8b8", "negative": "#ec4647"}
INK, MUTED, GRID = "#191919", "#666666", "#ececec"

st.set_page_config(page_title="Customer Feedback Analytics", page_icon="💬", layout="wide")


# --- API client ----------------------------------------------------------
class ApiFailure(Exception):
    pass


def api(method, path, raw=False, **kwargs):
    headers = {}
    if "token" in st.session_state:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        response = requests.request(method, f"{API_URL}/api{path}", headers=headers,
                                    timeout=600, **kwargs)
    except requests.RequestException as exc:
        raise ApiFailure(f"Cannot reach the API at {API_URL}. Is it running?") from exc
    if response.status_code == 401 and "token" in st.session_state:
        st.session_state.clear()  # session expired
        st.rerun()
    if not response.ok:
        try:
            message = response.json()["error"]
        except (ValueError, KeyError):
            message = f"API error {response.status_code}"
        raise ApiFailure(message)
    if raw:
        return response.content
    return response.json() if response.content else None


# --- Charts --------------------------------------------------------------
def style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=0, r=10, t=34, b=0), bargap=0.35,
        paper_bgcolor="white", plot_bgcolor="white", font=dict(color=INK, size=13),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"),
        hoverlabel=dict(bgcolor="white", font_color=INK), barcornerradius=3,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, automargin=True)
    return fig


def volume_chart(trend, unit):
    fig = go.Figure()
    for name, color in COLORS.items():
        fig.add_bar(x=trend["period"], y=trend[name], name=name.capitalize(),
                    marker=dict(color=color, line=dict(color="white", width=1)),
                    hovertemplate="%{y}")
    style(fig, 320).update_layout(barmode="stack", hovermode="x unified")
    fig.update_yaxes(title="Reviews", rangemode="tozero")
    fig.update_xaxes(showgrid=False, hoverformat="%b %Y" if unit == "month" else "%d %b %Y")
    return fig


def net_chart(trend, unit):
    # A period without reviews has no sentiment, so leave a gap there.
    net = trend["net_sentiment"].where(trend["total"] > 0)
    fig = go.Figure(go.Scatter(
        x=trend["period"], y=net, mode="lines+markers", customdata=trend["total"],
        line=dict(color=COLORS["positive"], width=2), marker=dict(size=8),
        hovertemplate="%{x}<br>Net sentiment %{y:+.0f}<br>%{customdata} reviews<extra></extra>"))
    style(fig, 320).update_layout(hovermode="x", showlegend=False)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_yaxes(title="Positive % minus negative %", range=[-105, 105])
    fig.update_xaxes(showgrid=False, showspikes=True, spikethickness=1, spikecolor=MUTED,
                     spikedash="solid", hoverformat="%b %Y" if unit == "month" else "%d %b %Y")
    return fig


def share_chart(groups, key):
    labels = [f"{name}  ({total})" for name, total in zip(groups[key], groups["total"])]
    fig = go.Figure()
    for name, color in COLORS.items():
        fig.add_bar(
            y=labels, x=groups[f"{name}_pct"], name=name.capitalize(), orientation="h",
            marker=dict(color=color, line=dict(color="white", width=2)),
            customdata=groups[name],
            hovertemplate=f"%{{y}}<br>{name.capitalize()}: %{{x:.0f}}% "
                          "(%{customdata} reviews)<extra></extra>")
    style(fig, 90 + 38 * len(groups)).update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=INK, automargin=True)
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    return fig


def keyword_chart(items, color):
    items = pd.DataFrame(items)
    fig = go.Figure(go.Bar(
        y=items["keyword"], x=items["count"], orientation="h", marker_color=color,
        text=items["count"], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x} reviews<extra></extra>"))
    style(fig, 60 + 30 * len(items)).update_layout(showlegend=False, margin_t=5, margin_r=40)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=INK, automargin=True)
    fig.update_xaxes(visible=False)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, config={"displayModeBar": False}, theme=None)


# --- Screens -------------------------------------------------------------
def auth_screen():
    _, middle, _ = st.columns([1, 1.3, 1])
    with middle:
        st.title("Customer Feedback Analytics")
        st.write("Upload customer reviews and see what people feel, and what they talk about.")
        sign_in, sign_up = st.tabs(["Sign in", "Create account"])
        with sign_in, st.form("login"):
            body = {"email": st.text_input("Email"),
                    "password": st.text_input("Password", type="password")}
            if st.form_submit_button("Sign in", type="primary"):
                authenticate("/auth/login", body)
        with sign_up, st.form("register"):
            body = {"company": st.text_input("Company name"),
                    "email": st.text_input("Work email"),
                    "password": st.text_input("Choose a password", type="password",
                                              help="At least 8 characters")}
            if st.form_submit_button("Create account", type="primary"):
                authenticate("/auth/register", body)


def authenticate(path, body):
    try:
        result = api("POST", path, json=body)
    except ApiFailure as exc:
        st.error(str(exc))
        return
    st.session_state.token = result["token"]
    st.session_state.user = result["user"]
    st.rerun()


def submit_upload(name, data, filename, mapping):
    form = {"name": name, **{f"{k}_column": v or "" for k, v in mapping.items()}}
    result = api("POST", "/datasets", files={"file": (filename, data)}, data=form)
    # Applied on the next run, before the widgets that own these values exist.
    st.session_state.pending_dataset = result["dataset"]["id"]
    st.session_state.pending_page = "Dashboard"
    st.rerun()


def upload_screen():
    st.title("Upload reviews")
    st.write("Use a CSV or Excel file with one review per row. Date, rating and product "
             "columns are optional.")
    if SAMPLE.exists():
        data = SAMPLE.read_bytes()
        with st.container(horizontal=True):
            if st.button("Try it with sample data"):
                submit_upload("Sample reviews", data, SAMPLE.name,
                              detect_columns(read_table(data, SAMPLE.name)))
            st.download_button("Download the sample file", data, "sample_reviews.csv", "text/csv")
    file = st.file_uploader("Review file", type=["csv", "xlsx"])
    if file is None:
        return
    try:
        frame = read_table(file.getvalue(), file.name)
    except IngestError as exc:
        st.error(str(exc))
        return
    st.caption(f"{len(frame)} rows. First five shown.")
    st.dataframe(frame.head().astype(str), hide_index=True)

    guess = detect_columns(frame)
    columns = list(frame.columns)
    name = st.text_input("Dataset name", value=Path(file.name).stem)
    pickers = st.columns(4)
    mapping = {"text": pickers[0].selectbox(
        "Review text", columns, index=columns.index(guess["text"]) if guess["text"] else 0)}
    for picker, field in zip(pickers[1:], ("date", "rating", "product")):
        options = [None] + columns
        mapping[field] = picker.selectbox(
            field.capitalize(), options, index=options.index(guess[field]),
            format_func=lambda c: "Not in file" if c is None else c)
    if st.button("Analyze reviews", type="primary"):
        submit_upload(name, file.getvalue(), file.name, mapping)


@st.fragment(run_every=2)
def progress_panel(dataset_id):
    try:
        dataset = api("GET", f"/datasets/{dataset_id}")["dataset"]
    except ApiFailure as exc:
        st.error(str(exc))
        return
    if dataset["status"] != "processing":
        st.rerun()
    st.progress(min(dataset["progress"], 1.0),
                text=f"Analyzing {dataset['review_count']} reviews: {dataset['progress']:.0%}")
    st.caption("The very first analysis downloads the language models (about 600 MB), so it "
               "can stay at 0% for several minutes.")


def filter_bar(dataset_id, options):
    params = {}
    columns = st.columns([2, 1, 1])
    if options["min_date"]:
        low = pd.to_datetime(options["min_date"]).date()
        high = pd.to_datetime(options["max_date"]).date()
        chosen = columns[0].date_input("Date range", (low, high), min_value=low, max_value=high,
                                       key=f"dates_{dataset_id}")
        # Mid-selection the widget returns one date. Only send a range that narrows
        # the data, because sending one also excludes undated reviews.
        if len(chosen) == 2 and tuple(chosen) != (low, high):
            params["start"], params["end"] = (d.isoformat() for d in chosen)
    if options["products"]:
        product = columns[1].selectbox(
            "Product", [None] + options["products"], key=f"product_{dataset_id}",
            format_func=lambda p: "All products" if p is None else p)
        if product:
            params["product"] = product
    sentiment = columns[2].selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"],
                                     key=f"sentiment_{dataset_id}")
    if sentiment != "All":
        params["sentiment"] = sentiment.lower()
    return params


def plain(text):
    """Escape markdown so labels taken from reviews render literally."""
    return "".join("\\" + c if c in r"\`*_{}[]<>#$~|:" else c for c in text)


def dashboard_screen():
    datasets = api("GET", "/datasets")["datasets"]
    if not datasets:
        st.title("Dashboard")
        st.info("No datasets yet. Choose **Upload** in the sidebar to add your first one.")
        return
    by_id = {d["id"]: d for d in datasets}
    pending = st.session_state.pop("pending_dataset", None)
    if pending in by_id:
        st.session_state.dataset = pending
    elif st.session_state.get("dataset") not in by_id:
        st.session_state.dataset = datasets[0]["id"]
    dataset_id = st.sidebar.selectbox("Dataset", list(by_id), key="dataset",
                                      format_func=lambda i: f"{by_id[i]['name']} (#{i})")
    dataset = by_id[dataset_id]
    with st.sidebar.popover("Delete dataset"):
        st.write(f"Delete **{plain(dataset['name'])}** and its "
                 f"{dataset['review_count']} reviews?")
        if st.button("Delete permanently", type="primary"):
            api("DELETE", f"/datasets/{dataset_id}")
            st.rerun()

    st.title(plain(dataset["name"]))
    if dataset["status"] == "processing":
        progress_panel(dataset_id)
        return
    if dataset["status"] == "failed":
        st.error(dataset["error"])
        return
    if dataset["skipped"]:
        st.caption(f"{dataset['skipped']} rows without review text were skipped.")

    filters = st.container()
    options = api("GET", f"/datasets/{dataset_id}/insights")["options"]
    with filters:
        params = filter_bar(dataset_id, options)
    insights = api("GET", f"/datasets/{dataset_id}/insights", params=params)
    summary = insights["summary"]
    if not summary["total"]:
        st.info("No reviews match these filters.")
        return

    tiles = st.columns(5)
    tiles[0].metric("Reviews", f"{summary['total']:,}")
    tiles[1].metric("Positive", f"{summary['positive_pct']:.0f}%")
    tiles[2].metric("Negative", f"{summary['negative_pct']:.0f}%")
    tiles[3].metric("Net sentiment", f"{summary['net_sentiment']:+.0f}",
                    help="Positive % minus negative %, from -100 to +100")
    if summary["avg_rating"] is not None:
        tiles[4].metric("Average rating", summary["avg_rating"])

    overview, topics, reviews, export = st.tabs(
        ["Overview", "Topics and keywords", "Reviews", "Export"])
    with overview:
        overview_tab(insights)
    with topics:
        topics_tab(insights)
    with reviews:
        reviews_tab(dataset_id, params, insights)
    with export:
        export_tab(dataset_id, params)


def overview_tab(insights):
    st.subheader("Key findings")
    for note in insights["highlights"]:
        st.markdown("- " + plain(note))
    if insights["trend"]:
        trend, unit = pd.DataFrame(insights["trend"]), insights["trend_unit"]
        left, right = st.columns(2)
        with left:
            st.subheader(f"Reviews per {unit}")
            show(volume_chart(trend, unit), "volume")
        with right:
            st.subheader(f"Net sentiment per {unit}")
            show(net_chart(trend, unit), "net")
        with st.expander("Show trend data as a table"):
            st.dataframe(trend[["period", "total", *COLORS, "net_sentiment"]], hide_index=True)
    else:
        st.info("Add a date column to your file to see trends.")
    if insights["products"]:
        st.subheader("Sentiment by product")
        show(share_chart(pd.DataFrame(insights["products"][:15]), "product"), "products")
        if len(insights["products"]) > 15:
            st.caption(f"The 15 most reviewed of {len(insights['products'])} products.")


def topics_tab(insights):
    table = pd.DataFrame(insights["topics"])
    st.subheader("Sentiment by topic")
    st.caption("Topics are groups of similar reviews, named after their most "
               "distinctive words. Review counts are in brackets.")
    show(share_chart(table, "topic"), "topics")
    with st.expander("Show topic data as a table"):
        st.dataframe(table[["topic", "total", *COLORS, "net_sentiment"]], hide_index=True)
    for column, sentiment in zip(st.columns(2), ("positive", "negative")):
        with column:
            st.subheader(f"Keywords in {sentiment} reviews")
            words = insights["keywords"][sentiment]
            if words:
                show(keyword_chart(words, COLORS[sentiment]), f"keywords_{sentiment}")
            else:
                st.caption("None for these filters.")


def reviews_tab(dataset_id, params, insights):
    rows = pd.DataFrame(api("GET", f"/datasets/{dataset_id}/reviews", params=params)["reviews"])
    left, right = st.columns([1, 2])
    topic = left.selectbox("Topic", [None] + [t["topic"] for t in insights["topics"]],
                           format_func=lambda t: "All topics" if t is None else t)
    search = right.text_input("Search review text")
    if topic:
        rows = rows[rows["topic"] == topic]
    if search:
        rows = rows[rows["text"].str.contains(search, case=False, regex=False)]
    st.caption(f"{len(rows)} reviews")
    st.dataframe(
        rows[["text", "sentiment", "score", "topic", "keywords", "date", "rating", "product"]],
        hide_index=True, height=520,
        column_config={
            "text": st.column_config.TextColumn("Review", width="large"),
            "sentiment": "Sentiment", "topic": "Topic", "date": "Date",
            "rating": "Rating", "product": "Product",
            "score": st.column_config.NumberColumn(
                "Score", format="%.2f", help="-1 is most negative, +1 is most positive"),
            "keywords": st.column_config.ListColumn("Keywords")})


def export_tab(dataset_id, params):
    st.write("Both files use the date, product and sentiment filters selected above.")
    base, stem = f"/datasets/{dataset_id}", f"feedback_{dataset_id}"
    with st.container(horizontal=True):
        st.download_button("Download PDF report",
                           api("GET", f"{base}/report.pdf", raw=True, params=params),
                           f"{stem}_report.pdf", "application/pdf", type="primary")
        st.download_button("Download analyzed reviews (CSV)",
                           api("GET", f"{base}/export.csv", raw=True, params=params),
                           f"{stem}_analysis.csv", "text/csv")


def quick_screen():
    st.title("Analyze a single review")
    with st.form("quick"):
        text = st.text_area("Review text", height=120, max_chars=5000,
                            placeholder="Paste a customer review")
        submitted = st.form_submit_button("Analyze", type="primary")
    if not submitted:
        return
    if not text.strip():
        st.warning("Enter some text first.")
        return
    with st.spinner("Analyzing"):
        result = api("POST", "/analyze", json={"texts": [text]})["results"][0]
    left, middle, right = st.columns(3)
    left.metric("Sentiment", result["sentiment"].capitalize())
    middle.metric("Confidence", f"{result['confidence']:.0%}")
    right.metric("Score", f"{result['score']:+.2f}", help="From -1 to +1")
    st.write("**Keywords:** " + (plain(", ".join(result["keywords"])) or "none found"))


SCREENS = {"Dashboard": dashboard_screen, "Upload": upload_screen,
           "Single review": quick_screen}


def main():
    if "token" not in st.session_state:
        auth_screen()
        return
    if "pending_page" in st.session_state:
        st.session_state.page = st.session_state.pop("pending_page")
    st.sidebar.markdown(f"**{plain(st.session_state.user['company'])}**")
    st.sidebar.text(st.session_state.user["email"])
    page = st.sidebar.radio("Go to", list(SCREENS), key="page")
    try:
        SCREENS[page]()
    except ApiFailure as exc:
        st.error(str(exc))
    if st.sidebar.button("Sign out"):
        try:
            api("POST", "/auth/logout")
        except ApiFailure:
            pass  # sign out locally even if the API is down
        st.session_state.clear()
        st.rerun()


main()
