"""The dashboard's screens."""
from pathlib import Path

import pandas as pd
import streamlit as st

from charts import COLORS, keyword_chart, net_chart, share_chart, show, volume_chart
from client import ApiFailure, api
from feedback_analytics.ingest import IngestError, detect_columns, read_table

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "reviews.csv"


def plain(text):
    """Escape markdown so text taken from uploads renders literally."""
    return "".join("\\" + c if c in r"\`*_{}[]<>#$~|:" else c for c in text)


# --- Sign in -------------------------------------------------------------
def auth_screen():
    intro, _, forms = st.columns([1.1, 0.1, 1], vertical_alignment="center")
    with intro:
        st.title("Know what your customers really think", anchor=False)
        st.markdown("Upload your reviews and get sentiment, topics and trends in minutes.")
        st.markdown(
            ":material/sentiment_satisfied: **Sentiment** for every review\n\n"
            ":material/topic: **Topics and keywords** found automatically\n\n"
            ":material/trending_up: **Trends** over time and by product\n\n"
            ":material/download: **Reports** as PDF or CSV")
    with forms:
        sign_in, sign_up = st.tabs(["Sign in", "Create account"])
        with sign_in, st.form("login"):
            body = {"email": st.text_input("Email"),
                    "password": st.text_input("Password", type="password")}
            if st.form_submit_button("Sign in", type="primary", width="stretch"):
                authenticate("/auth/login", body)
        with sign_up, st.form("register"):
            body = {"company": st.text_input("Company name"),
                    "email": st.text_input("Work email"),
                    "password": st.text_input("Choose a password", type="password",
                                              help="At least 8 characters")}
            if st.form_submit_button("Create account", type="primary", width="stretch"):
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


# --- Token usage ---------------------------------------------------------
def token_bar(slot):
    """Draw the tokens used and left this month into `slot`."""
    usage = api("GET", "/usage")["usage"]
    share = min(usage["used"] / usage["limit"], 1.0) if usage["limit"] > 0 else 1.0
    resets = pd.Timestamp(usage["resets_on"])
    with slot.container(border=True, gap="xsmall"):
        st.markdown(":material/toll: **Tokens this month**")
        st.progress(share, text=f"{share:.1%} of {usage['limit']:,}")
        used, left = st.columns(2)
        used.markdown(f"Used  \n**{usage['used']:,}**")
        left.markdown(f"Left  \n**{usage['remaining']:,}**")
        if usage["remaining"] == 0:
            st.markdown(f":material/block: None left until {resets:%d %b}")
        elif share >= 0.8:
            st.markdown(f":material/warning: Running low. Resets {resets:%d %b}")
        else:
            st.markdown(f"Resets {resets:%d %b %Y}")


# --- Upload --------------------------------------------------------------
def submit_upload(name, data, filename, mapping):
    form = {"name": name, **{f"{k}_column": v or "" for k, v in mapping.items()}}
    result = api("POST", "/datasets", files={"file": (filename, data)}, data=form)
    st.session_state.current_dataset = result["dataset"]["id"]
    st.session_state.open_dashboard = True  # the entrypoint switches page
    st.rerun()


def upload_screen():
    st.title("Upload reviews", anchor=False)
    st.markdown("Use a CSV or Excel file with one review per row. Date, rating and product "
                "columns are optional.")
    with st.container(border=True):
        st.markdown("**Your file**")
        file = st.file_uploader("Review file", type=["csv", "xlsx"],
                                label_visibility="collapsed")
        if file is not None:
            column_picker(file)
    if file is None and SAMPLE.exists():
        data = SAMPLE.read_bytes()
        with st.container(border=True):
            st.markdown("**No file yet?**")
            st.markdown("Explore the app with 300 made-up reviews of a small electronics shop.")
            with st.container(horizontal=True):
                if st.button("Try it with sample data", type="primary",
                             icon=":material/play_arrow:"):
                    submit_upload("Sample reviews", data, SAMPLE.name,
                                  detect_columns(read_table(data, SAMPLE.name)))
                st.download_button("Download the sample file", data, "sample_reviews.csv",
                                   "text/csv", icon=":material/download:")


def column_picker(file):
    try:
        frame = read_table(file.getvalue(), file.name)
    except IngestError as exc:
        st.error(str(exc))
        return
    st.markdown(f"{len(frame):,} rows. First five shown.")
    st.dataframe(frame.head().astype(str), hide_index=True, alt="First five rows of the file")

    guess = detect_columns(frame)
    columns = list(frame.columns)
    st.markdown("**Check the columns**")
    pickers = st.columns(4)
    mapping = {"text": pickers[0].selectbox(
        "Review text", columns, index=columns.index(guess["text"]) if guess["text"] else 0)}
    for picker, field in zip(pickers[1:], ("date", "rating", "product")):
        options = [None] + columns
        mapping[field] = picker.selectbox(
            field.capitalize(), options, index=options.index(guess[field]),
            format_func=lambda c: "Not in file" if c is None else c)
    name = st.text_input("Dataset name", value=Path(file.name).stem)
    if st.button("Analyze reviews", type="primary", icon=":material/auto_awesome:"):
        submit_upload(name, file.getvalue(), file.name, mapping)


# --- Dashboard -----------------------------------------------------------
@st.fragment(run_every=2)
def progress_panel(dataset_id):
    try:
        dataset = api("GET", f"/datasets/{dataset_id}")["dataset"]
    except ApiFailure as exc:
        st.error(str(exc))
        return
    if dataset["status"] != "processing":
        st.rerun()
    with st.container(border=True):
        st.progress(min(dataset["progress"], 1.0),
                    text=f"Analyzing {dataset['review_count']} reviews: {dataset['progress']:.0%}")
        st.markdown("The very first analysis downloads the language models (about 600 MB), so it "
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


@st.dialog("Delete dataset")
def confirm_delete(dataset):
    st.markdown(f"Delete **{plain(dataset['name'])}** and its {dataset['review_count']} reviews? "
                "This cannot be undone.")
    if st.button("Delete permanently", type="primary"):
        try:
            api("DELETE", f"/datasets/{dataset['id']}")
        except ApiFailure as exc:
            st.error(str(exc))
            return
        st.rerun()


def choose_dataset(datasets):
    """Header row: title, dataset picker and delete button."""
    by_id = {d["id"]: d for d in datasets}
    ids = list(by_id)
    current = st.session_state.get("current_dataset")
    title, picker, delete = st.columns([2, 1.2, 0.35], vertical_alignment="bottom")
    dataset_id = picker.selectbox("Dataset", ids,
                                  index=ids.index(current) if current in by_id else 0,
                                  format_func=lambda i: f"{by_id[i]['name']} (#{i})")
    st.session_state.current_dataset = dataset_id
    dataset = by_id[dataset_id]
    title.title(plain(dataset["name"]), anchor=False)
    if delete.button("", icon=":material/delete:", help="Delete this dataset", width="stretch",
                     key="delete_dataset"):
        confirm_delete(dataset)
    return dataset


def dashboard_screen():
    datasets = api("GET", "/datasets")["datasets"]
    if not datasets:
        st.title("Dashboard", anchor=False)
        with st.container(border=True, horizontal_alignment="center"):
            st.subheader("No datasets yet", anchor=False)
            st.markdown("Upload a file of customer reviews to see your first insights.")
            if st.button("Upload reviews", type="primary", icon=":material/upload:"):
                st.session_state.open_upload = True
                st.rerun()
        return
    dataset = choose_dataset(datasets)
    dataset_id = dataset["id"]
    if dataset["status"] == "processing":
        progress_panel(dataset_id)
        return
    if dataset["status"] == "failed":
        st.error(dataset["error"])
        return
    details = [f"{dataset['review_count']:,} reviews"]
    if dataset["tokens_used"] is not None:
        details.append(f"{dataset['tokens_used']:,} tokens used")
    if dataset["skipped"]:
        details.append(f"{dataset['skipped']} rows without text skipped")
    st.markdown("  ·  ".join(details))

    options = api("GET", f"/datasets/{dataset_id}/insights")["options"]
    with st.container(border=True):
        params = filter_bar(dataset_id, options)
    insights = api("GET", f"/datasets/{dataset_id}/insights", params=params)
    summary = insights["summary"]
    if not summary["total"]:
        st.info("No reviews match these filters.")
        return

    with st.grid(5 if summary["avg_rating"] is not None else 4, min_column_width=140):
        st.metric("Reviews", f"{summary['total']:,}", border=True)
        st.metric("Positive", f"{summary['positive_pct']:.0f}%", border=True)
        st.metric("Negative", f"{summary['negative_pct']:.0f}%", border=True)
        st.metric("Net sentiment", f"{summary['net_sentiment']:+.0f}", border=True,
                  help="Positive % minus negative %, from -100 to +100")
        if summary["avg_rating"] is not None:
            st.metric("Average rating", summary["avg_rating"], border=True)

    overview, topics, reviews, export = st.tabs(
        [":material/insights: Overview", ":material/topic: Topics and keywords",
         ":material/reviews: Reviews", ":material/download: Export"])
    with overview:
        overview_tab(insights)
    with topics:
        topics_tab(insights)
    with reviews:
        reviews_tab(dataset_id, params, insights)
    with export:
        export_tab(dataset_id, params)


def overview_tab(insights):
    with st.container(border=True):
        st.markdown("**Key findings**")
        st.markdown("\n".join("- " + plain(note) for note in insights["highlights"]))
    if insights["trend"]:
        trend, unit = pd.DataFrame(insights["trend"]), insights["trend_unit"]
        left, right = st.columns(2)
        with left.container(border=True):
            st.markdown(f"**Reviews per {unit}**")
            show(volume_chart(trend, unit), "volume",
                 f"{trend['total'].sum()} reviews over {len(trend)} {unit}s, split by sentiment")
        with right.container(border=True):
            st.markdown(f"**Net sentiment per {unit}**")
            latest = trend[trend["total"] > 0].iloc[-1]
            show(net_chart(trend, unit), "net",
                 f"Net sentiment is {latest['net_sentiment']:+.0f} in the latest {unit}")
        with st.expander("Show trend data as a table"):
            st.dataframe(trend[["period", "total", *COLORS, "net_sentiment"]], hide_index=True,
                         alt=f"Review counts and net sentiment for each {unit}")
    else:
        st.info("Add a date column to your file to see trends.")
    if insights["products"]:
        products = pd.DataFrame(insights["products"][:15])
        with st.container(border=True):
            st.markdown("**Sentiment by product**")
            best = products.loc[products["net_sentiment"].idxmax(), "product"]
            show(share_chart(products, "product"), "products",
                 f"Share of positive, neutral and negative reviews; {best} does best")
            if len(insights["products"]) > 15:
                st.markdown(f"The 15 most reviewed of {len(insights['products'])} products.")


def topics_tab(insights):
    table = pd.DataFrame(insights["topics"])
    with st.container(border=True):
        st.markdown("**Sentiment by topic**")
        st.markdown("Topics are groups of similar reviews, named after their most "
                    "distinctive words. Review counts are in brackets.")
        worst = table.loc[table["negative_pct"].idxmax(), "topic"]
        show(share_chart(table, "topic"), "topics",
             f"Share of each sentiment by topic; {worst} has the most negative share")
    with st.expander("Show topic data as a table"):
        st.dataframe(table[["topic", "total", *COLORS, "net_sentiment"]], hide_index=True,
                     alt="Review counts and net sentiment for each topic")
    for column, sentiment in zip(st.columns(2), ("positive", "negative")):
        with column.container(border=True):
            st.markdown(f"**Keywords in {sentiment} reviews**")
            words = insights["keywords"][sentiment]
            if words:
                show(keyword_chart(words, sentiment), f"keywords_{sentiment}",
                     f"Most common in {sentiment} reviews: "
                     + ", ".join(w["keyword"] for w in words[:3]))
            else:
                st.markdown("None for these filters.")


def reviews_tab(dataset_id, params, insights):
    rows = pd.DataFrame(api("GET", f"/datasets/{dataset_id}/reviews", params=params)["reviews"])
    left, right = st.columns([1, 2])
    topic = left.selectbox("Topic", [None] + [t["topic"] for t in insights["topics"]],
                           format_func=lambda t: "All topics" if t is None else t)
    search = right.text_input("Search review text", icon=":material/search:")
    if topic:
        rows = rows[rows["topic"] == topic]
    if search:
        rows = rows[rows["text"].str.contains(search, case=False, regex=False)]
    st.markdown(f"{len(rows):,} reviews")
    st.dataframe(
        rows[["text", "sentiment", "score", "topic", "keywords", "date", "rating", "product"]],
        hide_index=True, height=520, alt="Reviews with their sentiment, topic and keywords",
        column_config={
            "text": st.column_config.TextColumn("Review", width="large"),
            "sentiment": "Sentiment", "topic": "Topic", "date": "Date",
            "rating": "Rating", "product": "Product",
            "score": st.column_config.NumberColumn(
                "Score", format="%.2f", help="-1 is most negative, +1 is most positive"),
            "keywords": st.column_config.ListColumn("Keywords")})


def export_tab(dataset_id, params):
    st.markdown("Both files use the date, product and sentiment filters selected above.")
    base, stem = f"/datasets/{dataset_id}", f"feedback_{dataset_id}"
    pdf, csv = st.columns(2)
    with pdf.container(border=True):
        st.markdown("**PDF report**")
        st.markdown("A shareable summary with findings, breakdowns and example reviews.")
        st.download_button("Download PDF report",
                           api("GET", f"{base}/report.pdf", raw=True, params=params),
                           f"{stem}_report.pdf", "application/pdf", type="primary",
                           icon=":material/picture_as_pdf:")
    with csv.container(border=True):
        st.markdown("**Analyzed reviews**")
        st.markdown("Every review with its sentiment, score, topic and keywords.")
        st.download_button("Download CSV",
                           api("GET", f"{base}/export.csv", raw=True, params=params),
                           f"{stem}_analysis.csv", "text/csv", icon=":material/table:")


# --- Single review -------------------------------------------------------
def quick_screen():
    st.title("Analyze a single review", anchor=False)
    with st.form("quick"):
        text = st.text_area("Review text", height=120, max_chars=5000,
                            placeholder="Paste a customer review")
        submitted = st.form_submit_button("Analyze", type="primary",
                                          icon=":material/auto_awesome:")
    if not submitted:
        return
    if not text.strip():
        st.warning("Enter some text first.")
        return
    with st.spinner("Analyzing"):
        response = api("POST", "/analyze", json={"texts": [text]})
    result = response["results"][0]
    with st.grid(4):
        st.metric("Sentiment", result["sentiment"].capitalize(), border=True)
        st.metric("Confidence", f"{result['confidence']:.0%}", border=True)
        st.metric("Score", f"{result['score']:+.2f}", help="From -1 to +1", border=True)
        st.metric("Tokens used", f"{response['tokens_used']:,}", border=True)
    with st.container(border=True):
        st.markdown("**Keywords:** " + (plain(", ".join(result["keywords"])) or "none found"))
