"""Streamlit dashboard. Talks to the Flask API only, never to the database."""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import views  # noqa: E402
from client import ApiFailure, api  # noqa: E402

st.set_page_config(page_title="Customer Feedback Analytics", page_icon=":material/forum:",
                   layout="wide", initial_sidebar_state="expanded")


def sign_out():
    try:
        api("POST", "/auth/logout")
    except ApiFailure:
        pass  # sign out locally even if the API is down
    st.session_state.clear()


def signed_in_app():
    dashboard = st.Page(views.dashboard_screen, title="Dashboard", icon=":material/dashboard:",
                        default=True)
    upload = st.Page(views.upload_screen, title="Upload", icon=":material/upload:",
                     url_path="upload")
    single = st.Page(views.quick_screen, title="Single review", icon=":material/rate_review:",
                     url_path="single-review")
    page = st.navigation([dashboard, upload, single])
    # Screens ask for another page through these flags.
    for flag, target in (("open_dashboard", dashboard), ("open_upload", upload)):
        if st.session_state.pop(flag, False):
            st.switch_page(target)

    user = st.session_state.user
    with st.sidebar:
        usage_slot = st.container(key="token_usage").empty()
        st.markdown(f"**{views.plain(user['company'])}**")
        st.text(user["email"])
        st.button("Sign out", icon=":material/logout:", on_click=sign_out, width="stretch")
    try:
        views.token_bar(usage_slot)
        page.run()
        if page == single:
            views.token_bar(usage_slot)  # the screen may have just used some
    except ApiFailure as exc:
        st.error(str(exc))


if "token" in st.session_state:
    signed_in_app()
else:
    st.navigation([st.Page(views.auth_screen, title="Sign in")], position="hidden").run()
