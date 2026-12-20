"""Calls to the Flask API on behalf of the signed-in user."""
import requests
import streamlit as st

from feedback_analytics.config import API_URL


class ApiFailure(Exception):
    """The request failed; the message is safe to show to the user."""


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
