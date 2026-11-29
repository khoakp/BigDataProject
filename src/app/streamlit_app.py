"""MovieGraph v2: demo-first Streamlit entrypoint."""
from __future__ import annotations

import streamlit as st

from src.app.navigation import DEFAULTS, PAGES, switch_mode
from src.app.pages import render_page
from src.app.research_data import load_research
from src.app.theme import app_css


def _mode_changed() -> None:
    switch_mode(st.session_state, st.session_state["mg_mode"])


def main() -> None:
    st.set_page_config(page_title="MovieGraph — Dynamic Recommendation System",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(app_css(), unsafe_allow_html=True)
    st.session_state.setdefault("mg_mode", "Research Mode")
    st.session_state.setdefault("mg_active_mode", None)
    switch_mode(st.session_state, st.session_state["mg_mode"])
    with st.sidebar:
        st.header("MovieGraph")
        st.caption("Gợi ý phim trên đồ thị tương tác")
        st.radio("Chế độ", list(DEFAULTS), key="mg_mode",
                 on_change=_mode_changed, horizontal=True)
        st.caption("Điều hướng · " + st.session_state["mg_mode"])
        for page in PAGES:
            if st.button(page, key=f"mg_nav_{page}", use_container_width=True,
                         type="primary" if st.session_state["mg_page"] == page else "secondary"):
                st.session_state["mg_page"] = page
                st.rerun()
        st.caption("User và feedback được giữ khi đổi trang hoặc chế độ.")
    try:
        research = load_research()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Không đọc được GOAL 04 aggregate đã khóa: {exc}")
        st.stop()
    render_page(st.session_state["mg_page"], research)


if __name__ == "__main__":
    main()
