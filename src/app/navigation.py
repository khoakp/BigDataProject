"""Stable five-page navigation shared by both MovieGraph modes."""

PAGES = ("Overview", "Recommendations", "Graph Explorer",
         "Model Refresh", "Research Lab")
DEFAULTS = {"Research Mode": "Overview", "User Mode": "Recommendations"}


def initial_page(mode: str) -> str:
    if mode not in DEFAULTS:
        raise ValueError("Unknown mode")
    return DEFAULTS[mode]


def switch_mode(state: dict, mode: str) -> None:
    if mode not in DEFAULTS:
        raise ValueError("Unknown mode")
    if state.get("mg_active_mode") != mode:
        state["mg_active_mode"] = mode
        state["mg_page"] = DEFAULTS[mode]
