"""MovieGraph semantic tokens shared by charts and app-owned HTML."""
from __future__ import annotations

import altair as alt


TOKENS = {
    "background": "#14171B",
    "surface": "#1D2228",
    "border": "#343B44",
    "foreground": "#F0F1F3",
    "secondary": "#B3BBC5",
    "primary": "#818CF8",
    "S0": "#A3ABB7",
    "S1": "#55B99E",
    "S2": "#7FA8DD",
    "locked": "#737C88",
    "sandbox": "#D9AA57",
    "historical_edge": "#7D8794",
    "new_edge": "#D98BE0",
    "error": "#F28B82",
}
STRATEGIES = ("S0", "S1", "S2")
STRATEGY_NAMES = {
    "S0": "S0 · Mô hình cũ",
    "S1": "S1 · Lan truyền lại",
    "S2": "S2 · Phổ biến",
}


def app_css() -> str:
    # Only app-owned classes and semantic HTML tags; no Streamlit internal selectors.
    return f"""
    <style>
      :root {{ color-scheme: dark; }}
      .mg-question {{ color: {TOKENS['secondary']}; font-size: 14px; margin: -8px 0 24px; }}
      .mg-source {{ color: {TOKENS['secondary']}; font-size: 12px; margin: 8px 0 20px; }}
      .mg-panel {{ border: 1px solid {TOKENS['locked']}; border-radius: 6px;
        padding: 12px 16px; margin: 12px 0; color: {TOKENS['foreground']}; }}
      .mg-panel.sandbox {{ border-color: {TOKENS['sandbox']}; }}
      .mg-panel strong {{ font-size: 14px; }}
      .mg-panel p {{ margin: 4px 0 0; color: {TOKENS['secondary']}; font-size: 12px; }}
      .mg-numeric {{ font-variant-numeric: tabular-nums; }}
      .mg-muted {{ color: {TOKENS['secondary']}; }}
      .mg-flow {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; }}
      .mg-step {{ background: {TOKENS['surface']}; border: 1px solid {TOKENS['border']};
        border-radius: 6px; padding: 12px; min-height: 86px; font-size: 14px; }}
      .mg-step b {{ display: block; color: {TOKENS['secondary']}; margin-bottom: 8px; }}
      .mg-timeline {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }}
      @media (max-width: 900px) {{ .mg-flow, .mg-timeline {{ grid-template-columns: 1fr 1fr; }} }}
    </style>"""


def chart(chart: alt.Chart) -> alt.Chart:
    """Apply one accessible chart language to every Altair panel."""
    return (chart.configure_view(stroke=None, fill=TOKENS["surface"])
            .configure(background=TOKENS["surface"])
            .configure_axis(labelColor=TOKENS["foreground"],
                            titleColor=TOKENS["foreground"],
                            gridColor=TOKENS["border"],
                            domainColor=TOKENS["secondary"],
                            tickColor=TOKENS["secondary"],
                            labelFont="sans-serif", titleFont="sans-serif",
                            labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=TOKENS["foreground"],
                              titleColor=TOKENS["foreground"],
                              labelFont="sans-serif", titleFont="sans-serif",
                              labelFontSize=12, titleFontSize=12)
            .configure_title(color=TOKENS["foreground"], font="sans-serif",
                             fontSize=14))


def strategy_color() -> alt.Scale:
    return alt.Scale(domain=list(STRATEGIES),
                     range=[TOKENS[name] for name in STRATEGIES])
