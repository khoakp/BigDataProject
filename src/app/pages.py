"""Five native Streamlit pages backed by accepted summaries and a private sandbox."""
from __future__ import annotations

import html
import json
import os
import re
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch

from src.app.goal04_live import BOUNDARY, MOVIES, ROOT, Goal04Assets, Sandbox, available
from src.app.rank_compare import compare, compare_three
from src.app.research_data import load_research, rq1_grid
from src.app.theme import STRATEGIES, STRATEGY_NAMES, TOKENS, chart, strategy_color


QUESTIONS = {
    "Overview": "Hệ thống xử lý dữ liệu và trả lời những câu hỏi nghiên cứu nào?",
    "Recommendations": "Ba chiến lược gợi ý khác nhau thế nào cho cùng người dùng?",
    "Graph Explorer": "Tương tác mới làm thay đổi đồ thị ra sao?",
    "Model Refresh": "Đồ thị mới có làm thay đổi gợi ý khi C0 giữ nguyên?",
    "Research Lab": "Kết quả thực nghiệm cho thấy đánh đổi nào giữa chi phí và chất lượng?",
}
ASSET_ROOT = Path(os.environ.get("GOAL05_ASSET_ROOT", ROOT))
MOVIE_SOURCE = Path(os.environ.get("MOVIELENS_MOVIES_CSV", MOVIES))


@st.cache_resource(show_spinner="Đang xác minh C0, P0, S1 và snapshot gốc…")
def _cached_assets(root: str, movies: str, versions: tuple[int, ...]) -> Goal04Assets:
    return Goal04Assets(Path(root), Path(movies))


def assets_or_message() -> Goal04Assets | None:
    ok, missing = available(ASSET_ROOT, MOVIE_SOURCE)
    if not ok:
        st.warning("Inference GOAL 04 chưa khả dụng: thiếu " + ", ".join(missing) +
                   ". Xem docs/current/artifact-recovery.md để khôi phục đúng phiên private.")
        return None
    files = (ASSET_ROOT / "results/goal04_e/meta/final-lock.json",
             ASSET_ROOT / "data/processed/goal04_d4_v5_review/goal04_d4/snapshot/manifest.json",
             ASSET_ROOT / "data/processed/goal04_d4_v5_review/goal04_d4/p0/manifest.json",
             ASSET_ROOT / "data/processed/goal04_d4_v5_review/goal04_d4/s1/manifest.json",
             MOVIE_SOURCE)
    try:
        return _cached_assets(str(ASSET_ROOT), str(MOVIE_SOURCE),
                              tuple(p.stat().st_mtime_ns for p in files))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        st.error("Không thể xác minh hiện vật GOAL 04: " +
                 html.escape(str(exc)) + ". Xem docs/current/artifact-recovery.md.")
        return None


def sandbox_for(assets: Goal04Assets) -> Sandbox:
    sandbox = st.session_state.get("mg_sandbox")
    if sandbox is None or sandbox.base_snapshot_sha != assets.snapshot_sha:
        sandbox = Sandbox(assets.snapshot_sha)
        st.session_state["mg_sandbox"] = sandbox
    return sandbox


def panel(kind: str, detail: str) -> None:
    title = "Kết quả đã khóa" if kind == "locked" else "Sandbox — không chính thức"
    cls = "mg-panel" if kind == "locked" else "mg-panel sandbox"
    st.markdown(f'<div class="{cls}"><strong>{title}</strong><p>{html.escape(detail)}</p></div>',
                unsafe_allow_html=True)


def title(page: str) -> None:
    st.title(page)
    st.markdown(f'<p class="mg-question">{QUESTIONS[page]}</p>',
                unsafe_allow_html=True)


def source(path: str, interpretation: str) -> None:
    st.caption(f"Nguồn: {path}")
    st.write(interpretation)


def movie_info(assets: Goal04Assets, movie: int) -> tuple[str, str, str]:
    name, genres = assets.movie_info.get(movie, (None, None))
    name = name or f"Movie ID {movie}"
    year = re.search(r"\((\d{4})\)$", name)
    return name, year.group(1) if year else "—", (
        genres if genres and genres != "(no genres listed)" else "Chưa phân loại")


def overview(research: dict) -> None:
    title("Overview")
    st.write("**Cập nhật đồ thị tương tác để làm mới gợi ý phim, giữ nguyên mô hình LightGCN.**")
    st.caption("MovieGraph v2 · GOAL04_COMPLETE · demo tách khỏi nghiên cứu đã khóa")
    cohort = json.loads((ROOT / "results/model_cohort_v2_manifest.json").read_text(
        encoding="utf-8"))
    selected = next(r for r in cohort["cohorts"] if r["edge_budget"] == 5_000_000)
    profile = json.loads((ROOT / "results/temporal_profile_v2/manifest.json").read_text(
        encoding="utf-8"))
    st.subheader("Quy mô đã xác minh")
    for col, number, label in zip(st.columns(3),
                                  (profile["rows"], selected["users"], selected["movies"]),
                                  ("rating events nguồn", "user fixed cohort", "phim fixed catalog")):
        with col.container(border=True):
            st.markdown(f"### {number:,}")
            st.caption(label)
    st.caption(f"G0 trước 2020 có {selected['positive_edges']:,} cạnh positive trong fixed cohort; "
               "32 triệu rating nguồn không phải 32 triệu cạnh mô hình. "
               "Nguồn: results/temporal_profile_v2/manifest.json; "
               "results/model_cohort_v2_manifest.json.")
    if st.button("Bắt đầu demo → Recommendations", type="primary"):
        st.session_state["mg_page"] = "Recommendations"
        st.rerun()
    st.subheader("Từ rating đến gợi ý")
    steps = ("Canonical events", "Full / Incremental graph", "Normalized snapshot",
             "C0 cố định + propagation", "Xếp hạng Top-20")
    st.markdown('<div class="mg-flow">' + ''.join(
        f'<div class="mg-step"><b>{i:02d} →</b>{html.escape(step)}</div>'
        for i, step in enumerate(steps, 1)) + '</div>', unsafe_allow_html=True)
    st.caption("Nhánh S0 dùng P0/G0 cũ; S1 lan truyền C0 trên graph mới; "
               "S2 đếm user positive. Cả ba dùng cùng catalog và mask trước boundary.")
    st.subheader("Dòng thời gian nghiên cứu · không phải sandbox")
    timeline = (("Trước 2020", "G0 và huấn luyện C0"),
                ("2020", "Validation, chọn step 1500"),
                ("2021–22", "Development, 24 tháng"),
                ("01–09/2023", "Holdout, 9 tháng"))
    st.markdown('<div class="mg-timeline">' + ''.join(
        f'<div class="mg-step"><b>{html.escape(period)}</b>{html.escape(purpose)}</div>'
        for period, purpose in timeline) + '</div>', unsafe_allow_html=True)
    st.caption("10/2023 chỉ là tháng partial, ngoài metric chính. "
               "Nguồn: docs/current/experiment-protocol.md.")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**RQ1 · Cập nhật graph**")
        st.write("Full nhanh hơn ở core ≤1M; Incremental thắng 5/5 tại run 2M/1k riêng. "
                 "Không suy ra crossover chính xác ở 32M.")
    with c2:
        st.write("**RQ2 · Làm mới gợi ý**")
        st.write("S1−S0 dương nhỏ trên macro holdout; S2 cạnh tranh. "
                 "Kết quả có điều kiện trên một C0/seed và fixed cohort.")
    ok, missing = available(ASSET_ROOT, MOVIE_SOURCE)
    with st.expander("Nguồn, phạm vi và khả dụng hiện vật"):
        panel("locked", "GOAL04_COMPLETE; development và final holdout đã được Owner nghiệm thu.")
        st.write("Summary đã khóa: sẵn sàng. " +
                 ("Demo C0/P0/S1: sẵn sàng." if ok else "Demo thiếu: " + ", ".join(missing)))
        st.caption("Khôi phục: docs/current/artifact-recovery.md. "
                   "Private tensors và per-user records không nằm trong Git.")


def comparison(ranks: dict, assets: Goal04Assets) -> None:
    if set(ranks) != set(STRATEGIES):
        st.info("User mới chỉ có S2 Popularity; không có embedding C0 cho user này.")
        return
    rows = compare_three(ranks)
    st.subheader("Top 5 theo từng chiến lược")
    for col, strategy in zip(st.columns(3), STRATEGIES):
        with col:
            st.markdown(f"**{STRATEGY_NAMES[strategy]}**")
            for rank, (movie, _) in enumerate(ranks[strategy][:5], 1):
                st.write(f"{rank}. {assets.movie_label(movie)}")
    st.caption("Danh sách lấy từ Top-20 đầy đủ; S0/S1 là dot product thô, "
               "S2 là số user positive. Cùng user, catalog và observed mask.")
    def status(old: int | None, new: int | None) -> str:
        if old is not None and new is not None:
            return "Chung"
        return "Mới" if new is not None else "Rời" if old is not None else "—"
    st.caption("Tham chiếu S0, cùng user/catalog/mask tại 01/01/2021 UTC. "
               "Δ hạng = hạng S0 − hạng chiến lược; dương là lên. "
               "Ngoài Top-20 hiện là —.")
    df = pd.DataFrame([{
        "Phim": movie_info(assets, r["movie_raw_id"])[0],
        "S0": r["S0_rank"], "S1": r["S1_rank"], "S2": r["S2_rank"],
        "Δ S1": r["delta_S1_vs_S0"],
        "Δ S2": r["delta_S2_vs_S0"],
    } for r in rows]).set_index("Phim").astype(
        {"S0": "Int64", "S1": "Int64", "S2": "Int64",
         "Δ S1": "Int64", "Δ S2": "Int64"})
    changed = [r for r in rows if any(
        status(r["S0_rank"], r[f"{strategy}_rank"]) != "Chung"
        for strategy in ("S1", "S2"))]
    with st.expander("Xem số liệu chi tiết · Top-20, phim mới/rời và điểm thô"):
        st.table(df.style.format(na_rep="—"))
        st.dataframe(pd.DataFrame([{
            "ID": r["movie_raw_id"], "Phim": assets.movie_label(r["movie_raw_id"]),
            "S1 so S0": status(r["S0_rank"], r["S1_rank"]),
            "S2 so S0": status(r["S0_rank"], r["S2_rank"]),
        } for r in changed]), hide_index=True, width="stretch")
        scores = pd.DataFrame([{
            "ID": r["movie_raw_id"], "Phim": assets.movie_label(r["movie_raw_id"]),
            "S0 · dot product": r["S0_score"],
            "S1 · dot product": r["S1_score"], "S2 · số user": r["S2_score"],
        } for r in rows])
        st.dataframe(scores, hide_index=True, width="stretch",
            column_config={
                "S0 · dot product": st.column_config.NumberColumn(format="%.5f"),
                "S1 · dot product": st.column_config.NumberColumn(format="%.5f"),
                "S2 · số user": st.column_config.NumberColumn(format="%.0f"),
            })
    for strategy in ("S1", "S2"):
        _, counts = compare(ranks["S0"], ranks[strategy])
        st.caption(f"{strategy} so S0: {counts['shared']} chung, "
                   f"{counts['added']} mới, {counts['removed']} rời Top-20.")


def recommendations() -> None:
    title("Recommendations")
    assets = assets_or_message()
    if assets is None:
        return
    sandbox = sandbox_for(assets)
    panel("locked", "C0 step 1500 · P0/G0 và S1 đầu 01/2021 đã xác minh; "
          "40.666 phim, Top-20 đầy đủ.")
    if sandbox.events:
        panel("sandbox", f"{len(sandbox.events)} rating trong phiên; "
              f"{len(sandbox.positive)} cạnh positive mới. "
              + ("S1 đã refresh trên graph sandbox. " if sandbox.refreshed is not None
                 else "S1 chưa refresh sau feedback. ")
              + "Không vào dữ liệu nghiên cứu.")
    select_col, cold_col = st.columns([3, 2])
    with cold_col:
        cold = st.toggle("Người dùng mới · chỉ S2", key="mg_cold")
    if cold:
        with select_col:
            user = int(st.number_input("Raw user ID mới", min_value=1,
                                       value=300_000, step=1, key="mg_cold_id"))
        if user in assets.users:
            st.warning("ID này thuộc fixed cohort; tắt chế độ user mới để xem S0/S1/S2.")
            return
        st.info("User mới chỉ xem S2 Popularity; không có embedding C0 cá nhân hóa.")
    else:
        default = st.session_state.get("mg_user", min(assets.users))
        users = sorted(assets.users)
        if default not in assets.users:
            default = users[0]
        with select_col:
            user = st.selectbox("Chọn user trong fixed cohort", users,
                                index=users.index(default), key="mg_user_select")
        st.session_state["mg_user"] = user
    st.caption("Boundary demo: 01/01/2021 UTC, D4 v5. Điểm LightGCN là dot product "
               "thô, không phải xác suất hoặc rating dự đoán.")
    ranks = assets.ranks(user, sandbox)
    if user in assets.users and sandbox.positive and sandbox.refreshed is None:
        st.warning("S1 đang dùng cache trước feedback; mở Model Refresh để làm mới. "
                   "S0 chỉ đổi observed mask, S2 đổi count.")
    if sandbox.events:
        event = sandbox.events[-1]
        st.info(f"Rating {event['rating']:.1f} cho {assets.movie_label(event['movie'])}: "
                + ("đã thêm 1 cạnh positive." if event["edge_added"] else
                   "không thêm cạnh positive (rating thấp hoặc pair đã có)."))
        if st.button("Xem thay đổi / Làm mới gợi ý →", type="primary"):
            st.session_state["mg_page"] = "Model Refresh"
            st.rerun()
    default_view = "Danh sách phim" if st.session_state.get("mg_mode") == "User Mode" else "So sánh S0/S1/S2"
    if (st.session_state.get("mg_view_mode") != st.session_state.get("mg_mode") or
            "mg_rank_view" not in st.session_state):
        st.session_state["mg_rank_view"] = default_view
        st.session_state["mg_view_mode"] = st.session_state.get("mg_mode")
    view = st.radio("Góc nhìn", ("Danh sách phim", "So sánh S0/S1/S2"),
                    horizontal=True, key="mg_rank_view")
    if view == "So sánh S0/S1/S2":
        comparison(ranks, assets)
    else:
        options = [s for s in STRATEGIES if s in ranks]
        if ("mg_strategy" not in st.session_state or
                st.session_state.get("mg_strategy_mode") != st.session_state.get("mg_mode") or
                st.session_state.get("mg_cold_active") != cold):
            st.session_state["mg_strategy"] = "S1" if "S1" in ranks else "S2"
            st.session_state["mg_strategy_mode"] = st.session_state.get("mg_mode")
            st.session_state["mg_cold_active"] = cold
        strategy = st.radio("Chiến lược", options, key="mg_strategy", horizontal=True)
        st.subheader("Phim gợi ý cho user này")
        for start in (0, 2):
            for offset, col in enumerate(st.columns(2)):
                movie, _ = ranks[strategy][start + offset]
                name, year, genres = movie_info(assets, movie)
                with col.container(border=True):
                    st.write(f"**{start + offset + 1:02d} · {name}**")
                    st.caption(f"{year} · {genres} · ID {movie}")
                    if not cold and movie not in assets.seen(user):
                        if st.button("Đánh giá phim này", key=f"mg_rate_{movie}"):
                            st.session_state["mg_movie"] = movie
                            st.session_state["mg_feedback_query"] = ""
                            st.rerun()
        with st.expander("Xem đủ Top-20 và điểm thô"):
            st.dataframe(pd.DataFrame([{
                "Hạng": i, "ID": movie, "Phim": movie_info(assets, movie)[0],
                "Năm": movie_info(assets, movie)[1],
                "Thể loại": movie_info(assets, movie)[2], "Điểm thô": score,
            } for i, (movie, score) in enumerate(ranks[strategy], 1)]),
                hide_index=True, width="stretch",
                column_config={"Điểm thô": st.column_config.NumberColumn(format="%.5f")})
    if not cold:
        feedback_form(assets, sandbox, user, show_reset=False)
    st.subheader("Tìm phim và lịch sử")
    query = st.text_input("Tìm tên hoặc Movie ID trong fixed catalog", key="mg_movie_search")
    genre = st.selectbox("Lọc thể loại", ("Tất cả", "Action", "Comedy", "Drama",
                                        "Horror", "Romance", "Sci-Fi"), key="mg_genre")
    if query or genre != "Tất cả":
        matches = []
        for movie in sorted(assets.movies):
            name, year, genres = movie_info(assets, movie)
            if (query.lower() in name.lower() or query == str(movie)) and (
                    genre == "Tất cả" or genre in genres.split("|")):
                matches.append({"ID": movie, "Phim": name, "Năm": year,
                                "Thể loại": genres})
                if len(matches) == 50:
                    break
        st.dataframe(matches, hide_index=True, width="stretch")
        st.caption("Tối đa 50 kết quả đầu theo Movie ID; đúng catalog 40.666 phim.")
    choices = ([row["ID"] for row in matches] if query or genre != "Tất cả" else
               sorted({movie for rows in ranks.values() for movie, _ in rows}))
    if choices:
        chosen = st.selectbox("Chi tiết phim" + (" tìm thấy" if query or genre != "Tất cả"
                                                else " trong Top-20"), choices,
                              format_func=lambda m: assets.movie_label(m),
                              key="mg_detail_movie")
        name, year, genres = movie_info(assets, chosen)
        st.write(f"{name} · {year} · {genres} · Movie ID {chosen}")
    with st.expander("Positive history trước boundary và feedback sandbox"):
        seen = sorted(assets.seen(user))
        st.write(f"{len(seen)} phim positive quan sát trước 01/01/2021; "
                 "rating thấp không nằm trong mask.")
        st.dataframe(pd.DataFrame([{"Movie ID": m, "Phim": assets.movie_label(m)}
                                   for m in seen[:100]]), hide_index=True,
                     width="stretch")
        if len(seen) > 100:
            st.caption("Hiển thị 100 phim đầu theo ID.")
        if sandbox.events:
            st.dataframe(pd.DataFrame([e for e in sandbox.events
                                       if e["user"] == user]), hide_index=True,
                         width="stretch")
    st.caption("Nguồn: D4 v5 P0/S1/snapshot và ml-32m/movies.csv (private); "
               "sandbox không phải kết quả GOAL 04.")


def graph_chart(edges: list[dict], assets: Goal04Assets, user: int,
                target: int | None = None):
    movies = sorted({edge["movie"] for edge in edges} | ({target} if target else set()))
    if not movies:
        return None
    positions = {movie: i for i, movie in enumerate(movies)}
    middle = (len(movies) - 1) / 2
    lines = []
    nodes = [{"x": 0, "y": middle, "label": f"U {user}",
              "kind": "User", "title": f"User {user}"}]
    for i, movie in enumerate(movies):
        label = assets.movie_label(movie)
        nodes.append({"x": 1, "y": i, "label": f"M {movie} · {label[:16]}",
                      "kind": "Movie", "title": assets.movie_label(movie)})
    for i, edge in enumerate(edges):
        status = "Cạnh mới" if edge["new"] else "Cạnh lịch sử"
        for x, y in ((0, middle), (1, positions[edge["movie"]])):
            lines.append({"edge": i, "x": x, "y": y, "status": status})
    x = alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-0.15, 1.9]))
    y = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-1, len(movies)]))
    line = alt.Chart(pd.DataFrame(lines or [{"edge": -1, "x": 0, "y": 0,
                                           "status": "Cạnh lịch sử"}])).mark_line().encode(
        x=x, y=y, detail="edge:N", order="x:Q",
        color=alt.Color("status:N", scale=alt.Scale(
            domain=["Cạnh lịch sử", "Cạnh mới"],
            range=[TOKENS["historical_edge"], TOKENS["new_edge"]]),
            legend=alt.Legend(title="Cạnh", orient="bottom")),
        strokeWidth=alt.StrokeWidth("status:N", scale=alt.Scale(
            domain=["Cạnh lịch sử", "Cạnh mới"], range=[1, 3]), legend=None))
    points = alt.Chart(pd.DataFrame(nodes)).mark_point(
        filled=True, size=95, color=TOKENS["foreground"]).encode(
        x=x, y=y,
        shape=alt.Shape("kind:N", scale=alt.Scale(
            domain=["User", "Movie"], range=["circle", "square"]),
            legend=alt.Legend(title="Node", orient="bottom")),
        tooltip=["kind:N", "label:N", "title:N"])
    labels = alt.Chart(pd.DataFrame(nodes)).mark_text(
        align="left", dx=7, fontSize=12, color=TOKENS["foreground"]).encode(
        x=x, y=y, text="label:N")
    return chart((line + points + labels).properties(height=370))


def feedback_form(assets: Goal04Assets, sandbox: Sandbox, user: int,
                  show_reset: bool = True) -> None:
    if user not in assets.users:
        st.info("User ngoài fixed cohort chỉ có S2 fallback; feedback graph bị tắt "
                "vì không có embedding/mapping cho node mới.")
        return
    st.subheader("Ghi rating vào sandbox")
    st.caption("Timestamp sandbox tự tăng từ boundary 01/01/2021 UTC. "
               "Rating 4,0 trở lên tạo cạnh positive mới nếu pair chưa có; "
               "rating thấp vẫn được lưu nhưng không mask phim.")
    query = st.text_input("Tìm phim theo tên hoặc Movie ID", key="mg_feedback_query")
    seen = assets.seen(user)
    options = [m for m in sorted(assets.movies)
               if m not in seen and (not query or
                   query.lower() in assets.movie_label(m).lower() or
                   query == str(m))][:100]
    selected = st.session_state.get("mg_movie")
    if selected in assets.movies and selected not in seen and selected not in options:
        options.insert(0, selected)
    if not options:
        st.info("Không tìm thấy phim chưa positive trong fixed catalog.")
        return
    with st.form("mg_feedback_form"):
        movie = st.selectbox("Phim chưa positive", options,
                             index=options.index(selected) if selected in options else 0,
                             format_func=lambda m: f"{assets.movie_label(m)} · ID {m}")
        rating = st.slider("Rating", 0.5, 5.0, 4.0, 0.5)
        submitted = st.form_submit_button("Ghi rating", type="primary")
    if submitted:
        signature = (sandbox.session_id, user, movie, rating)
        previous = st.session_state.get("mg_last_submit")
        duplicate = previous is not None and previous["signature"] == signature
        token = previous["request_id"] if duplicate else str(uuid.uuid4())
        timestamp = previous["timestamp"] if duplicate else BOUNDARY + len(sandbox.events) + 1
        try:
            event = sandbox.record(token, user, movie, rating, timestamp,
                                   boundary=BOUNDARY, users=set(assets.users),
                                   movies=set(assets.movies), base_seen=set(seen))
        except (OSError, ValueError) as exc:
            st.error(f"Không ghi được rating sandbox: {exc}")
        else:
            if duplicate:
                st.info("Rating này đã ghi; không thêm event khi gửi lại.")
            else:
                st.session_state["mg_last_submit"] = {
                    "signature": signature, "request_id": token, "timestamp": timestamp}
                st.session_state["mg_movie"] = movie
                st.session_state["mg_last_event"] = event
                st.rerun()
    if show_reset:
        reset_control(assets, sandbox)


def reset_control(assets: Goal04Assets, sandbox: Sandbox) -> None:
    with st.expander("Reset sandbox phiên này"):
        st.caption("Chỉ xóa rating và refresh demo của phiên hiện tại; C0/P0/S1 và "
                   "kết quả nghiên cứu đã khóa không đổi.")
        if st.checkbox("Tôi muốn xóa feedback demo của phiên này",
                       key=f"mg_reset_confirm_{sandbox.session_id}"):
            if st.button("Xóa sandbox phiên này"):
                sandbox.reset()
                st.session_state["mg_sandbox"] = Sandbox(assets.snapshot_sha)
                st.session_state.pop("mg_last_event", None)
                st.session_state.pop("mg_last_submit", None)
                st.rerun()


def graph_explorer() -> None:
    title("Graph Explorer")
    assets = assets_or_message()
    if assets is None:
        return
    sandbox = sandbox_for(assets)
    user = int(st.session_state.get("mg_user", min(assets.users)))
    if user not in assets.users:
        st.info("Chọn một user thuộc fixed cohort ở Recommendations.")
        return
    st.caption("Projection D4 v5 · 01/01/2021 UTC · graph lịch sử đã xác minh. "
               "Đồ thị dưới đây chỉ là một phần nhỏ của 90.253 node.")
    additions = sum(u == user for u, _ in sandbox.positive)
    chosen = int(st.session_state.get("mg_movie", next(iter(assets.movies))))
    display_after = st.toggle("Hiện graph sau feedback", value=True, key="mg_graph_after")
    if chosen in assets.movies:
        before_user, before_movie = assets.degree(user, chosen)
        delta_movie = sum(movie == chosen for _, movie in sandbox.positive)
        left, right = st.columns(2)
        left.write(f"**User {user} · tổng degree {before_user} → {before_user + additions}**")
        right.write(f"**{assets.movie_label(chosen)} · degree {before_movie} → {before_movie + delta_movie}**")
    edges = assets.neighborhood(user, 7)
    existing = {e["movie"] for e in edges}
    if display_after:
        for u, movie in sorted(sandbox.positive):
            if u == user and movie == chosen and movie not in existing:
                edges.append({"user": user, "movie": movie, "new": True})
    plot = graph_chart(edges, assets, user, chosen)
    if plot is not None:
        st.altair_chart(plot, width="stretch")
        source("D4 v5 snapshot/edges.parquet; sandbox event files",
               f"Hiển thị {len({e['movie'] for e in edges})} phim lân cận trong "
               f"{len(assets.seen(user)) + (additions if display_after else 0)} cạnh thực của user. "
               "Cạnh mới màu orchid và dày hơn; vị trí node cố định trước/sau.")
    else:
        st.info("User này chưa có cạnh trong phần graph được hiển thị.")
    if sandbox.positive:
        if st.button("Tiếp tục → Làm mới gợi ý", type="primary"):
            st.session_state["mg_page"] = "Model Refresh"
            st.rerun()
    feedback_form(assets, sandbox, user)
    if sandbox.events:
        last = st.session_state.get("mg_last_event")
        if last:
            st.write("Đã thêm một cạnh mới." if last["edge_added"] else
                     "Không thêm cạnh: rating thấp hoặc pair đã positive.")
        with st.expander("Lịch sử feedback phiên này"):
            st.dataframe(pd.DataFrame(sandbox.events), hide_index=True, width="stretch")


def model_refresh() -> None:
    title("Model Refresh")
    assets = assets_or_message()
    if assets is None:
        return
    sandbox = sandbox_for(assets)
    user = int(st.session_state.get("mg_user", min(assets.users)))
    if user not in assets.users:
        st.info("Chọn một user thuộc fixed cohort ở Recommendations.")
        return
    st.caption("Demo trên snapshot D4 v5 · C0 step 1500 giữ nguyên · 0 optimizer update.")
    selected = st.session_state.get("mg_movie") in assets.movies
    steps = (("1. Chọn phim", selected), ("2. Ghi rating", bool(sandbox.events)),
             ("3. Graph +cạnh", bool(sandbox.positive)),
             ("4. S1 refresh", sandbox.refreshed is not None))
    for col, (label, done) in zip(st.columns(4), steps):
        col.write(("✓ " if done else "○ ") + label)
    if not sandbox.positive:
        st.info("Chọn phim chưa positive và ghi rating từ 4,0 để thêm cạnh. "
                "Rating thấp được lưu nhưng không cần refresh.")
    if sandbox.events:
        with st.expander("Ghi thêm rating"):
            feedback_form(assets, sandbox, user, show_reset=False)
    else:
        feedback_form(assets, sandbox, user, show_reset=False)
    additions = sum(u == user for u, _ in sandbox.positive)
    if sandbox.events:
        latest = sandbox.events[-1]
        st.write(f"**Graph sandbox:** {len(sandbox.events)} rating; +{additions} cạnh của user {user}. "
                 f"Rating gần nhất {latest['rating']:.1f}: "
                 + ("thêm cạnh positive." if latest["edge_added"] else "không thêm cạnh."))
        st.caption("P0 của S0 vẫn bất biến; S1 chỉ đổi sau khi nhấn refresh. "
                   "S2 đếm lại positive history.")
    if sandbox.positive and sandbox.refreshed is None:
        device = st.selectbox("Thiết bị local cho demo", ("cpu", "cuda:0")
                              if torch.cuda.is_available() else ("cpu",),
                              key="mg_refresh_device")
        if st.button("Làm mới gợi ý (S1)", type="primary"):
            try:
                with st.spinner("Đang chuẩn hóa graph và lan truyền C0 bất biến…"):
                    assets.refresh(sandbox, device=device)
            except (OSError, ValueError, RuntimeError, MemoryError) as exc:
                st.error(f"Refresh sandbox chưa hoàn tất: {exc}")
            else:
                st.rerun()
    if sandbox.refresh_evidence:
        evidence = sandbox.refresh_evidence
        st.success(f"S1 đã làm mới trên graph sandbox · propagation {evidence['propagation_s']:.2f} s "
                   f"trên {evidence['device']} · 0 optimizer update.")
        st.caption(f"Setup {evidence['setup_s']:.2f} s; wall {evidence['wall_s']:.2f} s "
                   "(demo local, không phải benchmark Kaggle). C0 hash trước/sau bằng nhau.")
    before = assets.ranks(user, sandbox, before=True)
    after = assets.ranks(user, sandbox)
    if sandbox.events:
        rows, counts = compare(before["S1"], after["S1"])
        st.subheader("Trước / sau feedback · S1")
        left, right = st.columns(2)
        for col, heading, ranks in ((left, "Trước rating", before["S1"]),
                                    (right, "Sau rating / refresh", after["S1"])):
            col.write(f"**{heading}**")
            for rank, (movie, _) in enumerate(ranks[:5], 1):
                col.write(f"{rank}. {assets.movie_label(movie)}")
        st.write(f"Top-20: {counts['shared']} chung, {counts['added']} mới, "
                 f"{counts['removed']} rời. Danh sách không đổi vẫn hợp lệ.")
        st.caption("Trước/sau có thể khác observed mask; Δ hạng = trước − sau. "
                   "So sánh S0/S1/S2 bên dưới dùng cùng mask hiện tại.")
        with st.expander("Xem hạng trước/sau đầy đủ"):
            st.table(pd.DataFrame([{
                "Phim": assets.movie_label(row["movie_raw_id"]),
                "Trước": row["reference_rank"], "Sau": row["new_rank"],
                "Δ hạng": row["delta_rank"], "Trạng thái": row["status"],
            } for row in rows]).style.format(na_rep="—"))
    st.subheader("Cùng mask hiện tại · S0 / S1 / S2")
    comparison(after, assets)
    with st.expander("Chi tiết kỹ thuật · phiên bản và provenance"):
        panel("locked", "C0 step 1500, 64 chiều, 3 lớp; P0/G0 bất biến. "
              "S1 D4 v5 là cache lịch sử, không phải sandbox refresh.")
        st.table(pd.DataFrame([
        {"Phiên bản": "C0", "Giá trị": assets.checkpoint_sha[:16] + "…",
         "Ý nghĩa": "Tham số cố định"},
        {"Phiên bản": "Graph g1", "Giá trị": str(assets.manifest["edge_count"]),
         "Ý nghĩa": "cạnh tại 01/01/2021"},
        {"Phiên bản": "Sandbox rev", "Giá trị": f"{len(sandbox.events)} events; +{len(sandbox.positive)} cạnh",
         "Ý nghĩa": "overlay tách khỏi g1"},
        {"Phiên bản": "Canonical watermark", "Giá trị": str(assets.manifest["canonical_watermark_event_id"]),
         "Ý nghĩa": "event ID lịch sử"},
        {"Phiên bản": "Sandbox UTC", "Giá trị":
         datetime.fromtimestamp(sandbox.events[-1]["timestamp"], timezone.utc).isoformat()
         if sandbox.events else "—", "Ý nghĩa": "timestamp feedback"},
        {"Phiên bản": "Embedding p", "Giá trị":
         "demo:" + sandbox.refresh_key[:12] if sandbox.refreshed is not None
         else "S1 D4 v5", "Ý nghĩa": "S1 mới sau nút refresh"},
    ]).set_index("Phiên bản"))
        if sandbox.refresh_evidence:
            st.caption(f"Cache demo: {sandbox.refresh_evidence['graph_key'][:16]}…")
    reset_control(assets, sandbox)
    st.caption("Tham chiếu lịch sử: results/goal04_e/summary/resource-costs.csv, "
               "S1 propagation median 0,203 s trên Kaggle T4; "
               "không dự báo tốc độ CPU/GPU local.")


def _rq1() -> None:
    st.subheader("RQ1 · Full và Incremental Graph Update")
    try:
        grid = pd.DataFrame(rq1_grid())
    except (OSError, ValueError) as exc:
        st.warning(f"Không đọc được số đo RQ1: {exc}")
        return
    scatter = alt.Chart(grid).mark_point(filled=True, size=120).encode(
        x=alt.X("H:Q", title="History events H"),
        y=alt.Y("Full / Incremental:Q", title="Speedup (lần)"),
        color=alt.Color("Run:N", scale=alt.Scale(
            domain=["D12 core", "D12 2M riêng"],
            range=[TOKENS["S0"], TOKENS["S1"]])),
        shape="Run:N",
        tooltip=["Run:N", "H:Q", "Δ:Q", "Full (s):Q", "Incremental (s):Q",
                 alt.Tooltip("Full / Incremental:Q", format=".3f")])
    reference = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(
        color=TOKENS["foreground"], strokeDash=[5, 4]).encode(y="y:Q")
    st.altair_chart(chart((scatter + reference).properties(height=330)), width="stretch")
    source("results/raw/exp01_summary_d12.csv; exp01_scale2m_summary_d12.csv",
           "Đường 1 = hai cách bằng chi phí. Core ≤1M có Full nhanh hơn; "
           "Incremental thắng 5/5 tại 2M/1k trong run riêng. "
           "Không nội suy crossover hay suy ra thời gian ở 32M.")
    with st.expander("Xem số liệu chi tiết và correctness"):
        st.dataframe(grid, hide_index=True, width="stretch",
                     column_config={
                         "Full (s)": st.column_config.NumberColumn(format="%.4f"),
                         "Incremental (s)": st.column_config.NumberColumn(format="%.4f"),
                         "Full / Incremental": st.column_config.NumberColumn(format="%.3f"),
                     })
        st.caption("Full/Incremental cùng watermark và graph tương đương: "
                   "docs/research/d12-exp01-results.md.")


def _rq2(research: dict) -> None:
    panel("locked", "Development và final holdout đã nghiệm thu; "
          "24 và 9 tháng là hai split riêng.")
    split = st.radio("Split", ("development", "holdout"),
                     index=1, key="mg_split", horizontal=True)
    data = research[split]
    folder = "goal04_d5" if split == "development" else "goal04_e"
    label = "2021–2022 development" if split == "development" else "01–09/2023 holdout"
    st.subheader(f"Chất lượng · {label}")
    macro = data.summary["aggregate"]["strategies"]
    macro_table = pd.DataFrame([{
        "Chiến lược": STRATEGY_NAMES[s],
        "Macro Recall@20": macro[s]["macro_recall_20"],
        "Macro NDCG@20": macro[s]["macro_ndcg_20"],
        "Tháng đầy đủ": macro[s]["full_windows"],
    } for s in STRATEGIES])
    for strategy in STRATEGIES:
        st.write(f"**{STRATEGY_NAMES[strategy]}:** Recall@20 "
                 f"{macro[strategy]['macro_recall_20']:.4f}, NDCG@20 "
                 f"{macro[strategy]['macro_ndcg_20']:.4f}")
    st.caption("Mean theo eligible user từng tháng, sau đó macro mean của "
               f"{data.bootstrap['window_count']} tháng; không pooled user-window.")
    metric = st.radio("Metric theo tháng", ("Recall@20", "NDCG@20"),
                      index=1, key="mg_month_metric", horizontal=True)
    field = "mean_recall_20" if metric == "Recall@20" else "mean_ndcg_20"
    monthly = pd.DataFrame([{
        "Tháng": datetime.fromtimestamp(int(row["b"]), timezone.utc).strftime("%Y-%m"),
        "Strategy": row["strategy"], "Giá trị": float(row[field]),
    } for row in data.quality if row[field]])
    monthly["Tháng"] = pd.to_datetime(monthly["Tháng"])
    line = alt.Chart(monthly).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Tháng:T", title="Tháng UTC",
                axis=alt.Axis(format="%b %y", labelAngle=0, tickCount=8)),
        y=alt.Y("Giá trị:Q", title=f"{metric} (tỷ lệ)", scale=alt.Scale(zero=False)),
        color=alt.Color("Strategy:N", scale=strategy_color()),
        strokeDash=alt.StrokeDash("Strategy:N", scale=alt.Scale(
            domain=list(STRATEGIES), range=[[1, 0], [6, 3], [2, 3]])),
        tooltip=[alt.Tooltip("Tháng:T", format="%Y-%m"), "Strategy:N",
                 alt.Tooltip("Giá trị:Q", format=".5f")],
    ).properties(height=300)
    st.altair_chart(chart(line), width="stretch")
    source(f"results/{folder}/summary/monthly-quality.csv",
           "S1−S0 nhỏ và không dương ở mọi tháng; S2 là baseline cạnh tranh.")
    st.subheader("Chênh lệch ghép cặp và khoảng tin cậy")
    intervals = data.bootstrap["intervals"]
    key = "recall_20" if metric == "Recall@20" else "ndcg_20"
    ci = pd.DataFrame([{"So sánh": name,
                        "Ước lượng": values[key]["estimate"],
                        "Cận dưới": values[key]["ci_95"][0],
                        "Cận trên": values[key]["ci_95"][1]}
                       for name, values in intervals.items()])
    extent = max(abs(value) for col in ("Cận dưới", "Cận trên") for value in ci[col])
    whisker = alt.Chart(ci).mark_rule(strokeWidth=3,
                                      color=TOKENS["secondary"]).encode(
        x=alt.X("Cận dưới:Q", title=f"Δ {metric} (tỷ lệ)",
                scale=alt.Scale(domain=[-extent, extent])),
        x2="Cận trên:Q", y=alt.Y("So sánh:N", sort=list(intervals)))
    dots = alt.Chart(ci).mark_point(filled=True, size=100,
                                    color=TOKENS["foreground"]).encode(
        x="Ước lượng:Q", y=alt.Y("So sánh:N", sort=list(intervals)),
        tooltip=["So sánh:N", alt.Tooltip("Ước lượng:Q", format=".6f"),
                 alt.Tooltip("Cận dưới:Q", format=".6f"),
                 alt.Tooltip("Cận trên:Q", format=".6f")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
        color=TOKENS["foreground"], strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart(chart((whisker + dots + zero).properties(height=190)),
                    width="stretch")
    source(f"results/{folder}/summary/bootstrap-confidence-intervals.json",
           f"Đường dọc là 0. Bootstrap theo raw user, "
           f"{data.bootstrap['valid_replicates']} replicate hợp lệ, seed 7; "
           "CI điều kiện trên một C0/seed và chưa hiệu chỉnh nhiều so sánh.")
    st.subheader("Coverage và phạm vi")
    coverage = pd.DataFrame([{
        "Tháng": datetime.fromtimestamp(int(r["b"]), timezone.utc).strftime("%Y-%m"),
        "Eligible users": int(r["eligible_users"]),
        "Eligible pairs": int(r["eligible_pairs"]),
        "Warm-pair coverage (%)": 100 * float(r["warm_pair_coverage"]),
        "Warm-user coverage (%)": 100 * float(r["warm_user_coverage"]),
    } for r in data.coverage])
    st.info(f"{len(coverage)} tháng đầy đủ · chỉ cặp/user warm đủ điều kiện trong "
            "fixed cohort; October 2023 partial ngoài metric chính.")
    cover_plot = coverage.melt(id_vars="Tháng",
                               value_vars=["Warm-pair coverage (%)", "Warm-user coverage (%)"],
                               var_name="Loại", value_name="Coverage (%)")
    cover_plot["Tháng"] = pd.to_datetime(cover_plot["Tháng"])
    cover_line = alt.Chart(cover_plot).mark_line(point=True).encode(
        x=alt.X("Tháng:T", title="Tháng UTC",
                axis=alt.Axis(format="%b %y", labelAngle=0, tickCount=8)),
        y=alt.Y("Coverage (%):Q", title="Coverage (%)"),
        color=alt.Color("Loại:N", scale=alt.Scale(
            domain=["Warm-pair coverage (%)", "Warm-user coverage (%)"],
            range=[TOKENS["secondary"], TOKENS["foreground"]])),
        strokeDash="Loại:N",
        tooltip=[alt.Tooltip("Tháng:T", format="%Y-%m"), "Loại:N",
                 alt.Tooltip("Coverage (%):Q", format=".2f")])
    st.altair_chart(chart(cover_line.properties(height=210)), width="stretch")
    st.caption(f"Nguồn: results/{folder}/summary/monthly-coverage.csv. "
               "Mẫu số là các cặp positive của từng tháng, không phải toàn MovieLens.")
    st.subheader("Chi phí đã đo")
    cost_fields = (
        ("shared_boundary_s", "Shared boundary setup"),
        ("strategy_prepare_s", "Prepare"),
        ("s1_propagation_s", "S1 propagation"),
        ("serving_rank_s", "Serving-like batch rank"),
        ("fully_charged_if_alone_s", "Fully charged if alone"),
        ("offline_rank_s", "Offline rank · rep 1"),
    )
    costs = []
    for strategy in STRATEGIES:
        rows = [r for r in data.resources if r["strategy"] == strategy]
        for key_name, name in cost_fields:
            values = [float(r[key_name]) for r in rows if r.get(key_name)]
            if values:
                costs.append({"Chiến lược": strategy, "Pha": name,
                              "Median (s)": statistics.median(values),
                              "Số bản ghi": len(values)})
    phase = st.selectbox("Xem một pha chi phí", ("Fully charged if alone",
                         "Serving-like batch rank", "S1 propagation"))
    shown = pd.DataFrame([row for row in costs if row["Pha"] == phase])
    st.altair_chart(chart(alt.Chart(shown).mark_bar(size=40).encode(
        x=alt.X("Chiến lược:N", sort=list(STRATEGIES)),
        y=alt.Y("Median (s):Q", title="Median thời gian (s)"),
        color=alt.Color("Chiến lược:N", scale=strategy_color(), legend=None),
        tooltip=["Chiến lược:N", "Pha:N",
                 alt.Tooltip("Median (s):Q", format=".3f")]
    ).properties(height=240)), width="stretch")
    source(f"results/{folder}/summary/resource-costs.csv",
           "Serving-like rank là batch tối đa 1.000 user, không phải latency một request. "
           "Shared setup không cộng ba lần; offline evaluation đo riêng.")
    with st.expander("Xem số liệu chi tiết · macro, coverage và resource"):
        st.dataframe(macro_table, hide_index=True, width="stretch",
                     column_config={
                         "Macro Recall@20": st.column_config.NumberColumn(format="%.6f"),
                         "Macro NDCG@20": st.column_config.NumberColumn(format="%.6f"),
                     })
        st.dataframe(coverage, hide_index=True, width="stretch",
                     column_config={
                         "Warm-pair coverage (%)": st.column_config.NumberColumn(format="%.2f"),
                         "Warm-user coverage (%)": st.column_config.NumberColumn(format="%.2f"),
                     })
        st.dataframe(pd.DataFrame(costs), hide_index=True, width="stretch",
                     column_config={"Median (s)": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Giới hạn: fixed warm cohort, một C0/seed, CI không điều chỉnh nhiều "
               "so sánh, 13 D5 + 3 Phase E version hủy có physical forwards chưa rõ; "
               "telemetry GPU/spill chưa đầy đủ. October 2023 không vào metric chính.")


def research_lab(research: dict) -> None:
    title("Research Lab")
    tab1, tab2 = st.tabs(("RQ1 · Cập nhật graph", "RQ2 · Làm mới gợi ý"))
    with tab1:
        _rq1()
    with tab2:
        _rq2(research)


def render_page(page: str, research: dict) -> None:
    if page == "Overview":
        overview(research)
    elif page == "Recommendations":
        recommendations()
    elif page == "Graph Explorer":
        graph_explorer()
    elif page == "Model Refresh":
        model_refresh()
    elif page == "Research Lab":
        research_lab(research)
    else:
        raise ValueError("Unknown page")
