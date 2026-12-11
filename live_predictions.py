"""Model predictions view for dashboard.py.

Follows the live predictions CSV that random_forest_demo.py writes while a print is recording:

    terminal 1:  python run_pipeline.py
    terminal 2:  python models/random_forest_demo/random_forest_demo.py live --data-dir data/runs
    terminal 3:  python -m streamlit run dashboard.py   (pick "Model predictions" in the sidebar)

The CSV gets one row per 10 s window (a new window every 2 s) with these columns:
run_id, window_id, window_start_utc, window_end_utc, health_risk, risk_chance_pct,
printer_health_predicted, scored_utc, latency_s. The dashboard only reads the file.
"""
import csv as csvmod
import io
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DEFAULT_FOLDER = "models/random_forest_demo/predictions"
REQUIRED = ["run_id", "window_id", "window_start_utc", "window_end_utc",
            "risk_chance_pct", "printer_health_predicted"]
STALE_S = 15                      # warn if no new window for this long (normal gap is about 2 s)
MODEL_FILE = Path("models/random_forest_demo/random_forest_demo.py")


def model_threshold_pct(default: float = 50.0) -> float:
    """The failing threshold the model uses, read from THRESHOLD = ... in random_forest_demo.py.

    Read on every refresh, so the dashboard's dashed line and text always match the model.
    Falls back to 50 % if the file isn't there (dashboard run outside the ML-MODELS checkout).
    """
    try:
        m = re.search(r"^THRESHOLD\s*=\s*([0-9.]+)", MODEL_FILE.read_text(), re.M)
        return round(float(m.group(1)) * 100, 2) if m else default
    except (OSError, ValueError):
        return default


THRESHOLD_PCT = model_threshold_pct()   # updated at the start of every view()
LOCAL_TZ = datetime.now().astimezone().tzinfo

INK, MUTED, BLUE_700, RED = "#0F172A", "#64748B", "#1D4ED8", "#DC2626"

# Tile icons as inline SVG (drawn in the tile's text color, so they look the same on every browser)
ICON_WARNING = ("<svg width='26' height='26' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
                "stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'>"
                "<path d='M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z'/>"
                "<line x1='12' y1='9' x2='12' y2='13'/><line x1='12' y1='17' x2='12.01' y2='17'/></svg>")
ICON_CHECK = ("<svg width='26' height='26' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
              "stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'>"
              "<circle cx='12' cy='12' r='9.5'/><polyline points='7.5 12.5 10.5 15.5 16.5 9'/></svg>")
STYLE_WARN = "background:#FEF3C7; color:#D97706;"     # amber: watch this number
STYLE_GOOD = "background:#DCFCE7; color:#16A34A;"     # green: good


def sidebar() -> str:
    folder = st.sidebar.text_input(
        "Predictions folder (or one *_live_predictions.csv)", value=DEFAULT_FOLDER,
        help="Relative paths start from the folder you ran streamlit in (the repo root).")
    st.sidebar.caption("Follows the newest *_live_predictions.csv in this folder, so a new print "
                       "switches over automatically. Start run_pipeline.py and "
                       "random_forest_demo.py live first.")
    return folder


def is_lfs_pointer(f: Path) -> bool:
    """True for a Git LFS placeholder (the real CSV was never downloaded with git lfs pull)."""
    try:
        with open(f, "rb") as fh:
            return fh.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def newest_csv(path: str) -> Path | None:
    """Newest real *_live_predictions.csv; Git LFS placeholders are skipped."""
    p = Path(os.path.expanduser(path))
    if p.is_file():
        return p
    if p.is_dir():
        files = [f for f in p.rglob("*_live_predictions.csv") if not is_lfs_pointer(f)]
        return max(files, key=lambda f: f.stat().st_mtime) if files else None
    return None


@st.cache_data(show_spinner=False, max_entries=4)
def load(path: str, mtime: float, size: int) -> pd.DataFrame:
    """Read the CSV (mtime/size are only cache keys, so it is re-read when it grows)."""
    raw = Path(path).read_bytes()
    raw = raw[:raw.rfind(b"\n") + 1]                     # drop a row that is still being written
    if not raw.strip():
        return pd.DataFrame()
    df = pd.read_csv(io.BytesIO(raw))
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}. Is this random_forest_demo's live output?")
    df = df.drop_duplicates("window_id", keep="last").copy()
    df["window_num"] = df["window_id"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    df["start"] = pd.to_datetime(df["window_start_utc"], format="ISO8601", utc=True)
    df["end"] = pd.to_datetime(df["window_end_utc"], format="ISO8601", utc=True)
    df["risk_chance_pct"] = pd.to_numeric(df["risk_chance_pct"], errors="coerce")
    df["label"] = df["printer_health_predicted"].astype(str).str.strip().str.lower()
    return df.sort_values("window_num", ignore_index=True)


def clock(ts) -> str:
    """UTC timestamp -> local wall-clock time, e.g. 4:51:20 PM."""
    if ts is None or pd.isna(ts):
        return "--"
    return ts.tz_convert(LOCAL_TZ).strftime("%I:%M:%S %p").lstrip("0")


def fmt_age(sec: float) -> str:
    """Seconds -> '45 s', '12 min', '2 h 4 min'."""
    sec = int(sec)
    if sec < 90:
        return f"{sec} s"
    if sec < 3600:
        return f"{round(sec / 60)} min"
    h, m = divmod(round(sec / 60), 60)
    return f"{h} h {m} min" if m else f"{h} h"


def pct(v) -> str:
    return "--" if v is None or pd.isna(v) else f"{v:.1f}%"


# ---------------------------------------------------------------------------
# Printer job state (from the recorder's own printer log, so the printer is not polled twice)
# ---------------------------------------------------------------------------
PRINTING_STATES = {"printing", "pausing", "paused", "resuming"}
PHASE_TEXT = {"preparing": "PREPARING", "printing": "PRINTING", "done": "DONE"}


def api_raw_path(run_id: str) -> Path | None:
    """data/<runs folder>/<run_id>/raw/api_raw.csv written by run_pipeline.py, if it is on this laptop."""
    for p in sorted(Path("data").glob(f"*/{run_id}/raw/api_raw.csv")):
        if not is_lfs_pointer(p):
            return p
    return None


def job_timeline(path: Path) -> pd.DataFrame:
    """Every /api/v1/print_job state the recorder logged, as (time, state) rows.

    The log grows during a print, so only the new bytes are read on each refresh.
    """
    cache = st.session_state.setdefault("job_timeline", {})
    size = path.stat().st_size
    c = cache.get(str(path))
    if c is None or size < c["offset"]:
        c = cache[str(path)] = {"offset": 0, "times": [], "states": []}
    if size > c["offset"]:
        with open(path, "rb") as f:
            f.seek(c["offset"])
            chunk = f.read()
        cut = chunk.rfind(b"\n") + 1                      # leave a half-written last line for next time
        c["offset"] += cut
        for line in chunk[:cut].decode("utf-8", errors="replace").splitlines():
            if "/api/v1/print_job" not in line:
                continue
            try:
                row = next(csvmod.reader([line]))
                state = (json.loads(row[3]).get("payload") or {}).get("state")
            except Exception:
                continue
            if state:
                c["times"].append(row[1])
                c["states"].append(state)
    return pd.DataFrame({"time": pd.to_datetime(pd.Series(c["times"], dtype=str), format="ISO8601", utc=True),
                         "state": c["states"]})


def printer_phases(df: pd.DataFrame, tl: pd.DataFrame | None) -> tuple[pd.Series, dict]:
    """Phase of each window (preparing / printing / done) and of the printer right now.

    A window counts as printing only if the printer was printing at both its start and its end.
    Without a printer log (an older recording) every window counts as printing.
    """
    if tl is None:
        return pd.Series("printing", index=df.index), {"now": "printing", "known": False}
    if tl.empty:
        return pd.Series("preparing", index=df.index), {"now": "preparing", "known": True, "state": "idle"}
    times = tl["time"].values
    states = tl["state"].to_numpy(dtype=object)
    printing_rec = np.isin(states, list(PRINTING_STATES))

    def state_at(ts):
        i = np.searchsorted(times, ts.values, side="right") - 1
        return np.where(i >= 0, states[np.clip(i, 0, None)], "none")

    on = np.isin(state_at(df["start"]), list(PRINTING_STATES)) & np.isin(state_at(df["end"]), list(PRINTING_STATES))
    info = {"known": True, "state": states[-1]}
    if not printing_rec.any():
        info["now"] = "preparing"
        prep = tl["time"][tl["state"] != "none"]
        info["prep_start"] = prep.iloc[0] if len(prep) else None
        return pd.Series("preparing", index=df.index), info
    first = tl["time"][printing_rec].iloc[0]
    last_i = np.flatnonzero(printing_rec)[-1]
    info["print_start"] = first
    info["now"] = "printing" if printing_rec[-1] else "done"
    if info["now"] == "done":
        info["print_end"] = tl["time"].iloc[last_i + 1]
    phase = np.where(on, "printing", np.where(df["start"] >= first, "done", "preparing"))
    return pd.Series(phase, index=df.index), info


# ---------------------------------------------------------------------------
# Labels and pills
# ---------------------------------------------------------------------------
def label_text(label: str) -> str:
    return {"healthy": "HEALTHY", "failing": "FAILING", "preparing": "PREPARING",
            "done": "DONE"}.get(label, "NO DATA")


def label_pill(label: str) -> str:
    cls = {"healthy": "ok", "failing": "bad"}.get(label, "na")
    return f"<span class='pill {cls}'>{label_text(label)}</span>"


def risk_chart(df: pd.DataFrame, font: str):
    d = df[["window_num", "risk_chance_pct", "shown"]].copy()
    d["Prediction"] = d["shown"].map(lambda v: label_text(v) if v in ("healthy", "failing") else "NOT PRINTING")
    x = alt.X("window_num:Q", title="Window (a new 10-second window starts every 2 s)", axis=alt.Axis(grid=False, tickCount=6, format="d"))
    y = alt.Y("risk_chance_pct:Q", title=None, scale=alt.Scale(domain=[0, 100]),
              axis=alt.Axis(tickCount=5, labelExpr="datum.value + '%'"))
    printing = d[d["Prediction"] != "NOT PRINTING"]
    line = alt.Chart(printing).mark_line(color=BLUE_700, strokeWidth=2, interpolate="monotone").encode(x=x, y=y)
    domain = ["HEALTHY", "FAILING"] + (["NOT PRINTING"] if (d["Prediction"] == "NOT PRINTING").any() else [])
    dots = alt.Chart(d).mark_circle(size=28).encode(
        x=x, y=y,
        color=alt.Color("Prediction:N", scale=alt.Scale(domain=domain, range=[BLUE_700, RED, "#CBD5E1"][:len(domain)]),
                        legend=alt.Legend(orient="bottom", title=None, symbolType="circle")),
        tooltip=[alt.Tooltip("window_num:Q", title="Window"),
                 alt.Tooltip("risk_chance_pct:Q", title="Probability of failure %", format=".1f"),
                 alt.Tooltip("Prediction:N")])
    rule = alt.Chart(pd.DataFrame({"v": [THRESHOLD_PCT]})).mark_rule(
        color="#F87171", strokeDash=[5, 4], strokeWidth=1.5).encode(y="v:Q")
    return ((line + dots + rule).properties(height=230)
            .configure(background="transparent", font=f"{font}, -apple-system, Helvetica, Arial, sans-serif")
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor="#EEF2F9", domain=False, ticks=False, labelColor="#94A3B8",
                            titleColor=MUTED, labelFontSize=11, titleFontSize=11, titleFontWeight=600)
            .configure_legend(labelColor=MUTED, labelFontSize=11))


HERO_EXTRA_CSS = """<style>
.hero.prep { background: linear-gradient(135deg, #334155 0%, #475569 50%, #94A3B8 100%);
  box-shadow: 0 14px 34px rgba(51,65,85,.25); }
.hero.done { background: linear-gradient(135deg, #0F3D3E 0%, #0F766E 55%, #2DD4BF 100%);
  box-shadow: 0 14px 34px rgba(15,118,110,.25); }
</style>"""


def view(ctx: dict, folder: str):
    """Draw the page. ctx is dashboard.py's globals(), for its shared helpers."""
    global THRESHOLD_PCT
    THRESHOLD_PCT = model_threshold_pct()
    html, header = ctx["html"], ctx["header"]
    csv = newest_csv(folder or DEFAULT_FOLDER)
    if csv is None:
        header(None)
        st.info(f"No live predictions CSV found at {folder} yet (Git LFS placeholders are skipped). "
                "Start run_pipeline.py, then "
                "`python models/random_forest_demo/random_forest_demo.py live --data-dir data/runs`.")
        return
    if is_lfs_pointer(csv):
        header(None)
        st.info(f"{csv.name} is a Git LFS placeholder, not the real file. Run `git lfs pull` "
                "in the repo to download it, or start a live print to get a new one.")
        return
    stat = csv.stat()
    try:
        df = load(str(csv), stat.st_mtime, stat.st_size)
    except Exception as e:                                # unreadable or wrong file
        header(None)
        st.error(f"Couldn't read {csv.name}: {e}")
        return
    if df.empty:
        header(None)
        st.info(f"Waiting for the first scored window in {csv.name}...")
        return

    # A different CSV (new print) means a fresh session history
    if st.session_state.get("pred_csv") != str(csv):
        st.session_state.pred_csv = str(csv)
        for k in ("hist", "alerts", "prev_subs", "ntfy_sent"):
            st.session_state.pop(k, None)

    run_id = str(df["run_id"].iloc[-1])
    raw = api_raw_path(run_id)
    try:
        tl = job_timeline(raw) if raw is not None else None
    except OSError:
        tl = None
    df = df.copy()
    df["phase"], info = printer_phases(df, tl)
    df["shown"] = np.where(df["phase"] == "printing", df["label"], df["phase"])
    pr = df[df["phase"] == "printing"]                    # only these windows count as predictions
    now = info["now"]
    last = df.iloc[-1]
    lp = pr.iloc[-1] if len(pr) else None                 # latest window taken while printing
    label = lp["label"] if (now == "printing" and lp is not None) else now
    failing = now == "printing" and label == "failing"
    risk = lp["risk_chance_pct"] if (now == "printing" and lp is not None) else np.nan
    age = time.time() - stat.st_mtime

    # Alerts only from windows taken while printing
    if now == "printing" and lp is not None and lp["label"] in ("healthy", "failing"):
        t_now = (lp["end"] - df["start"].iloc[0]).total_seconds()
        result = {"label": "FAILING" if failing else "HEALTHY", "confidence": None,
                  "subsystems": {"Printer": failing}, "source": "Random Forest (demo) model"}
        ctx["update_alerts"](result, t_now)
        if "notify_status" in ctx:
            ctx["notify_status"](result, {"Printer": f"Model risk {pct(risk)} in window {lp['window_num']} "
                                                     f"({clock(lp['start'])} to {clock(lp['end'])})"},
                                 job=run_id)
    hist = {int(r["window_num"]): r["label"] == "failing"
            for _, r in pr[pr["label"].isin(["healthy", "failing"])].iterrows()}
    st.session_state["hist"] = hist
    alerts = st.session_state.get("alerts", [])
    n_fail = sum(1 for a in alerts if a["event"] == "FAILING")
    healthy_pct = 100 * (1 - sum(hist.values()) / len(hist)) if hist else np.nan

    header(True)
    html(HERO_EXTRA_CSS)
    if age > STALE_S and now != "done":
        st.warning(f"No new prediction for {fmt_age(age)}, so this is not updating live. If a print is "
                   "running, check that run_pipeline.py and the model's live command are still going. "
                   "Otherwise you are looking at a finished print.")

    # --- Row 1: hero status card + tiles ---
    left, right = st.columns([2.3, 1], gap="medium")
    with left:
        spark_src = pr if len(pr) else df
        spark = ctx["sparkline"](spark_src["risk_chance_pct"].tail(90).values) if "sparkline" in ctx else ""
        top = f"Model prediction · {run_id} · {len(pr)} printing windows so far"
        if now == "preparing":
            since = info.get("prep_start")
            waited = fmt_age((last["end"] - since).total_seconds()) if since is not None else "--"
            state_txt = str(info.get("state", "idle")).replace("_", " ")
            body = f"""
              <div class="hero-status">PREPARING</div>
              <div class="hero-src">The printer is heating up and getting ready. Predictions start when printing begins.</div>
              <div class="hero-stats">
                <div class="hero-stat"><div class="k">Printer state</div><div class="v">{state_txt.capitalize()}</div></div>
                <div class="hero-stat"><div class="k">Preparing since</div><div class="v">{clock(since)}</div></div>
                <div class="hero-stat"><div class="k">Time preparing</div><div class="v">{waited}</div></div>
              </div>"""
            cls, badge = "prep", "○ Not printing yet"
        elif now == "done":
            start, end = info.get("print_start"), info.get("print_end")
            dur = fmt_age((end - start).total_seconds()) if start is not None and end is not None else "--"
            n_bad = int(sum(hist.values()))
            body = f"""
              <div class="hero-status">DONE</div>
              <div class="hero-src">Print finished at {clock(end)} after {dur} of printing.</div>
              <div class="hero-src" style="font-size:.75rem; opacity:.75;">{0 if pd.isna(healthy_pct) else healthy_pct:.0f}% of printing windows predicted healthy, {n_bad} predicted failing</div>
              {spark}
              <div class="hero-stats">
                <div class="hero-stat"><div class="k">Printing started</div><div class="v">{clock(start)}</div></div>
                <div class="hero-stat"><div class="k">Printing ended</div><div class="v">{clock(end)}</div></div>
                <div class="hero-stat"><div class="k">Windows scored</div><div class="v">{len(pr)}</div></div>
                <div class="hero-stat"><div class="k">Predicted healthy</div><div class="v">{pct(healthy_pct)}</div></div>
              </div>"""
            cls, badge = "done", "✓ Print finished"
        elif lp is None:
            body = f"""
              <div class="hero-status">PRINTING</div>
              <div class="hero-src">Printing started at {clock(info.get('print_start'))}. The first prediction comes about 10 seconds in.</div>"""
            cls, badge = "ok", "● Printing"
        else:
            note = "" if info["known"] else "<div class='hero-src' style='font-size:.75rem; opacity:.7;'>Printer status not available for this recording, so every window is shown as printing</div>"
            body = f"""
              <div class="hero-status">{label_text(label)}</div>
              <div class="hero-src">{pct(risk)} probability of failure, based on the last 10 seconds of printing.</div>
              <div class="hero-src" style="font-size:.75rem; opacity:.7;">≥ {THRESHOLD_PCT:g}% counts as failing</div>
              {note}
              {spark}
              <div class="hero-stats">
                <div class="hero-stat"><div class="k">Window #</div><div class="v">#{lp['window_num']}</div></div>
                <div class="hero-stat"><div class="k">Window started</div><div class="v">{clock(lp['start'])}</div></div>
                <div class="hero-stat"><div class="k">Window ended</div><div class="v">{clock(lp['end'])}</div></div>
                <div class="hero-stat"><div class="k">Probability of failure</div><div class="v">{pct(risk)}</div></div>
              </div>"""
            cls, badge = ("bad" if failing else "ok"), f"● Window #{lp['window_num']}"
        html(f"""
        <div class="ph hero {cls}">
          <div class="hero-row"><span class="hero-label">{top}</span>
            <span class="hero-phase">{badge}</span></div>
          {body}
        </div>""")
    with right:
        bar = 0 if pd.isna(risk) else min(max(risk, 0), 100)
        hbar = 0 if pd.isna(healthy_pct) else healthy_pct
        risk_note = "" if now == "printing" else f"<div class='tile-k' style='font-weight:500;'>{'Not printing yet' if now == 'preparing' else 'Print finished'}</div>"
        html(f"""
        <div class="ph">
          <div class="tile"><div class="tile-icon {'bad' if failing else ''}" style="{'' if failing else STYLE_WARN}">{ICON_WARNING}</div>
            <div class="tile-body"><div class="tile-k">Current chance of failure</div><div class="tile-v">{pct(risk)}</div>
            {risk_note}<div class="bar"><span style="width:{bar:.1f}%"></span></div></div></div>
          <div class="tile"><div class="tile-icon" style="{STYLE_GOOD}">{ICON_CHECK}</div>
            <div class="tile-body"><div class="tile-k">% of this print predicted healthy</div><div class="tile-v">{pct(healthy_pct)}</div>
            <div class="bar"><span style="width:{hbar:.1f}%"></span></div></div></div>
          <div class="tile"><div class="tile-icon {'bad' if n_fail else ''}">{n_fail}</div>
            <div class="tile-body"><div class="tile-k">Failure alerts</div>
            <div class="tile-v">{'None' if not n_fail else (str(n_fail) + (' alert' if n_fail == 1 else ' alerts'))}</div></div></div>
        </div>""")

    st.write("")

    # --- Row 2: risk over the print + latest windows ---
    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1, st.container(key="card_pred_chart"):
        val = (f"<div class='sub-val'>{pct(risk)}<small>right now</small></div>" if now == "printing" and lp is not None
               else f"<div class='sub-val'>{pct(healthy_pct)}<small>of printing windows predicted healthy</small></div>"
               if now == "done" else "<div class='sub-val'>--<small>waiting for printing to start</small></div>")
        html(f"""<div class="ph"><div class="sub-head"><span class="sub-title">Probability of failure</span>{label_pill(label)}</div>
             {val}</div>""")
        st.altair_chart(risk_chart(df, ctx.get("FONT", "sans-serif")), width="stretch")
        grey = " Grey dots are from before or after printing and are not counted." if (df["phase"] != "printing").any() else ""
        html(f"""<div class="ph" style="margin: -4px 0 12px 0;">
             <div class="sub-note">Each dot is one window.{grey}</div></div>""")
    with c2, st.container(key="card_pred_table"):
        tz = last["end"].tz_convert(LOCAL_TZ).strftime("%Z")
        rows = "".join(
            f"""<tr><td>#{r['window_num']}</td><td>{clock(r['start'])}</td><td>{clock(r['end'])}</td>
            <td class="r">{pct(r['risk_chance_pct']) if r['phase'] == 'printing' else '--'}</td><td>{label_pill(r['shown'])}</td></tr>"""
            for _, r in df.tail(10).iloc[::-1].iterrows())
        html(f"""<div class="ph"><div class="sub-head"><span class="sub-title">Most recent windows</span></div>
             <div class="sub-note">Each window covers 10 seconds of printing, and a new one starts every 2 seconds.</div>
             <div class="sub-note" style="font-size:.72rem; color:#94A3B8; margin-top:4px;">Times in {tz}</div>
             <table class="wt"><thead><tr><th>Window</th><th>Window started</th><th>Window ended</th><th class="r">Probability of failure</th>
             <th>Prediction</th></tr></thead><tbody>{rows}</tbody></table></div>
             <style>
             .wt {{ width:100%; border-collapse:collapse; margin: 10px 0 12px 0; font-size:.85rem; }}
             .wt th {{ color:{MUTED}; font-weight:600; text-align:left; padding:6px 4px; border-bottom:1px solid #EEF2F9; }}
             .wt td {{ color:{INK}; padding:7px 4px; border-bottom:1px solid #EEF2F9; font-variant-numeric: tabular-nums; }}
             .wt .r {{ text-align:right; }}
             </style>""")

    st.write("")
    ctx["render_alerts"](alerts, n_fail)
