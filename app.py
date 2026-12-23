import os, json, time, sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dotenv import load_dotenv
from streamlit_autorefresh import st_autorefresh

load_dotenv()
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
COINBASE = "https://api.exchange.coinbase.com"
BTC_PRODUCT = "BTC-USD"
CANDLE_SECONDS = 300
MAX_RISK_PCT = 0.03
DB = Path(os.getenv("ASTRA_DB_PATH", "astra_picks.sqlite3"))
STARTING_BALANCE = 100.0
REFRESH_MS = 5000

st.set_page_config(
    page_title="ASTRA | BTC 5M",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# CSS – FIVECAST-inspired dark terminal
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: #0a0e17;
    color: #e8edf2;
}
.block-container {
    padding-top: 0.8rem !important;
    padding-bottom: 1rem !important;
    max-width: 1600px;
}
header {visibility: hidden;}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Metric cards */
[data-testid="stMetric"] {
    background: #121826;
    border: 1px solid #1e2a3a;
    border-radius: 12px;
    padding: 14px 16px;
}
[data-testid="stMetricLabel"] {
    color: #8b9cb3 !important;
    font-size: 11px !important;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.55rem !important;
    font-weight: 600 !important;
}

/* Custom panels */
.panel {
    background: #121826;
    border: 1px solid #1e2a3a;
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 12px;
}
.panel-header {
    color: #8b9cb3;
    font-size: 11px;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.live-badge {
    background: #00c853;
    color: #000;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 4px;
    letter-spacing: 0.5px;
}
.call-up {
    color: #00e676;
    font-size: 2.8rem;
    font-weight: 700;
    line-height: 1.1;
}
.call-down {
    color: #ff5252;
    font-size: 2.8rem;
    font-weight: 700;
    line-height: 1.1;
}
.big-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 600;
}
.muted {
    color: #8b9cb3;
    font-size: 12px;
}
.tiny {
    color: #6b7c93;
    font-size: 11px;
}
.progress-container {
    background: #1a2332;
    border-radius: 6px;
    height: 8px;
    overflow: hidden;
    margin: 8px 0 4px 0;
}
.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #00bcd4, #00e676);
    border-radius: 6px;
}
hr {
    border-color: #1e2a3a !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Data helpers (unchanged core logic)
# ─────────────────────────────────────────────
def db():
    c = sqlite3.connect(DB, timeout=15)
    c.execute("""CREATE TABLE IF NOT EXISTS picks(
      id INTEGER PRIMARY KEY AUTOINCREMENT, market_slug TEXT NOT NULL UNIQUE,
      market_title TEXT, market_start INTEGER, market_end INTEGER, locked_at TEXT,
      side TEXT NOT NULL, confidence REAL NOT NULL, btc_price REAL,
      up_ask REAL, down_ask REAL, momentum_1m REAL, momentum_3m REAL,
      momentum_5m REAL, momentum_15m REAL, momentum_25m REAL,
      status TEXT NOT NULL DEFAULT 'LOCKED', winner TEXT,
      simulated_stake REAL NOT NULL DEFAULT 3.0, simulated_pnl REAL,
      resolution_json TEXT)""")
    existing = {row[1] for row in c.execute("PRAGMA table_info(picks)").fetchall()}
    for column in ("momentum_15m", "momentum_25m"):
        if column not in existing:
            c.execute(f"ALTER TABLE picks ADD COLUMN {column} REAL")
    c.commit()
    return c


def get_json(url, params=None):
    r = requests.get(url, params=params, timeout=8,
                     headers={"User-Agent": "ASTRA-BTC5M/3.1"})
    r.raise_for_status()
    return r.json()


def current_market():
    start = int(time.time()) // 300 * 300
    events = get_json(f"{GAMMA}/events", {"slug": f"btc-updown-5m-{start}"})
    if not events:
        raise RuntimeError("Current BTC 5-minute market not found.")
    event = events[0]
    markets = event.get("markets") or []
    if not markets:
        raise RuntimeError("Market event has no market.")
    m = markets[0]
    tokens, outcomes = m.get("clobTokenIds", []), m.get("outcomes", [])
    if isinstance(tokens, str):
        tokens = json.loads(tokens)
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    mapping = {str(o).strip().lower(): str(t) for o, t in zip(outcomes, tokens)}
    if "up" not in mapping or "down" not in mapping:
        raise RuntimeError(f"Unable to verify UP/DOWN token mapping: {outcomes}")
    return {
        "slug": event.get("slug"),
        "title": event.get("title") or m.get("question"),
        "start": start,
        "end": start + 300,
        "up": mapping["up"],
        "down": mapping["down"],
    }


def book(token):
    d = get_json(f"{CLOB}/book", {"token_id": token})
    bids = sorted(d.get("bids", []), key=lambda x: float(x["price"]), reverse=True)
    asks = sorted(d.get("asks", []), key=lambda x: float(x["price"]))
    bid = float(bids[0]["price"]) if bids else None
    ask = float(asks[0]["price"]) if asks else None
    bs = sum(float(x["size"]) for x in bids[:5])
    ass = sum(float(x["size"]) for x in asks[:5])
    return {
        "bid": bid,
        "ask": ask,
        "spread": (ask - bid) if bid is not None and ask is not None else None,
        "imbalance": (bs - ass) / (bs + ass) if bs + ass else 0.0,
    }


@st.cache_data(ttl=12, show_spinner=False)
def candles():
    raw = get_json(
        f"{COINBASE}/products/{BTC_PRODUCT}/candles",
        {"granularity": CANDLE_SECONDS},
    )
    if not isinstance(raw, list) or not raw:
        raise RuntimeError("Coinbase returned no BTC candle data.")
    d = pd.DataFrame(raw, columns=["t", "l", "h", "o", "c", "v"])
    for col in ["o", "h", "l", "c", "v"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["t"] = pd.to_numeric(d["t"], errors="coerce")
    d = d.dropna(subset=["t", "o", "h", "l", "c", "v"])
    d = d.sort_values("t").drop_duplicates("t").reset_index(drop=True)
    current_bucket = int(time.time()) // CANDLE_SECONDS * CANDLE_SECONDS
    d = d[d["t"] < current_bucket].copy()
    if len(d) < 6:
        raise RuntimeError(f"Only {len(d)} completed five-minute candles received.")
    d["time"] = pd.to_datetime(d["t"], unit="s", utc=True)
    return d.tail(36).reset_index(drop=True)


def prediction(df, up, down):
    close = df.c.to_numpy(dtype=float)
    r5m = (close[-1] / close[-2] - 1) * 10000
    r15m = (close[-1] / close[-4] - 1) * 10000
    r25m = (close[-1] / close[-6] - 1) * 10000
    ef = pd.Series(close).ewm(span=5).mean().iloc[-1]
    es = pd.Series(close).ewm(span=13).mean().iloc[-1]
    trend = 1 if ef >= es else -1
    imbalance = (up["imbalance"] - down["imbalance"]) / 2
    score = (
        0.36 * np.tanh(r5m / 5)
        + 0.30 * np.tanh(r15m / 9)
        + 0.22 * np.tanh(r25m / 14)
        + 0.08 * trend
        + 0.12 * imbalance
    )
    p_up = float(np.clip(0.5 + 0.34 * score, 0.02, 0.98))
    side = "UP" if p_up >= 0.5 else "DOWN"
    return side, max(p_up, 1 - p_up), {
        "r5m": float(r5m),
        "r15m": float(r15m),
        "r25m": float(r25m),
        "p_up": p_up,
    }


def current_paper_balance():
    with db() as c:
        settled_pnl = c.execute(
            "SELECT COALESCE(SUM(simulated_pnl), 0) FROM picks WHERE status='SETTLED'"
        ).fetchone()[0]
    return max(0.0, STARTING_BALANCE + float(settled_pnl or 0.0))


def lock_pick(m, side, confidence, btc, up, down, mom, stake):
    with db() as c:
        cur = c.execute(
            """INSERT OR IGNORE INTO picks
            (market_slug,market_title,market_start,market_end,locked_at,side,confidence,
             btc_price,up_ask,down_ask,momentum_5m,momentum_15m,momentum_25m,status,simulated_stake)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,'LOCKED',?)""",
            (
                m["slug"], m["title"], m["start"], m["end"],
                datetime.now(timezone.utc).isoformat(), side, confidence, btc,
                up["ask"], down["ask"], mom["r5m"], mom["r15m"], mom["r25m"], stake,
            ),
        )
        c.commit()
        return cur.rowcount == 1


def resolve():
    with db() as c:
        rows = c.execute(
            "SELECT market_slug,side,simulated_stake,up_ask,down_ask FROM picks "
            "WHERE status='LOCKED' AND market_end < ?",
            (int(time.time()),),
        ).fetchall()
    for slug, side, stake, up_ask, down_ask in rows:
        try:
            events = get_json(f"{GAMMA}/events", {"slug": slug})
            if not events:
                continue
            markets = events[0].get("markets") or []
            if not markets:
                continue
            m = markets[0]
            if not m.get("closed"):
                continue
            outcomes = m.get("outcomes", [])
            prices = m.get("outcomePrices", [])
            if isinstance(outcomes, str):
                outcomes = json.loads(outcomes)
            if isinstance(prices, str):
                prices = json.loads(prices)
            values = {str(o).upper(): float(p) for o, p in zip(outcomes, prices)}
            winner = next(
                (k for k, v in values.items() if k in ("UP", "DOWN") and v >= 0.99), None
            )
            if winner not in ("UP", "DOWN"):
                continue
            won = winner == side
            entry = up_ask if side == "UP" else down_ask
            pnl = (
                (stake / entry) * (1 - entry)
                if won and entry and entry > 0
                else (-stake if not won else 0.0)
            )
            with db() as c:
                c.execute(
                    "UPDATE picks SET status='SETTLED',winner=?,simulated_pnl=?,resolution_json=? "
                    "WHERE market_slug=? AND status='LOCKED'",
                    (winner, pnl, json.dumps(values), slug),
                )
                c.commit()
        except Exception:
            continue


# ─────────────────────────────────────────────
# UI helpers
# ─────────────────────────────────────────────
def fmt_time(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%H:%M")


def progress_bar(pct):
    pct = max(0, min(100, pct))
    return f"""
    <div class="progress-container">
        <div class="progress-fill" style="width:{pct}%"></div>
    </div>
    """


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
st_autorefresh(interval=REFRESH_MS, key="astra_refresh")
resolve()

now = datetime.now(timezone.utc)
now_str = now.strftime("%a %b %d  %H:%M:%S UTC")

# ── Header ──
col_h1, col_h2, col_h3 = st.columns([2.2, 1.5, 2])
with col_h1:
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:4px">
            <span style="font-size:1.6rem;font-weight:700;letter-spacing:1px">◉ ASTRA</span>
            <span class="live-badge">LIVE</span>
            <span class="muted" style="font-size:13px">BTC 5-MINUTE DESK</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_h2:
    st.markdown(
        f"<div style='text-align:center;padding-top:6px' class='muted'>{now_str}</div>",
        unsafe_allow_html=True,
    )
with col_h3:
    st.markdown(
        "<div style='text-align:right;padding-top:6px' class='tiny'>Paper tracking only · No orders</div>",
        unsafe_allow_html=True,
    )

try:
    market = current_market()
    df = candles()
    up, down = book(market["up"]), book(market["down"])
    if up["ask"] is None or down["ask"] is None:
        raise RuntimeError("Polymarket UP/DOWN ask prices unavailable.")
    side, confidence, mom = prediction(df, up, down)
    btc = float(df.c.iloc[-1])
    # Approximate window open as previous closed candle close (good proxy)
    target = float(df.c.iloc[-1])  # will refine below
    # Better: use the open of the most recent completed candle that aligns near start
    # For display we take last closed close as target proxy; real settlement uses Polymarket oracle.
    target = float(df.iloc[-1]["o"]) if "o" in df.columns else btc
    # Prefer the candle that started at or just before market start
    target_candidates = df[df["t"] <= market["start"]]
    if not target_candidates.empty:
        target = float(target_candidates.iloc[-1]["o"])

    delta = btc - target
    paper_balance = current_paper_balance()
    simulated_stake = round(paper_balance * MAX_RISK_PCT, 2)
    remaining = max(0, market["end"] - int(time.time()))
    elapsed = 300 - remaining
    progress_pct = (elapsed / 300) * 100

    already = False
    with db() as c:
        already = (
            c.execute(
                "SELECT 1 FROM picks WHERE market_slug=?", (market["slug"],)
            ).fetchone()
            is not None
        )

    window_label = f"{fmt_time(market['start'])} – {fmt_time(market['end'])}"

    # ── Top metrics strip ──
    m1, m2, m3, m4, m5 = st.columns([1.4, 1.3, 1.2, 1.1, 1.0])
    with m1:
        st.metric("BITCOIN", f"${btc:,.2f}")
    with m2:
        st.metric("TARGET", f"${target:,.2f}")
    with m3:
        delta_color = "normal" if abs(delta) < 1 else ("inverse" if delta < 0 else "off")
        st.metric("VS TARGET", f"${delta:+.2f}", delta_color=delta_color)
    with m4:
        st.metric("TIME LEFT", f"{remaining // 60:02d}:{remaining % 60:02d}")
    with m5:
        st.metric("WINDOW", window_label)

    st.markdown(progress_bar(progress_pct), unsafe_allow_html=True)
    st.caption(f"Window progress · {elapsed}s elapsed / 300s")

    # ── Main content: Chart + Call panel ──
    left, right = st.columns([1.75, 1])

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-header">PRICE PATH VS TARGET</div>', unsafe_allow_html=True)

        # Simple relative chart (last ~30 closed candles + current level)
        fig = go.Figure()
        rel = df["c"] - target
        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=rel,
                mode="lines",
                name="BTC vs Target",
                line=dict(color="#00e5ff", width=2),
                fill="tozeroy",
                fillcolor="rgba(0,229,255,0.08)",
            )
        )
        fig.add_hline(y=0, line_dash="dash", line_color="#ffab00", annotation_text="TARGET")
        fig.add_hline(y=delta, line_dash="dot", line_color="#00e676" if delta >= 0 else "#ff5252")

        fig.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="#121826",
            plot_bgcolor="#0d1320",
            font_color="#c5d0dc",
            xaxis=dict(showgrid=False, zeroline=False),
            yaxis=dict(showgrid=True, gridcolor="#1e2a3a", zeroline=False, title="Δ $"),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

        # Signal inputs under chart
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("5m mom", f"{mom['r5m']:+.1f} bps")
        s2.metric("15m mom", f"{mom['r15m']:+.1f} bps")
        s3.metric("25m mom", f"{mom['r25m']:+.1f} bps")
        s4.metric("Book imb", f"{(up['imbalance']-down['imbalance'])/2:+.3f}")

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-header">OUR CALL</div>', unsafe_allow_html=True)

        if side == "UP":
            st.markdown(f'<div class="call-up">▲ UP</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="call-down">▼ DOWN</div>', unsafe_allow_html=True)

        st.markdown(
            f'<div class="big-number" style="margin:8px 0">{confidence*100:.0f}%</div>',
            unsafe_allow_html=True,
        )
        st.caption("Model confidence (heuristic)")

        # Crowd from Polymarket asks (rough implied)
        crowd_up = up["ask"] if up["ask"] is not None else 0.5
        crowd_down = down["ask"] if down["ask"] is not None else 0.5
        # Normalize roughly
        total = crowd_up + crowd_down
        if total > 0:
            crowd_up_pct = crowd_up / total * 100
            crowd_down_pct = crowd_down / total * 100
        else:
            crowd_up_pct = crowd_down_pct = 50

        st.markdown("---")
        c1, c2 = st.columns(2)
        c1.metric("Model P(UP)", f"{mom['p_up']*100:.0f}%")
        c2.metric("Crowd (ask)", f"{crowd_up_pct:.0f}% UP")

        st.markdown(
            f"""
            <div class="muted" style="margin-top:10px">
            UP ask {up['ask']:.3f} &nbsp;·&nbsp; DOWN ask {down['ask']:.3f}<br>
            Spread {up['spread']:.3f if up['spread'] else '—'}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        if already:
            st.success("PICK LOCKED for this window")
        else:
            if simulated_stake <= 0:
                st.warning("Paper balance depleted")
            else:
                if st.button("🔒 LOCK THIS PICK", type="primary", use_container_width=True):
                    created = lock_pick(
                        market, side, confidence, btc, up, down, mom, simulated_stake
                    )
                    st.success("Pick locked." if created else "Already locked.")
                    st.rerun()

        st.caption(
            f"Paper balance ${paper_balance:,.2f} · Stake ${simulated_stake:,.2f} (3% risk)"
        )
        st.markdown("</div>", unsafe_allow_html=True)

except Exception as e:
    st.error(f"Live data unavailable: {e}")
    st.info("ASTRA will not invent a pick when feeds are incomplete. Auto-refresh will retry.")

# ── Performance strip ──
st.markdown("---")
with db() as c:
    picks = pd.read_sql_query("SELECT * FROM picks ORDER BY id DESC", c)

if picks.empty:
    st.info("No picks locked yet.")
else:
    settled = picks[picks.status == "SETTLED"]
    wins = int((settled.side == settled.winner).sum()) if len(settled) else 0
    losses = len(settled) - wins
    pnl = float(settled.simulated_pnl.fillna(0).sum()) if len(settled) else 0.0
    win_rate = (wins / len(settled) * 100) if len(settled) else 0

    p1, p2, p3, p4, p5, p6 = st.columns(6)
    p1.metric("LOCKED", len(picks))
    p2.metric("SETTLED", len(settled))
    p3.metric("WINS", wins)
    p4.metric("LOSSES", losses)
    p5.metric("WIN RATE", f"{win_rate:.0f}%")
    p6.metric("SIM P/L", f"${pnl:+.2f}")

    # Last 12 rounds visual
    last12 = settled.head(12)
    if not last12.empty:
        icons = []
        for _, row in last12.iterrows():
            if row["side"] == row["winner"]:
                icons.append("✅")
            else:
                icons.append("❌")
        st.markdown(
            f"<div class='muted'>LAST {len(icons)} SETTLED &nbsp; {' '.join(icons)}</div>",
            unsafe_allow_html=True,
        )

    # Ledger + equity curve
    with st.expander("Performance ledger & equity curve", expanded=False):
        show = picks[
            [
                "locked_at",
                "side",
                "confidence",
                "btc_price",
                "up_ask",
                "down_ask",
                "status",
                "winner",
                "simulated_pnl",
            ]
        ].copy()
        show["confidence"] = (show.confidence * 100).round(1).astype(str) + "%"
        st.dataframe(show, use_container_width=True, hide_index=True)

        if len(settled):
            fig = go.Figure()
            ordered = settled.sort_values("id")
            fig.add_trace(
                go.Scatter(
                    y=ordered.simulated_pnl.fillna(0).cumsum(),
                    mode="lines+markers",
                    name="Cumulative simulated P/L",
                    line=dict(color="#00e5ff", width=2),
                    marker=dict(size=5),
                )
            )
            fig.update_layout(
                height=240,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="#0a0e17",
                plot_bgcolor="#0d1320",
                font_color="#c5d0dc",
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor="#1e2a3a"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

st.caption(
    "Chart research / education use. Independent project. Not financial or trading advice. "
    "No wallet, no private keys, no order placement. Signal is experimental."
)
