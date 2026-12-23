import os, json, time, sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from streamlit_autorefresh import st_autorefresh

load_dotenv()
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
# Public Coinbase Exchange candles endpoint; granularity=300 means 5 minutes.
COINBASE = "https://api.exchange.coinbase.com"
BTC_PRODUCT = "BTC-USD"
CANDLE_SECONDS = 300
MAX_RISK_PCT = 0.03
DB = Path(os.getenv("ASTRA_DB_PATH", "astra_picks.sqlite3"))
STARTING_BALANCE = 100.0
REFRESH_MS = 5000

st.set_page_config(page_title="ASTRA | BTC 5M Pick Desk", page_icon="◉", layout="wide")
st.markdown("""
<style>
.stApp{background:#080b0d;color:#eef1f3}
.block-container{padding-top:1.1rem;max-width:1500px}
[data-testid="stMetric"]{background:#11191e;border:1px solid #26343c;padding:12px;border-radius:12px}
.panel{background:#11191e;border:1px solid #26343c;border-radius:14px;padding:16px}
.muted{color:#9aa8af;font-size:12px;letter-spacing:1px}
</style>""", unsafe_allow_html=True)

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
                     headers={"User-Agent":"ASTRA-BTC5M/3.0"})
    r.raise_for_status()
    return r.json()

def current_market():
    start = int(time.time()) // 300 * 300
    events = get_json(f"{GAMMA}/events", {"slug":f"btc-updown-5m-{start}"})
    if not events:
        raise RuntimeError("Current BTC 5-minute market not found.")
    event = events[0]
    markets = event.get("markets") or []
    if not markets:
        raise RuntimeError("Market event has no market.")
    m = markets[0]
    tokens, outcomes = m.get("clobTokenIds", []), m.get("outcomes", [])
    if isinstance(tokens, str): tokens = json.loads(tokens)
    if isinstance(outcomes, str): outcomes = json.loads(outcomes)
    mapping = {str(o).strip().lower():str(t) for o,t in zip(outcomes,tokens)}
    if "up" not in mapping or "down" not in mapping:
        raise RuntimeError(f"Unable to verify UP/DOWN token mapping: {outcomes}")
    return {"slug":event.get("slug"),"title":event.get("title") or m.get("question"),
            "start":start,"end":start+300,"up":mapping["up"],"down":mapping["down"]}

def book(token):
    d = get_json(f"{CLOB}/book", {"token_id":token})
    bids = sorted(d.get("bids",[]),key=lambda x:float(x["price"]),reverse=True)
    asks = sorted(d.get("asks",[]),key=lambda x:float(x["price"]))
    bid = float(bids[0]["price"]) if bids else None
    ask = float(asks[0]["price"]) if asks else None
    bs = sum(float(x["size"]) for x in bids[:5])
    ass = sum(float(x["size"]) for x in asks[:5])
    return {"bid":bid,"ask":ask,"spread":ask-bid if bid is not None and ask is not None else None,
            "imbalance":(bs-ass)/(bs+ass) if bs+ass else 0.0}

@st.cache_data(ttl=15, show_spinner=False)
def candles():
    """Fetch completed BTC-USD five-minute candles from Coinbase Exchange."""
    raw = get_json(
        f"{COINBASE}/products/{BTC_PRODUCT}/candles",
        {"granularity": CANDLE_SECONDS},
    )
    if not isinstance(raw, list) or not raw:
        raise RuntimeError("Coinbase returned no BTC candle data.")

    # Coinbase rows: [timestamp, low, high, open, close, volume].
    d = pd.DataFrame(raw, columns=["t", "l", "h", "o", "c", "v"])
    for col in ["o", "h", "l", "c", "v"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["t"] = pd.to_numeric(d["t"], errors="coerce")
    d = d.dropna(subset=["t", "o", "h", "l", "c", "v"])
    d = d.sort_values("t").drop_duplicates("t").reset_index(drop=True)

    # Exclude the still-forming candle so signals use closed five-minute bars.
    current_bucket = int(time.time()) // CANDLE_SECONDS * CANDLE_SECONDS
    d = d[d["t"] < current_bucket].copy()
    if len(d) < 6:
        raise RuntimeError(
            f"Only {len(d)} completed five-minute candles received; at least 6 are needed."
        )
    d["time"] = pd.to_datetime(d["t"], unit="s", utc=True)
    return d.tail(30).reset_index(drop=True)


def prediction(df, up, down):
    close = df.c.to_numpy(dtype=float)
    # Each candle is 5 minutes: horizons are 5m, 15m and 25m.
    r5m = (close[-1] / close[-2] - 1) * 10000
    r15m = (close[-1] / close[-4] - 1) * 10000
    r25m = (close[-1] / close[-6] - 1) * 10000
    ef = pd.Series(close).ewm(span=5).mean().iloc[-1]
    es = pd.Series(close).ewm(span=13).mean().iloc[-1]
    trend = 1 if ef >= es else -1
    imbalance = (up["imbalance"] - down["imbalance"]) / 2
    score = (
        .36 * np.tanh(r5m / 5)
        + .30 * np.tanh(r15m / 9)
        + .22 * np.tanh(r25m / 14)
        + .08 * trend
        + .12 * imbalance
    )
    p_up = float(np.clip(.5 + .34 * score, .02, .98))
    side = "UP" if p_up >= .5 else "DOWN"
    return side, max(p_up, 1 - p_up), {
        "r5m": float(r5m), "r15m": float(r15m),
        "r25m": float(r25m), "p_up": p_up,
    }


def current_paper_balance():
    with db() as c:
        settled_pnl = c.execute(
            "SELECT COALESCE(SUM(simulated_pnl), 0) FROM picks WHERE status='SETTLED'"
        ).fetchone()[0]
    return max(0.0, STARTING_BALANCE + float(settled_pnl or 0.0))


def lock_pick(m, side, confidence, btc, up, down, mom, stake):
    with db() as c:
        cur = c.execute("""INSERT OR IGNORE INTO picks
        (market_slug,market_title,market_start,market_end,locked_at,side,confidence,
         btc_price,up_ask,down_ask,momentum_5m,momentum_15m,momentum_25m,status,simulated_stake)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,'LOCKED',?)""",
        (m["slug"], m["title"], m["start"], m["end"],
         datetime.now(timezone.utc).isoformat(), side, confidence, btc,
         up["ask"], down["ask"], mom["r5m"], mom["r15m"], mom["r25m"], stake))
        c.commit()
        return cur.rowcount == 1


def resolve():
    with db() as c:
        rows=c.execute("SELECT market_slug,side,simulated_stake,up_ask,down_ask FROM picks WHERE status='LOCKED' AND market_end < ?",(int(time.time()),)).fetchall()
    for slug,side,stake,up_ask,down_ask in rows:
        try:
            events=get_json(f"{GAMMA}/events",{"slug":slug})
            if not events: continue
            markets=events[0].get("markets") or []
            if not markets: continue
            m=markets[0]
            if not m.get("closed"): continue
            outcomes=m.get("outcomes",[])
            prices=m.get("outcomePrices",[])
            if isinstance(outcomes,str): outcomes=json.loads(outcomes)
            if isinstance(prices,str): prices=json.loads(prices)
            values={str(o).upper():float(p) for o,p in zip(outcomes,prices)}
            winner=next((k for k,v in values.items() if k in ("UP","DOWN") and v>=.99),None)
            if winner not in ("UP","DOWN"): continue
            won=winner==side
            entry=up_ask if side=="UP" else down_ask
            # Simulated binary-share P/L at captured ask; no actual order is placed.
            pnl=(stake/entry)*(1-entry) if won and entry and entry>0 else (-stake if not won else 0.0)
            with db() as c:
                c.execute("UPDATE picks SET status='SETTLED',winner=?,simulated_pnl=?,resolution_json=? WHERE market_slug=? AND status='LOCKED'",
                          (winner,pnl,json.dumps(values),slug))
                c.commit()
        except Exception:
            continue

st_autorefresh(interval=REFRESH_MS,key="astra_refresh")
st.title("◉ ASTRA BTC 5M")
st.caption("PICK-LOCKING DESK  •  5-MINUTE BTC DATA  •  PAPER TRACKING ONLY")
resolve()

try:
    market=current_market()
    df=candles()
    up, down = book(market["up"]), book(market["down"])
    if up["ask"] is None or down["ask"] is None:
        raise RuntimeError("Polymarket UP/DOWN ask prices are unavailable.")
    side, confidence, mom = prediction(df, up, down)
    btc = float(df.c.iloc[-1])
    paper_balance = current_paper_balance()
    simulated_stake = round(paper_balance * MAX_RISK_PCT, 2)
    if simulated_stake <= 0:
        raise RuntimeError("Paper balance is depleted; no further simulated stake is available.")
    remaining=max(0,market["end"]-int(time.time()))
    already=False
    with db() as c:
        already=c.execute("SELECT 1 FROM picks WHERE market_slug=?",(market["slug"],)).fetchone() is not None
    st.markdown('<div class="panel"><span class="muted">CURRENT MARKET</span>',unsafe_allow_html=True)
    st.subheader(market["title"] or market["slug"])
    a,b,c1,d=st.columns(4)
    a.metric("BTC / USD",f"${btc:,.2f}")
    b.metric("TIME LEFT",f"{remaining//60:02d}:{remaining%60:02d}")
    c1.metric("UP ASK",f"{up['ask']:.3f}" if up["ask"] is not None else "N/A")
    d.metric("DOWN ASK",f"{down['ask']:.3f}" if down["ask"] is not None else "N/A")
    st.markdown("</div>",unsafe_allow_html=True)
    st.markdown("### ASTRA prediction")
    st.caption(f"Paper balance: ${paper_balance:,.2f}  •  Simulated stake: ${simulated_stake:,.2f} (3% max risk)")
    left,right=st.columns([1.2,1])
    with left:
        st.markdown(f"## {'🟢 UP ↑' if side=='UP' else '🔴 DOWN ↓'}")
        st.metric("Model score (unvalidated)",f"{confidence*100:.1f}%")
        st.caption("This is a heuristic score, not a proven probability or guaranteed edge.")
        if already:
            st.success("PICK LOCKED for this market. ASTRA will not overwrite it.")
        else:
            if st.button("🔒 LOCK THIS PICK",type="primary",use_container_width=True):
                created=lock_pick(market,side,confidence,btc,up,down,mom,simulated_stake)
                st.success("Pick locked." if created else "This market already has a locked pick.")
                st.rerun()
    with right:
        st.markdown("**Signal inputs**")
        st.write(f"5-minute momentum: `{mom['r5m']:+.2f} bps`")
        st.write(f"15-minute momentum: `{mom['r15m']:+.2f} bps`")
        st.write(f"25-minute momentum: `{mom['r25m']:+.2f} bps`")
        st.write(f"UP book imbalance: `{up['imbalance']:+.3f}`")
        st.write(f"DOWN book imbalance: `{down['imbalance']:+.3f}`")
except Exception as e:
    st.error(f"Live market data unavailable: {e}")
    st.info("ASTRA will not invent a pick when required market data or outcome mapping is unavailable. Refresh and retry when feeds recover.")

with db() as c:
    picks=pd.read_sql_query("SELECT * FROM picks ORDER BY id DESC",c)
st.divider()
st.subheader("Performance ledger")
if picks.empty:
    st.info("No picks locked yet. ASTRA will choose UP or DOWN as soon as valid market data is available.")
else:
    settled=picks[picks.status=="SETTLED"]
    wins=int((settled.side==settled.winner).sum())
    losses=len(settled)-wins
    pnl=float(settled.simulated_pnl.fillna(0).sum())
    x1,x2,x3,x4,x5=st.columns(5)
    x1.metric("LOCKED PICKS",len(picks))
    x2.metric("PAPER BALANCE",f"${current_paper_balance():,.2f}")
    x3.metric("WINS",wins)
    x4.metric("LOSSES",losses)
    x5.metric("WIN RATE",f"{wins/len(settled)*100:.1f}%" if len(settled) else "—")
    st.metric("SIMULATED P/L", f"${pnl:+.2f}")
    show=picks[["locked_at","side","confidence","btc_price","up_ask","down_ask","status","winner","simulated_pnl"]].copy()
    show["confidence"]=(show.confidence*100).round(1).astype(str)+"%"
    st.dataframe(show,use_container_width=True,hide_index=True)
    if len(settled):
        fig=go.Figure()
        ordered=settled.sort_values("id")
        fig.add_trace(go.Scatter(y=ordered.simulated_pnl.fillna(0).cumsum(),mode="lines+markers",name="Cumulative simulated P/L"))
        fig.update_layout(height=260,margin=dict(l=10,r=10,t=25,b=10),paper_bgcolor="#080b0d",plot_bgcolor="#080b0d",font_color="#eef1f3")
        st.plotly_chart(fig,use_container_width=True)
st.caption("No wallet connection, no private keys, and no order placement. Each pick uses a simulated stake capped at 3% of the current paper balance. The signal model is experimental and must be validated against a large sample.")
