# ASTRA BTC 5M v3 — Pick Locking

ASTRA is now a pick-locking and paper-performance dashboard. It does not submit Polymarket orders or connect to a wallet.

## Behavior
- Evaluates the current Polymarket BTC Up/Down 5-minute market.
- Uses completed Binance BTCUSDT 1-minute candles and current Polymarket order books.
- Produces exactly one directional pick (UP or DOWN) whenever the required data is available.
- Locks one pick per market and never overwrites it.
- Tracks settled wins/losses and a simulated P/L ledger using a $3 paper stake.
- Never places a real trade.

## Important limitation
The displayed score is an experimental heuristic, not a calibrated probability. Binance BTCUSDT is a proxy feed and may differ from the Chainlink reference used by a market's resolution rules. Resolution parsing is best-effort against Gamma market outcome prices. Verify market rules and settlement results independently before relying on the ledger. A data outage prevents a valid pick; the app does not fabricate market data.

## Run locally
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The database is created automatically as `astra_picks.sqlite3`. Set `ASTRA_DB_PATH` to change its location.

## Safety
No private key, API credentials, wallet, or order execution is used in this version.
