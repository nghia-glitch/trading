"""Download an official Vietnam market index (VN30 or VN-Index) via vnstock
and write it to a CSV with `date,close` columns that the project's benchmark
loader can read.

Usage:
    python fetch_official_benchmark.py                   # default: VN30 -> data/raw/VN30_INDEX.csv
    python fetch_official_benchmark.py --symbol VNINDEX  # VN-Index -> data/raw/VNINDEX.csv
    python fetch_official_benchmark.py --start 2010-01-01 --end 2025-12-31

After it succeeds, point the project's benchmark at the file:

    # config/settings.yaml
    benchmark:
      type: "official_index"
      official_file: "data/raw/VN30_INDEX.csv"
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

import pandas as pd

# Force UTF-8 stdout so vnstock's Vietnamese log lines don't crash cp1252 on Windows.
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _fetch(symbol: str, start: str, end: str, source: str) -> pd.DataFrame:
    """One attempt against a specific vnstock source. Empty DataFrame on failure."""
    buf_out, buf_err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            from vnstock import Vnstock
            stock = Vnstock().stock(symbol=symbol, source=source)
            df = stock.quote.history(start=start, end=end, interval="1D")
    except Exception as e:
        print(f"  source={source}: {e}")
        return pd.DataFrame()
    return df if df is not None else pd.DataFrame()


def fetch_index(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Try VCI first, then TCBS. Returns a DataFrame with at least date+close."""
    print(f"Fetching {symbol} from {start} to {end} ...")
    for src in ("VCI", "TCBS"):
        df = _fetch(symbol, start, end, src)
        if not df.empty:
            print(f"  -> got {len(df)} rows from {src}")
            return df
    return pd.DataFrame()


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce vnstock's frame to the project's required schema: date, close."""
    df = df.copy()
    df.columns = [c.lower().strip() for c in df.columns]
    rename_map = {"time": "date", "trading_date": "date", "tradingdate": "date"}
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    if "date" not in df.columns or "close" not in df.columns:
        raise SystemExit(f"vnstock response missing 'date' or 'close'; got columns: {list(df.columns)}")
    out = df[["date", "close"]].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    p.add_argument("--symbol", default="VN30",
                   help="Index symbol. Use VN30 for the VN30 index, VNINDEX for VN-Index.")
    p.add_argument("--start", default="2009-01-01")
    p.add_argument("--end", default="2099-12-31")
    p.add_argument("--out", default=None,
                   help="Output CSV path. Defaults to data/raw/<SYMBOL>_INDEX.csv.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    out_path = (Path(args.out).resolve() if args.out else
                project_root / "data" / "raw" / f"{args.symbol}_INDEX.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = fetch_index(args.symbol, args.start, args.end)
    if raw.empty:
        print(f"\nFAILED: no data returned for {args.symbol}.")
        print("Possible causes: vnstock symbol mismatch (try VNINDEX vs ^VNINDEX), "
              "transient network issue, or the data source dropped this index.")
        return 1

    out = normalise(raw)
    out.to_csv(out_path, index=False)
    print(f"\nWrote {len(out)} rows to {out_path}")
    print("First 3 rows:")
    print(out.head(3).to_string(index=False))
    print("Last 3 rows:")
    print(out.tail(3).to_string(index=False))
    print("\nNext step: set this in config/settings.yaml:")
    print("  benchmark:")
    print("    type: \"official_index\"")
    print(f"    official_file: \"{out_path.relative_to(project_root).as_posix()}\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
