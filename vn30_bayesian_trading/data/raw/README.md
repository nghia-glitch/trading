# Raw data fallback

If `vnstock` is unavailable or unreliable, drop CSV files here named `<TICKER>.csv` with these columns:

```
date,ticker,open,high,low,close,volume
```

`date` must be parseable (e.g. `2024-03-15`), `volume` in shares. The loader auto-detects these files when the configured source returns empty.
