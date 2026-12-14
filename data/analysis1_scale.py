"""Analysis 1 - Data scale characterisation.

Evidence that a single F1 race session is a big-data problem:
volume (rows), size (MB), velocity (Hz), variety (channels).
"""
from pathlib import Path

import fastf1
import pandas as pd

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(CACHE)

YEAR, GP, SESSION = 2024, 'Silverstone', 'R'

s = fastf1.get_session(YEAR, GP, SESSION)
s.load(telemetry=True)

per_driver = []
for drv in s.drivers:
    laps = s.laps.pick_drivers(drv)
    if laps.empty:  # driver absent from the timing data
        continue
    t = laps.get_telemetry()
    if t.empty:
        continue
    # Sampling rate for THIS driver, not just whichever one the loop ends on.
    dt = t['Date'].diff().dt.total_seconds().median()
    per_driver.append({
        'driver': s.get_driver(drv)['Abbreviation'],
        'number': drv,
        'rows': len(t),
        'mb': t.memory_usage(deep=True).sum() / 1e6,
        'hz': 1 / dt if dt and dt > 0 else float('nan'),
        'channels': len(t.columns),
    })

df = pd.DataFrame(per_driver)

rows = int(df['rows'].sum())
size = df['mb'].sum()
hz = df['hz'].median()          # median across drivers, robust to bad feeds
channels = int(df['channels'].mode()[0])

print(f"\n=== Analysis 1: {YEAR} {GP} {SESSION} ===")
print(f"{rows:,} rows | {size:.0f} MB | {hz:.1f} Hz | {channels} channels")
print(f"drivers with telemetry: {len(df)} of {len(s.drivers)}")
print(f"\nper-driver rows: min {df['rows'].min():,} | "
      f"median {int(df['rows'].median()):,} | max {df['rows'].max():,}")
print(f"sampling rate spread: {df['hz'].min():.1f} - {df['hz'].max():.1f} Hz")

print("\nchannels:")
print("  " + ", ".join(t.columns))

out = Path(__file__).resolve().parent / "analysis1_per_driver.csv"
table = df.sort_values('rows', ascending=False)
try:
    table.to_csv(out, index=False)
    print(f"\nwrote {out.name}")
except PermissionError:
    # Windows: Excel holds an exclusive lock while the file is open.
    alt = out.with_name(f"{out.stem}_new.csv")
    table.to_csv(alt, index=False)
    print(f"\n{out.name} is LOCKED (close it in Excel) - wrote {alt.name} instead")
