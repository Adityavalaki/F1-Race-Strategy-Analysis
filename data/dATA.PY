from pathlib import Path

import fastf1

# Cache lives next to this script, so it works no matter where you run from.
CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(CACHE)

s = fastf1.get_session(2024, 'Silverstone', 'R')
s.load(telemetry=True)

rows, mb, channels, counted = 0, 0, 0, 0
for drv in s.drivers:
    laps = s.laps.pick_drivers(drv)
    if laps.empty:  # some drivers have no laps in the timing data
        print("skipping driver", drv, "- no laps")
        continue
    t = laps.get_telemetry()
    rows += len(t)
    mb += t.memory_usage(deep=True).sum() / 1e6
    channels = len(t.columns)
    counted += 1

print("drivers counted:", counted)
print("rows one race:", rows)
print("size MB:", round(mb, 1))
print("channels:", channels)
