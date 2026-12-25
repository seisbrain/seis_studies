# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How many events of each way are false, how strict each has to be for that, and then how many of the published
new events it finds. Only counts and shares over many events are written (data/SOURCE.md)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import events as e  # noqa: E402
from case import DETECT, FEWEST, LIMITS, MAINSHOCK, OUT, SAME, STATIONS, STEPS, WAYS, known, seconds  # noqa: E402
from others import FALSE_SHARE  # noqa: E402

LEVELS = {way: LIMITS if way.startswith("authors") else STATIONS for way in WAYS}
net = e.network()

# ---- The events of each way. Nothing of the published lists is read before the choice below. ----
runs = {way: e.runs(way) for way in WAYS}


def at(way, level):
    """The events of a way at a level: the least number of stations, or the limit in deviations."""
    return {name: [e.at_level(t, level, net.time) for t in tables] for name, tables in runs[way].items()}


def false_events(r, inside=lambda t: np.ones(len(t), bool)):
    """How many events there are, and how many false ones by each of the two estimates."""
    n = {k: float(np.mean([inside(t).sum() for t in v])) for k, v in r.items()}
    return {"events": int(n["found"]), "moved_apart": round(n["moved"], 1), "reversed": int(n["reversed"]),
            "false_share": round(max(n["moved"], n["reversed"]) / n["found"], 4) if n["found"] else np.nan,
            **({"quiet_day": int(n["before"])} if "before" in n else {})}


found = {(way, level): at(way, level) for way, levels in LEVELS.items() for level in levels}
false = pd.DataFrame([{"way": way, "level": level, **false_events(r)} for (way, level), r in found.items()])
false.to_csv(OUT / "false_events.csv", index=False)
print(false.to_string())

# The loosest level at which no larger share of the events is false than the authors give for their list.
choice = {way: {f"{t:g}": float(false.level[(false.way == way) & (false.false_share <= most)].min()) for t, most in FALSE_SHARE.items()}
          for way in WAYS}
(OUT / "choice.json").write_text(json.dumps(choice, indent=1) + "\n")
print(choice)

# ---- Against the published lists ----
LISTS = {t: e.published(t) for t in FALSE_SHARE}
NEW = {t: x[~x.network].reset_index(drop=True) for t, x in LISTS.items()}


def share(hit, chance):
    """The share found, and the same without what chance finds: (found - chance) / (all - chance)."""
    n, k, luck = len(hit), int(hit.sum()), float(chance.sum())
    if n < FEWEST:
        return {"published": n}
    return {"published": n, "found": k, "by_chance": round(luck, 1), "share": round(k / n, 4),
            "share_beyond_chance": round((k - luck) / (n - luck), 4)}


def against(ours, theirs, within=SAME):
    """For each published event whether it was found, and how often chance finds it; and which of ours these are."""
    a, b = seconds(ours.time), seconds(theirs.time)
    p = e.pairs(a, b, within)
    hit, mine = np.zeros(len(b), bool), np.zeros(len(a), bool)
    hit[p[:, 1]], mine[p[:, 0]] = True, True
    return hit, e.by_chance(a, b, within), mine


rows = []
for t, theirs in NEW.items():
    days = theirs.template_of_the_days.to_numpy()
    for (way, level), r in found.items():
        hit, luck, mine = against(r["found"][0], theirs)
        rows.append({"list": t, "way": way, "level": level, "chosen": choice[way][f"{t:g}"] == level, "events": len(mine),
                     "false_share": false_events(r)["false_share"], **share(hit, luck), "not_published": int((~mine).sum()),
                     "share_template_of_the_days": share(hit[days], luck[days])["share_beyond_chance"],
                     "share_other_template": share(hit[~days], luck[~days])["share_beyond_chance"]})
curve = pd.DataFrame(rows)
curve.to_csv(OUT / "found.csv", index=False)
print(curve[curve.chosen].to_string())

theirs, matching, by_time, by_size = NEW[12.0], [], [], []
hours = lambda t: ((t.time - MAINSHOCK) / pd.Timedelta("1h")).to_numpy()  # noqa: E731
for way in WAYS:
    level = choice[way]["12"]
    r = found[way, level]
    for within in (SAME / 2, SAME, SAME * 2):
        hit, luck, _ = against(r["found"][0], theirs, within)
        matching.append({"way": way, "level": level, "within_s": within, **share(hit, luck)})
    hit, luck, mine = against(r["found"][0], theirs)
    for low, high in zip(STEPS[:-1], STEPS[1:], strict=True):
        inside = lambda t, low=low, high=high: (hours(t) >= low) & (hours(t) < high)  # noqa: E731
        i = inside(theirs)
        # Of the two estimates of false events only this one can tell when: reversed records run backwards.
        n = false_events(r, inside)
        by_time.append({"way": way, "level": level, "from_h": low, "to_h": high, **share(hit[i], luck[i]),
                        "events": n["events"], "moved_apart": n["moved_apart"], "network": int(inside(net).sum())})
    for low, high in ((-3, 0.0), (0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 5)):
        i = theirs.magnitude.between(low, high, inclusive="left").to_numpy()
        by_size.append({"way": way, "level": level, "from": low, "to": high, **share(hit[i], luck[i])})
pd.DataFrame(matching).to_csv(OUT / "matching.csv", index=False)
pd.DataFrame(by_time).to_csv(OUT / "by_time.csv", index=False)
pd.DataFrame(by_size).to_csv(OUT / "by_magnitude.csv", index=False)

# ---- The network's events, each half found with the templates of the other. The events that made the templates
# are taken out of what each way finds before the two are compared, or they would count as chance. ----
trained, rows = [known(h).origins.query("preferred") for h in (0, 1)], []
halves = [frozenset(o.event_id) for o in trained]
for way in WAYS:
    level = choice[way]["12"]
    both = [e.runs(way, half=(h, halves[h])) for h in (0, 1)]
    if None in both:
        continue
    both = [e.at_level(r["found"][0], level, o.time) for r, o in zip(both, trained, strict=True)]
    for least in (0, STATIONS[2]):
        hits, lucks = [], []
        for h in (0, 1):
            hit, luck, _ = against(both[h], net[net.event_id.isin(halves[1 - h]) & (net.picked >= least)])
            hits.append(hit), lucks.append(luck)
        rows.append({"way": way, "level": level, "picked_at_least": least, **share(np.concatenate(hits), np.concatenate(lucks))})
pd.DataFrame(rows).to_csv(OUT / "halves.csv", index=False)
print(pd.DataFrame(rows).to_string())

pd.DataFrame([{"list": t, "events": len(x), "network": int(x.network.sum()), "new": int((~x.network).sum()),
               "new_relocated": int(x.relocated[~x.network].sum()),
               "new_with_a_template_of_the_days": int((x.template_of_the_days & ~x.network).sum()),
               "network_lists": len(net)} for t, x in LISTS.items()]).to_csv(OUT / "published_counts.csv", index=False)

# Who made the network's picks at the stations of this study: people (manual) or its system (automatic)
picks = known().picks
use = np.where(picks.station.isin([s.split(".")[1] for s in DETECT]), "detect", "kept out")
picks.groupby([use, "phase_hint", "evaluation_mode"]).size().rename_axis(["stations", "phase", "made"]).rename("picks").to_csv(OUT / "network_picks.csv")
