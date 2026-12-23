# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Magnitudes and source parameters (seis.source): ML from Wood-Anderson amplitudes, and
S-wave spectral Mw, corner frequency and Brune stress drop, against the SCSN ML/Mw."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, time
import numpy as np, pandas as pd
from seis import source
from common import (
    OUT,
    ROOT,
    batches,
    comcat_id,
    hk_model,
    inventory,
    load_tables,
    plot_data,
    tapered,
    without_clipped,
)

inv = inventory()
model = hk_model()

cat = load_tables(sys.argv[1] if len(sys.argv) > 1 else "tables_hypo")
requested = pd.read_csv(ROOT / "data/waveform_requests/events.csv").set_index(
    "event_id"
)
record_starts = pd.to_datetime(requested.time).dt.tz_localize(None) - pd.Timedelta(
    "10s"
)
mag_rows, fit_rows = [], []
count = bad_count = 0
# Records whose every sample lies beyond this many counts sit at the digitizer's rail. clipped_traces
# looks for flat tops and passes them; they stay in, and the summary says what they do.
RAIL = 7.9e6
railed = set()
response_seconds = 0.0
for ids, raw in batches():
    count += int(raw.get_channels().n_records.sum())
    flags = source.clipped_traces(raw)
    bad_count += int(flags.clipped.sum())
    starts = record_starts.loc[ids]
    for patch in raw:
        lowest = np.abs(patch.data).min(axis=-1)
        event = (starts - patch.get_array("time")[0]).abs().idxmin()
        for station, channel in zip(
            np.asarray(patch.get_array("station"))[lowest > RAIL],
            np.asarray(patch.get_array("channel"))[lowest > RAIL],
        ):
            railed.add((event, str(station), str(channel)))
    st = without_clipped(raw, flags)
    start = time.time()
    vel = (
        tapered(st.detrend("time"))
        .remove_response(
            inv, output="VEL", pre_filt=(0.2, 0.4, 40.0, 45.0), water_level=60
        )
        .load()
    )
    response_seconds += time.time() - start
    sub = cat.select(ids)
    wa = source.wood_anderson(vel)
    mag_rows.append(source.local_magnitudes(sub, inv, wa).magnitudes)
    spec = source.spectra(sub, vel)
    fit_rows.append(source.fit_spectra(sub, inv, model, spec))
    del st, vel, wa, spec
mags = pd.concat(mag_rows, ignore_index=True)
fits = pd.concat(fit_rows, ignore_index=True)
params = source.source_parameters(fits)
fits.to_pickle(OUT / "source_fits.pkl")
params.to_pickle(OUT / "source_params.pkl")
mags.to_pickle(OUT / "source_magnitudes.pkl")

# ---- comparisons with the SCSN magnitudes
scsn = cat.magnitudes.set_index("event_id")
scsn = scsn[scsn.magnitude_type.isin(["Ml", "ML", "Mw"])]
scsn_ml = scsn.mag[~scsn.index.duplicated()]
ml = mags[
    mags.method_id.astype(str).str.contains("seis", na=False)
    & (mags.magnitude_type == "ML")
].set_index("event_id")
mlj = pd.DataFrame(
    {
        "ml": ml.mag,
        "ml_unc": ml.mag_errors_uncertainty
        if "mag_errors_uncertainty" in ml
        else ml.get("uncertainty"),
        "n": ml.station_count,
        "scsn": scsn_ml,
    }
).dropna(subset=["ml", "scsn"])
d = mlj.ml - mlj.scsn
good = (
    params[(params.mw_count >= 3)].set_index("event_id")
    if "mw_count" in params
    else params.set_index("event_id")
)
mw = pd.DataFrame(
    {
        "mw": good.mw,
        "fc": good.fc,
        "sd": good.stress_drop,
        "n": good.mw_count if "mw_count" in good else np.nan,
        "scsn": scsn_ml,
    }
).dropna(subset=["mw", "scsn"])
fit = np.polyfit(mw.scsn, mw.mw, 1)
m0 = 10 ** (1.5 * mw.mw + 9.1)
res = {
    "response_seconds": response_seconds,
    "raw_traces": count,
    "flagged": bad_count,
    "ml": {
        "n": len(mlj),
        "median_diff": float(d.median()),
        "mad": float((d - d.median()).abs().median()),
        "mean_diff": float(d.mean()),
        "std": float(d.std()),
        "stations_median": float(mlj.n.median()),
    },
    "mw": {
        "n_events": len(mw),
        "mw_minus_scsn_median": float((mw.mw - mw.scsn).median()),
        "slope_mw_vs_ml": float(fit[0]),
        "intercept": float(fit[1]),
        "stress_drop_MPa_median": float(mw.sd.median() / 1e6),
        "stress_drop_MPa_iqr": [
            float(mw.sd.quantile(0.25) / 1e6),
            float(mw.sd.quantile(0.75) / 1e6),
        ],
        "fc_Hz_median": float(mw.fc.median()),
    },
    "fits_status": fits.status.value_counts().to_dict(),
}
# what the railed records do: the spectral fits of their stations, and the events without those fits
at_rail = pd.Series(
    [(e, s) in {r[:2] for r in railed} for e, s in zip(fits.event_id, fits.station)],
    index=fits.index,
)
without = source.source_parameters(fits[~at_rail]).set_index("event_id")
without = without[without.mw_count >= 3]
changed = (good.mw - without.mw.reindex(good.index)).abs()
res["railed"] = {
    "counts_beyond": RAIL,
    "records": len(railed),
    "channels": sorted({f"{s}.{c}" for _, s, c in railed}),
    "fits": int(at_rail.sum()),
    "good_fits": int((at_rail & (fits.status == 0)).sum()),
    "events_with_mw_without_them": len(without),
    "largest_mw_change_without_them": float(changed.max()),
    "fc_Hz_median_without_them": float(without.fc.median()),
    "stress_drop_MPa_median_without_them": float(without.stress_drop.median() / 1e6),
}
big = mw[mw.scsn >= 2.0]
res["mw"]["M>=2"] = {
    "n": len(big),
    "mw_minus_scsn_median": float((big.mw - big.scsn).median()),
    "stress_drop_MPa_median": float(big.sd.median() / 1e6),
}
for eid in mw.index:
    if comcat_id(eid) == "ci41492064":
        res["mw"]["ci41492064 (Mw 3.59 TMTS)"] = {
            "mw": float(mw.mw[eid]),
            "fc": float(mw.fc[eid]),
            "stress_drop_MPa": float(mw.sd[eid] / 1e6),
        }
print(json.dumps(res, indent=1))
json.dump(res, open(OUT / "source_summary.json", "w"), indent=1)

plot_data(
    "magnitudes_source",
    ml=[mlj.scsn, mlj.ml],
    diff=d.median(),
    mw=[mw.scsn, mw.mw],
    fit=fit,
    corner=[m0, mw.fc, np.log10(mw.sd)],
)
