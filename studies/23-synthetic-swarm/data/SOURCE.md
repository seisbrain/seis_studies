# Data

Everything here is made by the scripts; nothing is downloaded, and no real earthquake or station is in it. All settings are in `scripts/case.py`.

- `etas/<draw>.csv` (`scripts/01_swarm.py`): times, magnitudes and parents of the events of each swarm, by the program [etas](https://github.com/lmizrahi/etas) 4.1.0 (`scripts/etas_catalog.py`). Its places are not used, as it knows no faults.
- `results/truth.csv` (the same script): these events with their places on two planes, their mechanisms and corner frequencies.
- `waves/<draw>.npz` (`scripts/02_records.py`, `scripts/waves.py`): the ground motion of each event at each station, by the original program QSEIS 2006a, one run for each event with its own depth and distances. Nothing is interpolated between events.
- `records/<draw>/<day>-<station>.mseed`: two days of counts at 8 stations, 50 samples a second: the day before the swarm and that of it. `records/00` is draw 1 with a tenth of the noise, for the baseline. Written by ObsPy.
- `stations.xml`: the stations with their response. Written by ObsPy.
- `catalogs/` (`scripts/04_catalogs.py`): the catalogs that seis makes, one table for each draw.

## The swarm

- **Times and magnitudes**: a background of 400 events a day and 0.5 direct aftershocks for each event, both on average, b = 1, magnitudes from -0.4 on. `etas` cuts off what falls after the day.
- **Places**: a background event is on the main fault (300 m by 300 m, strike 30°, dip 65°, 6 km deep) with a chance of 70 %, else on a second one (350 m by 250 m, strike 110°, dip 80°) 600 m away and 800 m higher. An aftershock is within some source radii of its parent on the same fault, or anywhere on it where there is no room. With a chance of 15 % an event repeats an earlier one instead: same place, same mechanism.
- **Sources**: double couples along the faults, with 7° of scatter in strike, dip and rake; Brune's spectrum with a stress drop of 3 MPa, scatter a factor of 1.6. The moment is 10^(M + 10) N m: one unit of magnitude is a factor of ten in amplitude, as for local magnitudes of small events.

## The noise

Swell at 0.2 Hz, and from 1 Hz on the noise of people, which is three times as loud at 13 h as at 1 h, with bursts of 3 to 20 s. One station (S06) is about six times as noisy as the others; one (S05) has a gap of four hours during the swarm. The digitizer's filter lets pass what is below 20 Hz and, as many real ones, rings a little before sharp onsets.

## Checks of the waves

`scripts/00_check_waves.py` compares QSEIS as it is used here with two things that know nothing of it (`results/waves_check.json`). The study stops if a correlation is below 0.995.

| Against | Correlation | Largest difference, of the peak |
|---|---|---|
| The exact solution in a rock without layers, at 5, 12 and 29 km | 0.9999, 0.9998, 1.0000 | 2.0, 2.0, 1.2 % |
| hspec96 of Computer Programs in Seismology, in the layers of the study without their attenuation, at the same distances | 0.9997, 0.9995, 0.9980 | 1.9, 2.5, 5.9 % |
