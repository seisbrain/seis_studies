# Data

The earthquakes, stations and records of the study are made by the scripts. One thing is downloaded: records of real earthquakes, which say how strong the scattered waves have to be.

- `basis.npz` (`scripts/01_greens.py`): the ground's displacement at each station, from each place and depth, for the basic sources, by the original hspec96 of Computer Programs in Seismology 3.30 (MIT licence), as seis vendors it.
- `lahabra/` (`scripts/00_fetch_records.py`): from the SCEDC FDSN web services, for 2014-03-29T03:00 to 07:00 in 33.82–34.02° N, 118.04–117.84° W, `scsn_events.xml`, the SCSN events with the analysts' picks, and `waveforms.mseed`, the HH records of the 16 CI stations with the most P picks. The same records as in study 19.

The noise follows the noise models of Peterson (1993), as ObsPy has them. Records are made anew in each run and not kept.

Terms: SCEDC data are open, with acknowledgement: cite SCEDC (doi:10.7909/C3WD3XH1) and SCSN, CI (doi:10.7914/SN/CI).
