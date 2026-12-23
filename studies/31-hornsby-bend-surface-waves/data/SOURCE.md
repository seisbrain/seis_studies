# Data sources

`scripts/01_fetch.py` downloads the records into `data/hornsby-bend/`, slowly and with a generic user agent, and checks each file against the checksum that the archive publishes. They are never committed, and Python reads them with `-I`.

## `data/hornsby-bend/`: the records of the shots

Vantassel, J., Cox, B., Hubbard, P., Yust, M., & Menq, F. (2023). Active-Source, Near-Surface, Surface-Wave Measurements using Distributed Acoustic Sensing (DAS) and Traditional Geophones, in *Characterization of the NHERI@UTexas Hornsby Bend Test Site*, version 2. DesignSafe-CI. <https://doi.org/10.17603/ds2-bz52-ep82>

Fetched on 2026-12-23, without a login. `scripts/requests/files.txt` lists the 48 files (368 MB) with their sizes and SHA-512 checksums, which are those of the archive's `manifest-sha512.txt`. The archive holds 168 such files (1.2 GB). The study takes the first shot of each source at each distance on each line, and leaves the repeats out.

- Seismic Unix files, big-endian, 1 ms between samples, with 1 s before the trigger. The places along the line are in the headers (`gx`, `sx`, in mm).
- `*_geo_*`: 48 geophones, 2 m apart, in counts. They are horizontal and point along the line. The archive doesn't have the vertical ones of the same experiment.
- `*_nanzee_*`, `*_afl_*`: 196 channels, 1.02 m apart, of the two cables, in radians, which are proportional to strain. The gauge length is 2.04 m.
- `hammer_p`, `thumper_p`, `trex_p`, `trex_sl`: a sledgehammer and two vibrator trucks, the last one shaking up and down and along the line. The distance of the source to the first geophone is in the name.

Terms: [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). The results of this study contain information from this data set, which is made available under that licence.

## `BOREHOLE` in `scripts/others.py`: S and P velocities in the borehole

Copied from Table 1.1 of the "Downhole (Borehole B-1) Data Summary Report" in: Yust, M., Cox, B., Menq, F., Hubbard, P., & Vantassel, J. (2023). Active-Source, Near-Surface, Surface-Wave Measurements using Distributed Acoustic Sensing (DAS), Cone Penetration Testing (CPT), and Downhole (DH) Testing, in *Characterization of the NHERI@UTexas Hornsby Bend Test Site*, version 2. DesignSafe-CI. <https://doi.org/10.17603/ds2-6ap5-sk09>. Same terms. The borehole is 12.5 m from the first geophone, on the line, and was measured down to 21 m.

The same data set has nine cone tests. They give S velocities only through formulas made elsewhere, so the study leaves them out.

## `CURVES` and `PROFILE` in `scripts/others.py`: read from the paper's figures

Vantassel, J. P., Cox, B. R., Hubbard, P. G., & Yust, M. (2022). *Journal of Applied Geophysics*, 205, 104776. <https://doi.org/10.1016/j.jappgeo.2022.104776>, read as [arXiv:2202.04779](https://arxiv.org/abs/2202.04779), under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The paper prints no table of these numbers.

- **The curves** are the error bars of Figure 9: 154 points, 20 frequencies a decade. A script found the two caps of each bar in the figure's image (3,250 pixels wide). `velocity` is their middle and `std` half their distance. A pixel is 0.64 m/s, and the points are right to about 1 m/s.
- **The profile** is the black line of Figure 12b, the median of the paper's 1,000 profiles, at every half metre. A pixel is 1.6 m/s. Where other lines hide it (1 m, 2 to 3.5 m, 4.5 to 5 m) there is no value, and the study interpolates.
