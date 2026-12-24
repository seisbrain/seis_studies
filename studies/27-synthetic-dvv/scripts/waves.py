# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The waves: SPECFEM2D 8.1.0, run as it is (SEIS_BIN_DIR names the folder of its programs).

    velocities()                       S velocity of each element of the ground
    push(station, top, everywhere)     what a push down at a station moves the places of the noise sources
    path(station, top, everywhere)     the file that 01_waves.py writes these to

By reciprocity that is also how a push at each of these places moves the station.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import case

DATA = Path(__file__).resolve().parents[1] / "data"
BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))

#: What SPECFEM2D wants to have named and this study doesn't use or never changes.
PARAMETERS = """\
title = ground
SIMULATION_TYPE = 1
NOISE_TOMOGRAPHY = 0
SAVE_FORWARD = .false.
NPROC = 1
time_stepping_scheme = 1
AXISYM = .false.
P_SV = .true.
PARTITIONING_TYPE = 1
NGNOD = 4
setup_with_binary_database = 0
MODEL = default
SAVE_MODEL = default
ATTENUATION_VISCOELASTIC = .false.
ATTENUATION_VISCOACOUSTIC = .false.
ATTENUATION_f0_REFERENCE = 1.d0
N_SLS = 3
READ_VELOCITIES_AT_f0 = .true.
USE_SOLVOPT = .false.
ATTENUATION_PORO_FLUID_PART = .false.
Q0_poroelastic = 1
freq0_poroelastic = 10
UNDO_ATTENUATION_AND_OR_PML = .false.
NT_DUMP_ATTENUATION = 500
NO_BACKWARD_RECONSTRUCTION = .false.
NSOURCES = 1
force_normal_to_surface = .false.
initialfield = .false.
add_Bielak_conditions_bottom = .false.
add_Bielak_conditions_right = .false.
add_Bielak_conditions_top = .false.
add_Bielak_conditions_left = .false.
ACOUSTIC_FORCING = .false.
noise_source_time_function_type = 4
write_moving_sources_database = .false.
seismotype = 1
NTSTEP_BETWEEN_OUTPUT_SAMPLE = 1
USE_TRICK_FOR_BETTER_PRESSURE = .false.
save_ASCII_seismograms = .false.
save_binary_seismograms_single = .false.
save_binary_seismograms_double = .true.
SU_FORMAT = .false.
use_existing_STATIONS = .true.
nreceiversets = 1
anglerec = 0.d0
rec_normal_to_surface = .false.
nrec = 1
xdeb = 0.d0
zdeb = 0.d0
xfin = 0.d0
zfin = 0.d0
record_at_surface_same_vertical = .false.
save_ASCII_kernels = .false.
NTSTEP_BETWEEN_COMPUTE_KERNELS = 1
APPROXIMATE_HESS_KL = .false.
PML_BOUNDARY_CONDITIONS = .true.
NELEM_PML_THICKNESS = 4
ROTATE_PML_ACTIVATE = .false.
ROTATE_PML_ANGLE = 30.
K_MIN_PML = 1.0d0
K_MAX_PML = 1.0d0
damping_change_factor_acoustic = 0.5d0
damping_change_factor_elastic = 1.0d0
PML_PARAMETER_ADJUSTMENT = .false.
STACEY_ABSORBING_CONDITIONS = .false.
ADD_PERIODIC_CONDITIONS = .false.
PERIODIC_HORIZ_DIST = 0.d0
TOMOGRAPHY_FILE = none
read_external_mesh = .false.
mesh_file = none
nodes_coords_file = none
materials_file = none
free_surface_file = none
axial_elements_file = none
absorbing_surface_file = none
acoustic_forcing_surface_file = none
absorbing_cpml_file = none
tangential_detection_curve_file = none
NTSTEP_BETWEEN_OUTPUT_INFO = 100000000
output_grid_Gnuplot = .false.
output_grid_ASCII = .false.
OUTPUT_ENERGY = .false.
NTSTEP_BETWEEN_OUTPUT_ENERGY = 100000000
COMPUTE_INTEGRATED_ENERGY_FIELD = .false.
NTSTEP_BETWEEN_OUTPUT_IMAGES = 100000000
cutsnaps = 1.
output_color_image = .false.
imagetype_JPEG = 3
factor_subsample_image = 1.0d0
USE_CONSTANT_MAX_AMPLITUDE = .false.
CONSTANT_MAX_AMPLITUDE_TO_USE = 1.d0
POWER_DISPLAY_COLOR = 0.30d0
DRAW_SOURCES_AND_RECEIVERS = .false.
DRAW_WATER_IN_BLUE = .false.
USE_SNAPSHOT_NUMBER_IN_FILENAME = .false.
output_postscript_snapshot = .false.
imagetype_postscript = 1
meshvect = .false.
modelvect = .false.
boundvect = .false.
interpol = .false.
pointsdisp = 6
subsamp_postscript = 1
sizemax_arrows = 1.d0
US_LETTER = .false.
output_wavefield_dumps = .false.
imagetype_wavefield_dumps = 1
use_binary_for_wavefield_dumps = .false.
NUMBER_OF_SIMULTANEOUS_RUNS = 1
BROADCAST_SAME_MESH_AND_MODEL = .true.
GPU_MODE = .false.
interfacesfile = interfaces.dat
xmin = 0.d0
absorbbottom = .true.
absorbright = .true.
absorbtop = .false.
absorbleft = .true.
"""


def velocities():
    """The S velocity of each element, rows from the top down, columns along x."""
    g = case.GROUND
    nx, nz = round(g["width"] / g["element"]), round(g["depth"] / g["element"])
    rng = np.random.default_rng([case.SEED, 0])
    # white noise, coloured with the spectrum of a von Karman medium, on a ground twice as large,
    # as the coloured one repeats itself
    white = np.fft.rfft2(rng.normal(size=(2 * nz, 2 * nx)))
    kz = 2 * np.pi * np.fft.fftfreq(2 * nz, g["element"])[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(2 * nx, g["element"])[None]
    coloured = np.fft.irfft2(white * (1 + (kx**2 + kz**2) * g["size"] ** 2) ** (-(0.3 + 1) / 2), (2 * nz, 2 * nx))
    random = coloured[:nz, :nx]
    random = (random - random.mean()) / random.std() * g["spread"]
    depth = (np.arange(nz) + 0.5) * g["element"]
    mean = np.minimum(g["top"] + g["rise"] * depth, g["fastest"])
    vs = mean[:, None] * (1 + np.clip(random, -2.5 * g["spread"], 2.5 * g["spread"]))
    # the absorbing edges, 4 elements thick, go on as the ground beside them is
    vs[:, :4], vs[:, -4:], vs[-4:] = vs[:, 4:5], vs[:, -5:-4], vs[-5]
    return vs


def path(station, top=0.0, everywhere=0.0):
    return DATA / "waves" / f"{station}_{top:g}_{everywhere:g}.npy"


def band(f, low, high, slope=0.25):
    """1 from `low` to `high`, 0 beyond them by the part `slope`, and cosines between."""
    rise = np.clip((f / low - (1 - slope)) / slope, 0, 1)
    drop = np.clip(((1 + slope) - f / high) / slope, 0, 1)
    return np.sin(np.pi / 2 * rise) ** 2 * np.sin(np.pi / 2 * drop) ** 2


def slope(x, rate):
    """The derivative along the last axis, exact for waves that repeat themselves or fade out."""
    n = x.shape[-1]
    return np.fft.irfft(np.fft.rfft(x) * 2j * np.pi * np.fft.rfftfreq(n, 1 / rate), n)


def push(station, top=0.0, everywhere=0.0):
    """The vertical displacement at the places of the noise sources after a push at `station`:
    (place, time), with all frequencies of the band alike, at `rate` samples a second.

    `top` and `everywhere` are the changes of the velocities in the uppermost row of elements and
    in the whole ground.
    """
    w, g = case.WAVES, case.GROUND
    vs = velocities() * (1 + everywhere)
    vs[0] *= 1 + top
    nz, nx = vs.shape
    lead = 1.5 / w["wavelet"]
    steps = round((w["length"] + lead) / w["step"])
    rows = [f"{k + 1} 1 {g['density']} {v * g['vp_over_vs']:.12f}d0 {v:.12f}d0 0 0 9999 9999 0 0 0 0 0 0"
            for k, v in enumerate(vs.ravel())]
    where = [f"{i + 1} {i + 1} {nz - j} {nz - j} {j * nx + i + 1}" for j in range(nz) for i in range(nx)]
    text = PARAMETERS + (
        f"NSTEP = {steps}\nDT = {w['step']}d0\nNTSTEP_BETWEEN_OUTPUT_SEISMOS = {steps}\nUSER_T0 = {lead}d0\n"
        f"xmax = {g['width']}d0\nnx = {nx}\n"
        f"nbmodels = {len(rows)}\n" + "\n".join(rows) + f"\nnbregions = {len(where)}\n" + "\n".join(where) + "\n")
    source = dict(
        source_surf=".true.", xs=f"{case.STATIONS[station]}d0", zs="0.d0", source_type=1, time_function_type=1,
        name_of_source_file="none", burst_band_width="0.", f0=f"{w['wavelet']}d0", tshift="0.d0", anglesource="180.d0",
        Mxx="1.d0", Mzz="1.d0", Mxz="0.d0", factor="1.d10", vx="0.d0", vz="0.d0")
    with tempfile.TemporaryDirectory(prefix="waves-", dir=DATA) as folder:
        data = Path(folder) / "DATA"
        data.mkdir()
        (Path(folder) / "OUTPUT_FILES").mkdir()
        (data / "Par_file").write_text(text)
        (data / "SOURCE").write_text("".join(f"{k} = {v}\n" for k, v in source.items()))
        (data / "interfaces.dat").write_text(
            f"2\n2\n0 {-g['depth']}\n{g['width']} {-g['depth']}\n2\n0 0\n{g['width']} 0\n{nz}\n")
        (data / "STATIONS").write_text("".join(f"S{k:05d} AA {x} 0.0 0.0 0.0\n" for k, x in enumerate(w["sources"])))
        for program in ("xmeshfem2D", "xspecfem2D"):
            done = subprocess.run([BIN / program], cwd=folder, capture_output=True, text=True,
                                  env={**os.environ, "OMP_NUM_THREADS": "1"})
            if program == "xmeshfem2D" and not (Path(folder) / "OUTPUT_FILES" / "Database00000.bin").exists():
                raise RuntimeError(f"{program}: {done.stdout[-3000:]} {done.stderr[-2000:]}")
        files = list((Path(folder) / "OUTPUT_FILES").glob("Uz_file_double*.bin"))
        if len(files) != 1:  # it ends with exit code 0 where it refuses a run
            raise RuntimeError(f"{program}: {done.stdout[-3000:]} {done.stderr[-2000:]}")
        moved = np.fromfile(files[0]).reshape(len(w["sources"]), steps)
    return sharpened(moved, lead)


def sharpened(moved, lead):
    """The Ricker wavelet taken out, and the samples of the records in place of the program's."""
    w = case.WAVES
    ends = round(5 / w["step"])  # faded out over the last 5 s
    moved[:, -ends:] *= np.cos(np.linspace(0, np.pi / 2, ends)) ** 2
    n, m = round(2 * w["length"] / w["step"]), round(2 * w["length"] * w["rate"])
    f = np.fft.rfftfreq(m, 1 / w["rate"])
    x = (f / w["wavelet"]) ** 2
    low, full, last, high = w["band"]
    rise, drop = np.clip((f - low) / (full - low), 0, 1), np.clip((f - last) / (high - last), 0, 1)
    keep = np.sin(np.pi / 2 * rise) ** 2 * np.cos(np.pi / 2 * drop) ** 2
    flat = np.divide(keep, x * np.exp(-x), out=np.zeros(len(f)), where=f > low)
    spectra = np.fft.rfft(moved, n)[:, :len(f)] * flat * np.exp(2j * np.pi * f * lead)
    out = np.fft.irfft(spectra, m)[:, :m // 2]
    return out / np.abs(out).max()
