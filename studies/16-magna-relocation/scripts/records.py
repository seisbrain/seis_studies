# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The records that the correlation takes."""


def for_correlation(records):
    """`records` without the vertical accelerometers of RBU and SAIU. seis correlates the first
    instrument by code, there the accelerometer at location 01, which is less sensitive than the
    seismometer at 02, on which the P waves were picked. (S needs the accelerometers' horizontals.)"""
    ids = records.get_channels().seed_id
    return records.select(seed_id=ids[~ids.isin(["UU.RBU.01.ENZ", "UU.SAIU.01.ENZ"])].tolist())
