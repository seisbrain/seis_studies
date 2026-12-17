#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Fetch the catalog (see data/SOURCE.md). Skips the download when the file exists.
set -euo pipefail
cd "$(dirname "$0")/../data"
UA='generic-research-client/1.0'
[ -s catalog.csv ] || curl -sS -A "$UA" -o catalog.csv \
  "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2025-01-01&endtime=2026-01-01&minlatitude=35.5&maxlatitude=36.0&minlongitude=-117.7&maxlongitude=-117.0&orderby=time-asc"
