# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch the 48 records from DesignSafe into data/hornsby-bend/ (368 MB; files that are there stay).

No login is needed. The site hands out a link for each file to whoever has its session cookie. The
checksums in scripts/requests/files.txt are those of the archive's own manifest-sha512.txt.
"""

import csv
import hashlib
import http.cookiejar
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "hornsby-bend"
SITE = "https://www.designsafe-ci.org/"
API = SITE + "api/datafiles/tapis/public/download/designsafe.storage.published/"
EXPERIMENT = ("published-data/PRJ-3398/Experiment--active-source-near-surface-surface-wave-measurements-using-"
              "distributed-acoustic-sensing-das-and-traditional-geophones--V2/data/")
GEOPHONES = EXPERIMENT + ("Model-config--geophone-array/Sensor--geophone-array-equipment/"
                          "Event--geophone-acquisition/data/geophone_raw/su/")
CABLES = EXPERIMENT + ("Model-config--distrbuted-acoustic-sensing-das-array/"  # (sic)
                       "Sensor--distributed-acoustic-sensing-das-array-equipment/"
                       "Event--distributed-acoustic-sensing-das-acquisition/data/das_raw/su/")

jar = http.cookiejar.CookieJar()
web = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
web.addheaders = [("User-Agent", "generic-client/1.0")]


def fetch(name):
    path = (GEOPHONES if "_geo_" in name else CABLES) + name
    if not len(jar):
        web.open(SITE + "data/browser/public/", timeout=90).read()  # gives the cookie
    ask = urllib.request.Request(
        API + urllib.parse.quote(path) + "/", data=json.dumps({"paths": ["/" + path]}).encode(), method="PUT",
        headers={"X-CSRFToken": next(c.value for c in jar if c.name == "csrftoken"),
                 "Referer": SITE + "data/browser/public/", "Content-Type": "application/json"})
    answer = json.dumps(json.load(web.open(ask, timeout=90)))
    return web.open(re.search(r'https://[^"]+', answer).group(0), timeout=300).read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for row in csv.DictReader(open(HERE / "requests" / "files.txt")):
        file = OUT / row["file"]
        if not file.exists():
            for attempt in range(3):
                time.sleep(1.5 + 5 * attempt)
                try:
                    data = fetch(row["file"])
                    break
                except (urllib.error.URLError, AttributeError) as error:
                    print(f"{file.name}: {error}", file=sys.stderr)
            else:
                sys.exit(f"{file.name}: not fetched")
            file.write_bytes(data)
        if hashlib.sha512(file.read_bytes()).hexdigest() != row["sha512"]:
            sys.exit(f"{file.name}: not the file that was published")
    print("48 files, all with the published checksums")


if __name__ == "__main__":
    main()
