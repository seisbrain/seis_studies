#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build an experiment, not the seis of this study: seis's HypoDD with two details as the original
# hypoDD has them (seis's crates/seis-hypodd/PORTING.md, "Ray tolerance and steps under a layer
# top"), into build/hypodd_details/relocate_files, which relocates the files of a hypoDD.inp. The
# variable HYPODD_DETAILS switches each on; with neither, the program is seis's:
#
# - distances: geodesics on an ellipsoid (a = 6378.1126 km, 1/f = 294.5268), a fit to
#   the distances that hypoDD prints in hypoDD.src;
# - steps: azimuths from the event's north, and the step to longitude with the cosine of the mean
#   latitude of the event and the centroid.
#
# Both are read from what hypoDD printed; its source was not read. The third detail there, the
# tolerance of its direct rays, is left out: every event this study relocates stays in the model's
# first layer, where a direct ray is a straight line.
#
#   SEIS_SOURCE=<seis checkout> bash scripts/48_build_hypodd_details.sh
#
# Needs git, patch and a Rust toolchain. The checkout is not changed: the patch below goes into a
# copy.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SEIS_SOURCE:?set SEIS_SOURCE to a seis checkout at the commit of this study}"
out="$PWD/build/hypodd_details"
rm -rf "$out" && mkdir -p "$out/src"
git -C "$SEIS_SOURCE" archive HEAD | tar -x -C "$out/src"
patch -s -d "$out/src" -p1 <<'PATCH'
diff --git a/crates/seis-hypodd/examples/relocate_files.rs b/crates/seis-hypodd/examples/relocate_files.rs
new file mode 100644
index 0000000..755f829
--- /dev/null
+++ b/crates/seis-hypodd/examples/relocate_files.rs
@@ -0,0 +1,26 @@
+//! Relocates the files of a hypoDD.inp (first argument) and writes the
+//! places to the second: id, latitude, longitude, depth (km).
+use seis_hypodd::control::parse_hypodd_inp;
+use seis_hypodd::io::{parse_dt_cc, parse_dt_ct, parse_events, parse_stations, read_file};
+use seis_hypodd::{Col, relocate};
+use std::fmt::Write;
+
+fn main() -> Result<(), Box<dyn std::error::Error>> {
+    let args: Vec<String> = std::env::args().collect();
+    let inp = std::path::Path::new(&args[1]);
+    let dir = inp.parent().ok_or("no folder")?;
+    let ctl = parse_hypodd_inp(&read_file(inp)?)?;
+    let read = |f: &Option<String>| read_file(dir.join(f.as_ref().ok_or("no file name")?)).map_err(Box::<dyn std::error::Error>::from);
+    let stations = parse_stations(&read(&ctl.files.stations)?)?;
+    let events = parse_events(&read(&ctl.files.events)?)?;
+    let ids = Col::from(&events.id[..]);
+    let ct = parse_dt_ct(&read(&ctl.files.dt_ct)?, ids, &stations.code)?.0;
+    let cc = parse_dt_cc(&read(&ctl.files.dt_cc)?, ids, &stations.code)?.0;
+    let r = relocate(events.view(), stations.view(), Some(ct.view()), Some(cc.view()), &ctl.config)?;
+    let mut out = String::from("id,latitude,longitude,depth_km\n");
+    let e = &r.events;
+    for i in e.relocated_rows() {
+        writeln!(out, "{},{},{},{}", events.id[i], e.lat[i], e.lon[i], e.depth[i])?;
+    }
+    Ok(std::fs::write(&args[2], out)?)
+}
diff --git a/crates/seis-hypodd/src/lib.rs b/crates/seis-hypodd/src/lib.rs
index 88e7529..22d9288 100644
--- a/crates/seis-hypodd/src/lib.rs
+++ b/crates/seis-hypodd/src/lib.rs
@@ -22,6 +22,7 @@
 //! double-difference inversion), [`io`], [`control`] and [`output`] (the
 //! original text formats), and [`synthetic`] (deterministic test catalogs).
 
+pub mod like;
 pub mod cluster;
 pub mod control;
 pub mod data;
diff --git a/crates/seis-hypodd/src/like.rs b/crates/seis-hypodd/src/like.rs
new file mode 100644
index 0000000..4cded1e
--- /dev/null
+++ b/crates/seis-hypodd/src/like.rs
@@ -0,0 +1,97 @@
+//! An experiment of study 02 of seis_studies, not a part of seis: hypoDD's
+//! versions of two details of PORTING.md, *Ray tolerance and steps under a
+//! layer top*, each switched on by its name in HYPODD_DETAILS (distances,
+//! steps); with neither, the program is seis's. The formulas are fits to the
+//! binary's printed output.
+use seis_core::frame::LocalFrame;
+
+/// Whether HYPODD_DETAILS names the detail.
+fn on(name: &str) -> bool {
+    static NAMES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
+    NAMES
+        .get_or_init(|| std::env::var("HYPODD_DETAILS").unwrap_or_default())
+        .split(',')
+        .any(|n| n == name)
+}
+
+/// The ellipsoid that fits the printed distances (km, 1): a geodesic on it
+/// gives them to their print digit.
+const A: f64 = 6378.1126;
+const F: f64 = 1.0 / 294.5268;
+
+/// East and north distances (km) from `a` to `b` (latitude, longitude): the
+/// length and the azimuth at `a` of the geodesic (Vincenty, 1975).
+fn plane(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
+    let reduced = |lat: f64| ((1.0 - F) * lat.to_radians().tan()).atan().sin_cos();
+    let ((s1, c1), (s2, c2)) = (reduced(a.0), reduced(b.0));
+    let l = (b.1 - a.1).to_radians();
+    let mut lam = l;
+    for _ in 0..100 {
+        let (sl, cl) = lam.sin_cos();
+        let (east, north) = (c2 * sl, c1 * s2 - s1 * c2 * cl);
+        let ss = east.hypot(north);
+        if ss == 0.0 {
+            return (0.0, 0.0);
+        }
+        let cs = s1 * s2 + c1 * c2 * cl;
+        let sigma = ss.atan2(cs);
+        let sa = c1 * c2 * sl / ss;
+        let c2a = 1.0 - sa * sa;
+        let cm = if c2a > 0.0 { cs - 2.0 * s1 * s2 / c2a } else { 0.0 };
+        let c = F / 16.0 * c2a * (4.0 + F * (4.0 - 3.0 * c2a));
+        let next = l
+            + (1.0 - c) * F * sa * (sigma + c * ss * (cm + c * cs * (2.0 * cm * cm - 1.0)));
+        let done = (next - lam).abs() < 1e-14;
+        lam = next;
+        if done {
+            let minor = A * (1.0 - F);
+            let u2 = c2a * (A * A - minor * minor) / (minor * minor);
+            let ka = 1.0 + u2 / 16384.0 * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)));
+            let kb = u2 / 1024.0 * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)));
+            let ds = kb * ss * (cm + kb / 4.0 * cs * (2.0 * cm * cm - 1.0));
+            let s = minor * ka * (sigma - ds);
+            return (s * east / ss, s * north / ss);
+        }
+    }
+    (f64::NAN, f64::NAN)
+}
+
+/// The station (east, north, depth) as the event at `p` sees it: `distances`
+/// changes how far it is, `steps` counts its azimuth from the event's north,
+/// the axes that `step` takes, and not from the centroid's.
+pub fn station(frame: &LocalFrame, p: [f64; 3], s: [f64; 3]) -> [f64; 3] {
+    let (distances, steps) = (on("distances"), on("steps"));
+    if !distances && !steps {
+        return s;
+    }
+    let (gx, gy) = plane(frame.to_latlon(p[0], p[1]), frame.to_latlon(s[0], s[1]));
+    let (fx, fy) = (s[0] - p[0], s[1] - p[1]);
+    let (geodesic, flat) = (gx.hypot(gy), fx.hypot(fy));
+    if geodesic == 0.0 || flat == 0.0 {
+        return s;
+    }
+    let (x, y, length) = if steps { (gx, gy, geodesic) } else { (fx, fy, flat) };
+    let scale = if distances { geodesic } else { flat } / length;
+    [p[0] + x * scale, p[1] + y * scale, s[2]]
+}
+
+/// The place of `p` after a step east `dx` and north `dy` (km), converted to
+/// a longitude with the cosine of the mean latitude of the place and the
+/// centroid.
+pub fn step(frame: &LocalFrame, p: [f64; 3], dx: f64, dy: f64) -> [f64; 2] {
+    if !on("steps") {
+        return [p[0] + dx, p[1] + dy];
+    }
+    let (lat, lon) = frame.to_latlon(p[0], p[1]);
+    // km per degree, on the same ellipsoid.
+    let d = 1e-3;
+    let north = plane((frame.lat0 - d, 0.0), (frame.lat0 + d, 0.0)).1 / (2.0 * d);
+    let east = |lat: f64| {
+        let mid = 0.5 * (lat + frame.lat0);
+        plane((mid, 0.0), (mid, d)).0 / d
+    };
+    let new = lat + dy / north;
+    let off = (lon - frame.lon0) * east(lat) + dx;
+    let (x, y) = frame.to_xy(new, frame.lon0 + off / east(new));
+    [x, y]
+}
diff --git a/crates/seis-hypodd/src/relocate.rs b/crates/seis-hypodd/src/relocate.rs
index 514793a..0c4bc51 100644
--- a/crates/seis-hypodd/src/relocate.rs
+++ b/crates/seis-hypodd/src/relocate.rs
@@ -1292,7 +1292,7 @@ fn relocate_cluster(
                             needed[ray_of[l].1] = true;
                         }
                     }
-                    compute_rays(&cfg.model, &keys, &state, &st_pos, Some(&needed))
+                    compute_rays(&frame, &cfg.model, &keys, &state, &st_pos, Some(&needed))
                 };
                 // Before the cutoffs: the events with usable data, and those
                 // whose data link them only to events that left the cluster.
@@ -1349,7 +1349,7 @@ fn relocate_cluster(
                 }
                 let before_pos = state.pos.clone();
                 let before_tau = state.tau.clone();
-                let cnd = solve_iteration(&obs, &ray_of, &rays, &w, &mut state, set, cfg)?;
+                let cnd = solve_iteration(&frame, &obs, &ray_of, &rays, &w, &mut state, set, cfg)?;
                 // Events too far away for a latitude and longitude.
                 let lost: Vec<usize> = (0..n)
                     .filter(|&k| state.active[k] && !frame.maps(state.pos[k]))
@@ -1489,7 +1489,7 @@ fn relocate_cluster(
 
     // Final residuals at the final locations, with the weights of the last
     // successful iteration.
-    let rays = compute_rays(&cfg.model, &keys, &state, &st_pos, None);
+    let rays = compute_rays(&frame, &cfg.model, &keys, &state, &st_pos, None);
     let weights = last_weights
         .map(|w| w.weight)
         .unwrap_or_else(|| vec![0.0; obs.len()]);
@@ -1599,6 +1599,7 @@ fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
 /// Rays of the keys; with `needed`, only of the keys it marks (the others
 /// are NaN).
 fn compute_rays(
+    frame: &LocalFrame,
     model: &LayeredModel,
     keys: &[(usize, usize, Phase)],
     state: &ClusterState,
@@ -1622,12 +1623,9 @@ fn compute_rays(
                     return NONE;
                 }
                 let p = state.pos[e];
-                model.ray_with(
-                    ph,
-                    [p[0], p[1], model.source_depth(p[2])],
-                    st_pos[s],
-                    scratch,
-                )
+                let source = [p[0], p[1], model.source_depth(p[2])];
+                let station = crate::like::station(frame, p, st_pos[s]);
+                model.ray_with(ph, source, station, scratch)
             },
         )
         .collect()
@@ -1753,6 +1751,7 @@ fn reweight(residual: &[f64], weight: &mut [f64], class: &[usize], wr: f64) {
 /// Build the scaled system, solve it and update the state; returns the
 /// condition number.
 fn solve_iteration(
+    frame: &LocalFrame,
     obs: &[Obs],
     ray_of: &[(usize, usize)],
     rays: &[Ray],
@@ -1890,6 +1889,7 @@ fn solve_iteration(
     };
     for (j, &k) in act.iter().enumerate() {
         let c = 4 * j;
+        let before = state.pos[k];
         for a in 0..4 {
             let delta = x[c + a] * scale[c + a];
             if a < 3 {
@@ -1904,6 +1904,10 @@ fn solve_iteration(
                 f64::NAN
             };
         }
+        let step = [0, 1].map(|a| x[c + a] * scale[c + a]);
+        let [east, north] = crate::like::step(frame, before, step[0], step[1]);
+        state.pos[k][0] = east;
+        state.pos[k][1] = north;
     }
     if state.pos.iter().any(|p| p.iter().any(|v| !v.is_finite()))
         || state.tau.iter().any(|v| !v.is_finite())
PATCH
CARGO_TARGET_DIR="$out/target" cargo build --locked --release -j "${CARGO_BUILD_JOBS:-3}" \
  --manifest-path "$out/src/Cargo.toml" -p seis-hypodd --example relocate_files
cp "$out/target/release/examples/relocate_files" "$out/"
rm -rf "$out/src" "$out/target"
