# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The truth: the grounds of case.py as meshes, and what lies below a place.

    mesh(ground, source)    the elements that the simulation runs on: those of `section`, and more around
    section(ground)         the part of it that all sources share
    height(ground, x)       how deep the ground is (negative on the hill)
    soft_depth(ground, x)   how thick the soft ground is there, 0 where there is none
    layers(ground, x)       the layers right below x, as a table
    wider(mesh, sides, bottom), halved(mesh)   the same ground with its edges further away, and in finer elements
"""

import numpy as np
import pandas as pd

import case
import seis
import seis.synthetic.specfem2d as sf2


def height(ground, x):
    x = np.asarray(x, float)
    if not case.GROUNDS[ground]["hill"]:
        return 0.0 * x
    return -case.HILL["height"] * np.exp(-(((x - case.HILL["top"]) / case.HILL["width"]) ** 2))


def soft_depth(ground, x):
    x = np.asarray(x, float)
    kind, b = case.GROUNDS[ground]["soft"], case.BASIN
    if kind is None:
        return 0.0 * x
    if kind == "everywhere":
        return 0.0 * x + b.depth.max()
    inside = (x > b.x.iloc[0]) & (x < b.x.iloc[-1])
    return np.where(inside, np.interp(x, b.x, b.depth) - height(ground, x), 0.0)


def layers(ground, x):
    """Depths below the ground at x."""
    up, soft = -float(height(ground, x)), float(soft_depth(ground, x))
    rock = case.ROCK.assign(depth_min=np.r_[0.0, case.ROCK.depth_min[1:] + up])
    if soft == 0:
        return rock
    rock.loc[0, "depth_min"] = soft
    return pd.concat([pd.DataFrame([dict(depth_min=0.0, **case.SOFT)]), rock], ignore_index=True)


def wider(m, sides, bottom=0.0):
    """The same elements, and more ground beyond them, in elements as wide as seis takes them there: 40 m
    in rock. Those below are as high as the lowest."""
    slowest = m.materials.vs.to_numpy()[m.material[:, [0, -1]]].min()
    wide = slowest / m.frequency_max / 1.5
    n = int(np.ceil(sides / wide))
    x = np.hstack([m.x[:, :1] - wide * np.arange(n, 0, -1), m.x, m.x[:, -1:] + wide * np.arange(1, n + 1)])
    depth, material = (np.pad(a, ((0, 0), (n, n)), mode="edge") for a in (m.depth, m.material))
    high = m.depth[-1, 0] - m.depth[-2, 0]
    more = int(np.ceil(bottom / high))
    x = np.vstack([x, np.repeat(x[-1:], more, axis=0)])
    depth = np.vstack([depth, depth[-1:] + high * np.arange(1, more + 1)[:, None]])
    material = np.vstack([material, np.repeat(material[-1:], more, axis=0)])
    return sf2.Mesh(x, depth, material, m.materials, m.frequency_max)


def halved(m):
    """The same ground: each element cut into four."""
    def between(a):
        a = np.insert(a, np.arange(1, a.shape[0]), (a[1:] + a[:-1]) / 2, axis=0)
        return np.insert(a, np.arange(1, a.shape[1]), (a[:, 1:] + a[:, :-1]) / 2, axis=1)
    material = np.repeat(np.repeat(m.material, 2, axis=0), 2, axis=1)
    return sf2.Mesh(between(m.x), between(m.depth), material, m.materials, m.frequency_max)


def mesh(ground, source, further=1.0):
    """`further`: every edge is so many times as far from the study area as it is used."""
    x, bottom = case.SECTION["x"], case.SECTION["bottom"]
    sides, below = case.ROOM[source.split()[0]]
    side = -x[0]  # from the cable's end to the side of the section
    return wider(section(ground), further * (sides + side) - side, further * (below + bottom) - bottom)


def section(ground):
    x = case.SECTION["x"]
    kind, b, rock = case.GROUNDS[ground]["soft"], case.BASIN, case.ROCK
    bodies = []
    if kind == "everywhere":
        table = layers(ground, 0.0)
    elif kind == "basin":
        # below the basin a new layer of the same rock, or all the rock would get fine elements
        half = pd.concat([rock.iloc[:1], rock.iloc[:1].assign(depth_min=b.depth.max() + 15.0), rock.iloc[1:]])
        table = half.reset_index(drop=True)
        above = -case.HILL["height"] - 20.0
        bodies = [seis.Body(x=np.r_[b.x.iloc[0], b.x, b.x.iloc[-1]], depth=np.r_[above, b.depth, above], **case.SOFT)]
    else:
        table = rock
    along = np.arange(x[0], x[1] + 1, 50.0)
    surface = pd.DataFrame({"x": along, "depth": height(ground, along)})
    model = seis.SectionModel(seis.LayeredModel(**table), bodies=bodies, surface=surface if case.GROUNDS[ground]["hill"] else None)
    return sf2.mesh(model, x_min=x[0], x_max=x[1], depth_max=case.SECTION["bottom"], frequency_max=case.HIGHEST)
