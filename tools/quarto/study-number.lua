-- Part of seis_studies, https://github.com/seisbrain/seis_studies
-- SPDX-License-Identifier: GPL-3.0-only
-- Numbers each study's title on its page and in the browser's <title>, from
-- its folder's numeric prefix: studies/01-trona-california/index.qmd is
-- "1. Two years of seismicity near Trona, California". The front matter, and
-- so studies.json, keep the unnumbered title (see studies.lua).

local studies = dofile(quarto.utils.resolve_path("studies.lua"))

function Meta(meta)
  local input = quarto.doc.input_file
  local dir = pandoc.path.directory(input)
  if pandoc.path.filename(pandoc.path.directory(dir)) ~= "studies" or meta.title == nil then
    return nil
  end
  local n = studies.number(pandoc.path.filename(dir))
  if n == nil then
    return nil
  end
  local title = pandoc.Inlines({ pandoc.Str(n .. "."), pandoc.Space() })
  title:extend(pandoc.Inlines(meta.title))
  meta.title = title
  return meta
end
