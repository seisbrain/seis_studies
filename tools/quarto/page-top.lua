-- Part of seis_studies, https://github.com/seisbrain/seis_studies
-- SPDX-License-Identifier: GPL-3.0-only
-- The top of every page (a filter, listed in _quarto.yml):
-- - a study page's title shows the study's number, on the page and in the
--   browser's <title>, from its folder's numeric prefix: studies/01-trona-
--   california/index.qmd is "1. Trona: two years of seismicity". The front
--   matter, and so studies.json, keep the unnumbered title (see studies.lua);
-- - a study page opens with the warning that an AI agent conducted it and no
--   human has reviewed it, then its finding (the front matter's `finding`)
--   and the seis programs it runs, as tags (`programs`; see studies.lua);
-- - the landing page opens with the same warning, for all the studies.
-- Inside the seis documentation, which shows the warning above the frame,
-- theme/embed.html hides the page's own once the documentation has set the
-- page's theme. tools/check_page_top.sh checks the rendered pages.

local studies = dofile(quarto.utils.resolve_path("studies.lua"))

local TITLE_STUDY = "Conducted by an AI agent, not reviewed by a human"
local TITLE_SITE = "Conducted by AI agents, not reviewed by a human"
local WARNING_STUDY = "This case study was conducted by an AI agent, and its results have not "
  .. "been reviewed by a human. Check them before relying on them."
local WARNING_SITE = "These case studies were conducted by AI agents, and their results have not "
  .. "been reviewed by a human. Check them before relying on them."

local function inlines(s)
  return pandoc.Inlines(s)
end

-- A big warning callout, wrapped so that the theme can size it and the
-- seis documentation can hide it.
local function warning(title, text)
  local callout = quarto.Callout({
    type = "warning",
    title = inlines(title),
    content = { pandoc.Para(inlines(text)) },
    appearance = "default",
    icon = true,
  })
  return pandoc.Div({ callout }, pandoc.Attr("", { "study-ai-warning" }))
end

-- "study" for studies/<nn>-<slug>/index.qmd, "landing" for the root
-- index.qmd, or nil.
local function page_kind()
  local input = quarto.doc.input_file
  local dir = pandoc.path.directory(input)
  if pandoc.path.filename(input) ~= "index.qmd" then
    return nil
  end
  if pandoc.path.filename(pandoc.path.directory(dir)) == "studies"
    and studies.number(pandoc.path.filename(dir)) then
    return "study", pandoc.path.filename(dir)
  end
  local root = quarto.project.directory
  if root and pandoc.path.normalize(dir) == pandoc.path.normalize(root) then
    return "landing"
  end
  return nil
end

function Pandoc(doc)
  local kind, slug = page_kind()
  if kind == "landing" then
    doc.blocks:insert(1, warning(TITLE_SITE, WARNING_SITE))
  elseif kind == "study" then
    local top = { warning(TITLE_STUDY, WARNING_STUDY) }
    local finding = doc.meta.finding
    if finding then
      local lead = pandoc.Inlines({ pandoc.Strong(inlines("Finding:")), pandoc.Space() })
      lead:extend(pandoc.Inlines(finding))
      table.insert(top, pandoc.Div({ pandoc.Para(lead) }, pandoc.Attr("", { "study-finding" })))
    end
    local programs = studies.programs(doc.meta)
    if #programs > 0 then
      table.insert(top, studies.tags(programs, slug, doc.meta.synthetic == true))
    end
    for i, block in ipairs(top) do
      doc.blocks:insert(i, block)
    end
    if doc.meta.title then
      local title = pandoc.Inlines({ pandoc.Str(studies.number(slug) .. "."), pandoc.Space() })
      title:extend(pandoc.Inlines(doc.meta.title))
      doc.meta.title = title
    end
  end
  return doc
end
