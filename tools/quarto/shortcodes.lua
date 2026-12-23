-- Shortcodes of the case-study site:
--   {{< study-list >}}    the cards of the landing page;
--   {{< study-footer >}}  the collapsed Environment and Reproduce sections
--                         at the bottom of every study.

local studies = dofile(quarto.utils.resolve_path("studies.lua"))

local SEIS_REPO = "https://github.com/seisbrain/seis"
local STUDIES_REPO = "https://github.com/seisbrain/seis_studies"

local function text(s)
  return pandoc.Inlines({ pandoc.Str(s) })
end

local function code(s)
  return pandoc.Inlines({ pandoc.Code(s) })
end

local function join(parts, sep)
  local out = pandoc.Inlines({})
  for i, part in ipairs(parts) do
    if i > 1 then
      out:extend(text(sep))
    end
    out:extend(part)
  end
  return out
end

local function project_root()
  return quarto.project.directory or pandoc.system.get_working_directory()
end

local function study_card(s)
  local link = pandoc.Link(text(studies.numbered(s.slug, s.title or s.slug)), s.path .. "index.qmd")
  local meta = {}
  if s.region then
    table.insert(meta, text(s.region))
  end
  local seis = studies.seis_label(s)
  if seis then
    local run = seis .. (s.run_date and (", run " .. s.run_date) or "")
    table.insert(meta, text(run))
  end
  local blocks = { pandoc.Header(3, { link }, pandoc.Attr("", { "unnumbered", "unlisted" })) }
  if s.description then
    table.insert(blocks, pandoc.Para(text(s.description)))
  end
  if #s.programs > 0 then
    table.insert(blocks, studies.tags(s.programs, s.slug, s.synthetic))
  end
  table.insert(blocks, pandoc.Div({ pandoc.Plain(join(meta, " · ")) }, pandoc.Attr("", { "study-meta" })))
  return pandoc.Div(blocks, pandoc.Attr("", { "study-card" }))
end

local function study_list()
  local cards = {}
  for _, s in ipairs(studies.all(project_root())) do
    table.insert(cards, study_card(s))
  end
  if #cards == 0 then
    return pandoc.Para(text("No case studies yet."))
  end
  return pandoc.Div(cards, pandoc.Attr("", { "study-list" }))
end

-- A two-column table of label and value rows.
local function table_of(rows)
  local body = {}
  for _, row in ipairs(rows) do
    table.insert(body, { { pandoc.Plain(row[1]) }, { pandoc.Plain(row[2]) } })
  end
  local simple = pandoc.SimpleTable(
    {},
    { pandoc.AlignLeft, pandoc.AlignLeft },
    { 0, 0 },
    {},
    body
  )
  local tbl = pandoc.utils.from_simple_table(simple)
  -- Quarto drops table classes; the style targets tables in details.study-details
  return tbl
end

local function value(v)
  if v == nil or v == pandoc.json.null then
    return nil
  end
  return v
end

local function duration(seconds)
  seconds = math.floor(seconds + 0.5)
  local h, m, s = seconds // 3600, (seconds % 3600) // 60, seconds % 60
  if h > 0 then
    return string.format("%d h %02d min", h, m)
  elseif m > 0 then
    return string.format("%d min %02d s", m, s)
  end
  return string.format("%d s", s)
end

local function details(summary, blocks)
  local out = { pandoc.RawBlock("html", '<details class="study-details">\n<summary>' .. summary .. "</summary>") }
  for _, b in ipairs(blocks) do
    table.insert(out, b)
  end
  table.insert(out, pandoc.RawBlock("html", "</details>"))
  return out
end

local function environment_section(env)
  if env == nil then
    return details("Environment", { pandoc.Para(text("No environment was recorded for this study.")) })
  end
  local not_recorded = text("not recorded")
  local rows = {}
  local seis = value(env.seis) or {}
  local seis_cell = text(value(seis.version) or "not recorded")
  local commit = value(seis.commit)
  if commit then
    seis_cell:extend(text(", commit "))
    seis_cell:insert(pandoc.Link(code(commit:sub(1, 12)), SEIS_REPO .. "/commit/" .. commit))
  end
  table.insert(rows, { text("seis"), seis_cell })
  table.insert(rows, { text("Python"), text(value(env.python) or "not recorded") })
  local packages = value(env.packages) or {}
  local names = {}
  for name, _ in pairs(packages) do
    table.insert(names, name)
  end
  table.sort(names)
  for _, name in ipairs(names) do
    table.insert(rows, { text(name), text(value(packages[name]) or "not installed") })
  end
  local programs = value(env.programs) or {}
  local pnames = {}
  for name, _ in pairs(programs) do
    table.insert(pnames, name)
  end
  table.sort(pnames)
  if #pnames == 0 then
    table.insert(rows, { text("Reference programs"), text("none") })
  end
  for _, name in ipairs(pnames) do
    table.insert(rows, { text(name .. " (reference program)"), text(programs[name]) })
  end
  local machine = value(env.machine) or {}
  table.insert(rows, { text("CPU"), text(value(machine.cpu) or "not recorded") })
  local count = value(machine.cpu_count)
  table.insert(rows, { text("Logical cores"), count and text(tostring(math.floor(count))) or not_recorded })
  local ram = value(machine.ram_gb)
  table.insert(rows, { text("RAM"), ram and text(string.format("%.1f GiB", ram)) or not_recorded })
  local gpus = value(machine.gpus)
  local gpu_text = "none"
  if gpus == nil then
    gpu_text = "not recorded"
  elseif #gpus > 0 then
    gpu_text = table.concat(gpus, ", ")
  end
  table.insert(rows, { text("GPU"), text(gpu_text) })
  local os_name = value(machine.os)
  local arch = value(machine.architecture)
  if os_name and arch then
    os_name = os_name .. " (" .. arch .. ")"
  end
  table.insert(rows, { text("Operating system"), text(os_name or "not recorded") })
  table.insert(rows, { text("Run date"), text(value(env.run_date) or "not recorded") })
  local run_time = value(env.run_time_s)
  table.insert(rows, { text("Run time"), run_time and text(duration(run_time)) or not_recorded })

  local intro = "Recorded " .. (value(env.recorded) or "at the end of the run") .. " by tools/environment.py."
  local blocks = { pandoc.Para(text(intro)) }
  if value(env.note) then
    table.insert(blocks, pandoc.Para(text(env.note)))
  end
  table.insert(blocks, table_of(rows))
  return details("Environment", blocks)
end

local function reproduce_section(slug)
  local folder = STUDIES_REPO .. "/tree/main/studies/" .. slug
  local intro = pandoc.Inlines({})
  intro:insert(pandoc.Link(text("Download reproduce.zip"), "reproduce.zip"))
  intro:extend(text(
    ": the scripts, data/SOURCE.md (where each dataset comes from, and its terms), "
      .. "the environment record, the licences and a README with the exact commands. It holds "
      .. "no raw data: the fetch scripts download it again with the queries in SOURCE.md."
  ))
  local repo = pandoc.Inlines({})
  repo:extend(text("The same files are in the study's folder of the "))
  repo:insert(pandoc.Link(text("seis_studies repository"), folder))
  repo:extend(text("."))
  return details("Reproduce", { pandoc.Para(intro), pandoc.Para(repo) })
end

local function study_footer()
  local input = quarto.doc.input_file
  local dir = pandoc.path.directory(input)
  local slug = pandoc.path.filename(dir)
  local blocks = {}
  for _, b in ipairs(environment_section(studies.environment(dir))) do
    table.insert(blocks, b)
  end
  for _, b in ipairs(reproduce_section(slug)) do
    table.insert(blocks, b)
  end
  return pandoc.Div(blocks, pandoc.Attr("", { "study-footer" }))
end

return {
  ["study-list"] = function()
    return study_list()
  end,
  ["study-footer"] = function()
    return study_footer()
  end,
}
