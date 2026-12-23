-- The list of case studies, read from each study's front matter and
-- environment.json. Shared by the shortcodes (shortcodes.lua) and the
-- post-render script that writes studies.json (studies-json.lua).

local M = {}

local function read_file(path)
  local f = io.open(path, "r")
  if f == nil then
    return nil
  end
  local text = f:read("a")
  f:close()
  return text
end

local function plain(value)
  if value == nil then
    return nil
  end
  if type(value) == "string" or type(value) == "number" or type(value) == "boolean" then
    return tostring(value)
  end
  return pandoc.utils.stringify(value)
end

local function list(value)
  local out = {}
  if value == nil then
    return out
  end
  if type(value) == "table" and value.t == nil and #value > 0 then
    for _, item in ipairs(value) do
      table.insert(out, plain(item))
    end
  else
    table.insert(out, plain(value))
  end
  return out
end

-- A JSON value, with JSON null (and a missing value) as nil.
local function value(v)
  if v == nil or v == pandoc.json.null then
    return nil
  end
  return v
end

-- The seis programs a study can be tagged with (programs.json, beside this
-- file): the cards of the seis documentation's front page, in their order,
-- each with its name ("kind · program") and its guide in the documentation.
local GUIDES = "https://seisbrain.github.io/seis/"
local here = pandoc.path.directory(debug.getinfo(1, "S").source:gsub("^@", ""))
local known = pandoc.json.decode(
  assert(read_file(pandoc.path.join({ here, "programs.json" })), "programs.json is missing"), false)
local guide = {}
for _, program in ipairs(known) do
  guide[program.name] = GUIDES .. program.guide
end

-- The tags of the programs that a page's front matter names: a div of links
-- to their guides, after the tag "Synthetic" of a study with made-up data. A
-- name that is not in programs.json stops the render.
function M.tags(names, where, synthetic)
  local out = pandoc.Inlines({})
  if synthetic then
    out:insert(pandoc.Span({ pandoc.Str("Synthetic") }, pandoc.Attr("", { "study-synthetic" })))
    out:insert(pandoc.Space())
  end
  for i, name in ipairs(names) do
    if guide[name] == nil then
      error(where .. ": programs: '" .. name .. "' is not in tools/quarto/programs.json")
    end
    if i > 1 then
      out:insert(pandoc.Space())
    end
    out:insert(pandoc.Link({ pandoc.Str(name) }, guide[name], "", pandoc.Attr("", { "study-program" })))
  end
  return pandoc.Div({ pandoc.Plain(out) }, pandoc.Attr("", { "study-programs" }))
end

-- The programs a page's front matter names.
function M.programs(meta)
  return list(meta.programs)
end

-- The environment record of a study directory, or nil.
function M.environment(dir)
  local text = read_file(pandoc.path.join({ dir, "environment.json" }))
  if text == nil then
    return nil
  end
  return pandoc.json.decode(text, false)
end

-- One study: its folder name and the fields the landing page and
-- studies.json list.
function M.study(root, name)
  local dir = pandoc.path.join({ root, "studies", name })
  local text = read_file(pandoc.path.join({ dir, "index.qmd" }))
  if text == nil then
    return nil
  end
  local meta = pandoc.read(text, "markdown").meta
  local env = M.environment(dir) or {}
  local seis = value(env.seis) or {}
  return {
    slug = name,
    path = "studies/" .. name .. "/",
    title = plain(meta.title),
    subtitle = plain(meta.subtitle),
    description = plain(meta.description),
    region = plain(meta.region),
    programs = list(meta.programs),
    synthetic = meta.synthetic == true or nil,  -- made-up data, with a known truth
    run_date = value(env.run_date),
    recorded = value(env.recorded),
    seis_version = value(seis.version),
    seis_commit = value(seis.commit),
  }
end

-- Every study under root/studies, in folder order. Folders starting with
-- "_" or "." (the template) are left out.
function M.all(root)
  local names = {}
  for _, name in ipairs(pandoc.system.list_directory(pandoc.path.join({ root, "studies" }))) do
    if not name:match("^[_.]") then
      table.insert(names, name)
    end
  end
  table.sort(names)
  local out = {}
  for _, name in ipairs(names) do
    local study = M.study(root, name)
    if study ~= nil then
      table.insert(out, study)
    end
  end
  return out
end

-- A study's number, from its folder's numeric prefix ("01-trona-california" is 1),
-- or nil. Pages and cards show it; the front matter and studies.json keep the
-- title unnumbered, because the seis documentation numbers it from the slug.
function M.number(slug)
  local digits = slug:match("^(%d+)%-")
  return digits and tonumber(digits) or nil
end

-- A title with its study's number: "1. Trona: two years of seismicity".
function M.numbered(slug, title)
  local n = M.number(slug)
  return n and (n .. ". " .. title) or title
end

-- "seis 0.1.0 (db759e8)", or nil.
function M.seis_label(study)
  if study.seis_version == nil then
    return nil
  end
  local label = "seis " .. study.seis_version
  if study.seis_commit ~= nil then
    label = label .. " (" .. study.seis_commit:sub(1, 7) .. ")"
  end
  return label
end

return M
