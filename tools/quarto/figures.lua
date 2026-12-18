-- Part of seis_studies, https://github.com/seisbrain/seis_studies
-- SPDX-License-Identifier: GPL-3.0-only
-- Figures of the studies (a filter, listed in _quarto.yml):
-- - each image links to its full-size file, so a reader can zoom in, also
--   on a phone and in the seis documentation's frame;
-- - a figure drawn for both themes, fig/<name>.png and fig/<name>.dark.png,
--   shows the one for the current theme (Quarto's .light-content and
--   .dark-content); tools/check_figures.sh checks that every figure has both;
-- - a PNG's width in pixels goes to the CSS as --study-fig-width, so that on
--   phones a wide figure scrolls sideways at half its size instead of
--   shrinking its labels to a few pixels (theme/common.scss).
-- An image that is already a link is left as it is.

local function input_dir()
  return pandoc.path.directory(quarto.doc.input_file)
end

local function resolve(src)
  if src:match("^%a[%w+.-]*:") or src:sub(1, 1) == "/" then
    return nil -- a URL or an absolute path: not a file of the study
  end
  local path = src:gsub("%%(%x%x)", function(hex) -- fig/a%20b.png is fig/a b.png
    return string.char(tonumber(hex, 16))
  end)
  return pandoc.path.join({ input_dir(), path })
end

local function exists(path)
  local f = path and io.open(path, "rb")
  if f then
    f:close()
    return true
  end
  return false
end

-- The width of a PNG from its header, or nil.
local function png_width(path)
  local f = path and io.open(path, "rb")
  if not f then
    return nil
  end
  local head = f:read(24)
  f:close()
  if head == nil or #head < 24 or head:sub(1, 8) ~= "\137PNG\r\n\26\n" or head:sub(13, 16) ~= "IHDR" then
    return nil
  end
  return string.unpack(">I4", head, 17)
end

-- fig/x.png -> fig/x.dark.png
local function dark_name(src)
  local stem, ext = src:match("^(.+)%.(%w+)$")
  if stem == nil or stem:match("%.dark$") then
    return nil
  end
  return stem .. ".dark." .. ext
end

local function linked(img, src, classes)
  local copy = img:clone()
  copy.src = src
  local width = png_width(resolve(src))
  if width then
    local style = copy.attributes.style
    copy.attributes.style = (style and style ~= "" and (style .. "; ") or "") .. "--study-fig-width: " .. width .. "px"
  end
  return pandoc.Link({ copy }, src, "", pandoc.Attr("", classes))
end

local LINKED = "study-figure-linked"
local UNLABELLED = "study-figure-unlabelled"

local function mark(key)
  return function(element)
    element.content = element.content:walk({
      Image = function(img)
        img.attributes[key] = "1"
        return img
      end,
    })
    return element
  end
end

return {
  -- First pass: mark the images that are already links, and those in a
  -- figure without a label (#fig-...).
  { Link = mark(LINKED), Figure = mark(UNLABELLED) },
  -- Second pass: link the others, with their dark variants.
  {
    Image = function(img)
      local unlabelled = img.attributes[UNLABELLED]
      img.attributes[UNLABELLED] = nil
      if img.attributes[LINKED] then
        img.attributes[LINKED] = nil
        return img
      end
      local dark = dark_name(img.src)
      if dark and exists(resolve(dark)) then
        -- Quarto draws an unlabelled figure from one image only: it would
        -- drop the dark variant, and the figure in the dark theme with it
        if unlabelled then
          error(img.src .. " has a dark variant, so its figure needs a label: ![...](" .. img.src .. "){#fig-...}")
        end
        return pandoc.Inlines({
          linked(img, img.src, { "study-figure", "light-content" }),
          linked(img, dark, { "study-figure", "dark-content" }),
        })
      end
      return linked(img, img.src, { "study-figure" })
    end,
  },
}
