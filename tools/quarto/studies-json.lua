-- Post-render: write _site/studies.json, the list of studies that the seis
-- documentation embeds (its docs/case_studies/_refresh.py reads it).

local here = pandoc.path.directory(PANDOC_SCRIPT_FILE)
local studies = dofile(pandoc.path.join({ here, "studies.lua" }))

local root = pandoc.system.get_working_directory()
local out_dir = os.getenv("QUARTO_PROJECT_OUTPUT_DIR") or pandoc.path.join({ root, "_site" })

local list = studies.all(root)
local record = { schema = 1, studies = list }
local f = assert(io.open(pandoc.path.join({ out_dir, "studies.json" }), "w"))
f:write(pandoc.json.encode(record), "\n")
f:close()
print("studies.json: " .. #list .. " studies")
