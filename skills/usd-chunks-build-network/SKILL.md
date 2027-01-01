---
name: usd-chunks-build-network
description: Build or edit a usd_chunks node network with the Python Scene API (scene.create, set_output, save, export) from a plain-language description of a scene. Use when asked to make a network, graph, setup or scene out of chunks, to script one, or to change values or wiring in an existing network .usda.
---

# Build a network with the Scene API

<!-- Lines between script-only markers are about running a Python script: the MCP server leaves
them out of the build guide it gives an agent, which works through tools instead. -->

A network is chunks wired into a chain and saved in a `.usda`. A script builds the same
chunks the graph does, and what it saves opens as a graph. The full reference is
`docs/scripting.md`, with runnable examples in `examples/scripts/`.

## 1. Turn the description into a chain

Write the network as an ordered list before any code: each step is one chunk, its input is
the step it builds on, and the last step is what the network delivers. Chain a step after
another only when it reads or edits what that one made (a transform after the cube it
moves, a material bind after the mesh). Steps that stand on their own (a light, a camera
with no aim, a second asset) are branches of their own, joined with a Merge. For example,
"a ground with three coloured boxes, a light and a camera" becomes three branches:
ground → cube → transform → set_display_color (×3), dome_light, and camera, all into one
merge.

Start from [common-chunks.md](common-chunks.md): the chunks most networks use, each with its
key params, so most steps need no lookup. [chunks-by-task.md](chunks-by-task.md) lists every
chunk by the job it does, with when to pick it over its neighbours: read it for any step
common-chunks doesn't cover.

<!-- script-only -->
For params, find the chunk with the CLI, before reading any chunk source:

- `usdchunks list` lists every chunk you can make, one line each: its script name, its
  category and what it does. `usdchunks list scatter` lists only those mentioning a word.
  A module goes by its file name (`transform.py` → `scene.create.transform()`), a menu
  entry by its label in snake_case (Mesh's "Cube" → `scene.create.cube()`).
- `usdchunks show mesh` prints one chunk in full: its description, its menu entries,
  and every param a script can set, with its type, default and range. Inside a group,
  set a param by its own name; a list's rows as `prototypes.0.proto_path`.
- Both take `--json`. From Python, `dir(scene.create)` and `help(scene.create.mesh)` give
  the same names and descriptions.
<!-- /script-only -->

No chunk named after the job doesn't mean no chunk can do it. Before you say a step can't
be done, try the general ones: `property_editor` sets attributes on prims that exist, and
`inline_usd` writes any USD you can type as `.usda`, time samples too (*Animate a value* in
common-jobs.md). Check a candidate with `usdchunks show`; never guess a param. If none of them does
it either, say so and offer the `usd-chunks-write-chunk` skill. Don't do the step with
Python (`script_runner`) unless the user agrees.

Before you model an object, look for a chunk that builds it (`fence`, `house`, `vine`,
`scatter_points` for rocks and trees: see chunks-by-task.md, or `usdchunks list fence`), then
for a file: a `.usd`/`.usda`/`.usdc` beside the network, in its `assets/` folder, or next to
the files it already references. Bring a file in with `reference`. If nothing fits, build it
from primitives: real size and the main parts first, a
material on it (`preview_surface`), then the details that show at the shot distance. Tell
the user what you modelled and why no file was used.

## 2. Write the script

<!-- script-only -->
```python
from __future__ import annotations

from usd_chunks import Scene, chunk

with Scene.new() as scene:
    with chunk.change_block():                      # cook once at the end, not per chunk
        ground = scene.create.ground(prim_path="/set/ground")
        box = scene.create.cube(ground, prim_path="/set/box")          # ground -> box
        lift = scene.create.transform(
            box,                                                       # box -> Transform
            primpath_location=box.get_param("prim_path"),              # param wire
            ty=0.5,                                                    # a value
        )
        cam = scene.create.camera(primpath_location="/set/cam", tz=10.0)  # its own branch
        out = scene.create.merge(lift, cam)                            # branches joined
    scene.set_output(out)                 # the network ends here; usdchunks run cooks to it

    scene.save("set_network.usda")        # the network: opens as a graph
    scene.export("set.usda")              # the result: plain USD, no Chunk prims
```
<!-- /script-only -->

- **Chain what depends, merge what doesn't.** Pass the chunk a step builds on as its first
  argument. A chunk that doesn't read or edit anything upstream (a light, a ground, a
  camera with no aim, a separate asset) starts its own branch, made without an input, and
  the branches meet in a `merge`. Don't line every node up one after another: a long single
  line hides which steps belong together, and a change near the top recooks everything
  below it. A branch doesn't cook in usdview until a Merge into the Output, or a View,
  reaches it.
- **Wires:** pass a chunk as an input to set run order. Pass a *param* as a value
  (`box.get_param("prim_path")`) to make one param follow another, the same as
  `connect_value`. Both are saved.
- **Shader nodes** (`mtlx_shader`, `uv_texture`): wire one node's output into another's
  input with an expression naming the output, as the graph's wire does:
  `scene.create.standard_surface(cc, prim_path="/M/mat", base_color=f"@{cc.name}.out@")`
  puts a `colorcorrect` between a texture and the surface. Outputs are ports, not params,
  so `get_param("out")` is None: use the expression.
- **Wire existing chunks** with `scene.connect(upstream, downstream)`. Into a Merge the
  branch wired last wins (slot 0); `scene.get_inputs(merge)` lists the branches, strongest
  first.
- **Values** go in as keyword args by param name; names inside groups are found too.
  Change them later with `scene.set(c, ty=5.0)`. A list param takes a list, one item per
  row: `imports=["a.usda", "b.usda"]`, or dicts where a row holds several params
  (`prototypes=[{"proto_path": "/rock", "proto_weight": 200.0}]`). One param of one row
  alone is `**{"prototypes.1.proto_weight": 50.0}`.
- **File paths** are relative to the network file, as in USD: `inputs/set.usda` is found
  in its folder, `../inputs/set.usda` from it. Start with `Scene.new(path="<network>.usda")`
  so they resolve from there while building too, not from the working directory, and
  `scene.save()` writes there. Don't `os.chdir`.
- **Units:** a new Scene is in metres (`metersPerUnit` 1) with Y up. Add
  `scene.create.stage_settings(...)` only for other units, an up axis or a default prim.
- **End with `scene.set_output(last)`.** `usdchunks run` and a ChunkGroup deliver the
  Output. `scene.set_view(c)` only lets you look at something along the way.
<!-- script-only -->
- **Many chunks:** wrap the building in `chunk.change_block()` as above. To only write the
  file without cooking, use `Scene(stage, lazy=True)` or `Scene.open(path, lazy=True)`
  and `scene.cook(c)` before reading a result.
<!-- /script-only -->
- **Layers:** chunks inside `with scene.create.edit_target(layer_chunk, edit_target="shot"):`
  write into that layer. A second Layer wired after a chunk inside that Edit Target nests
  *inside* the first layer. For department layers side by side (layout, lighting, anim), end
  each department with `scene.create.edit_target(last, edit_target="Session Layer")` and wire
  the next Layer after it. `examples/scripts/shot_departments.py` is that whole network,
  set to shot.usda, and runs as written: copy it. **Groups:** chunks made inside `with group:` (a
  `scene.create.chunkgroup(name=...)`) go into it. Set a group's `doc` param to say what it
  does; agents and people read it.
- **Leave the graph ready for the artist.** Lay new nodes out the way **L** (Layout) does in
  the graph, not by hand: columns by depth left to right, each node level with the average
  of what it wires to, separate chains stacked below. `scene.save()` does this for the nodes
  the script made (`scene.lay_out_scripted()`); call that yourself before a backdrop or
  anything else that reads positions. In usdview through MCP, run `layout_graph` on the new
  chunks. Don't move the rest. Frame a new branch with `scene.add_backdrop([...], title=...)`;
  add a note (`scene.add_note(...)`) only where a control needs explaining. Tell the user
  which node to change next.

### Common jobs and modelling

[common-jobs.md](common-jobs.md) has a tried call for each of these; read it before you work one out: naming
a node, a box or ball, a ground, bringing in a file, moving or editing a prim that came from one,
colours and materials, lights and levels that work, aiming, rings and rows of copies, scatters with an
exact count or their own rules, falling objects, units and frame range, ready-made groups, a URDF
robot, department layers, one file per layer, keyframes, a camera move, which branch wins in a Merge.

You can model. When no chunk, file or store chunk makes the object, box-model it with `edit_mesh` (a
cube, then extrudes, loop cuts and moves) or fuse soft forms with `sdf_sculpt`:
[box-model.md](box-model.md) has the steps.

## 3. Edit an existing network

Change the network, don't rebuild it from scratch. Ask before overwriting the user's network
file; otherwise save to a new path.

<!-- script-only -->
```python
from usd_chunks import Scene

with Scene.open("set_network.usda") as scene:
    lift = scene.get_chunk("Transform")        # by node name
    scene.set(lift, ty=2.0)
    extra = scene.create.sphere(lift, prim_path="/set/ball")
    scene.set_output(extra)
    scene.save("set_network.usda")
```

`scene.chunks_in_order()` lists what's there. To find node names without Python, look at
the prims under `/chunks` in the `.usda`.

**In usdview's interpreter**, use `Scene.current()` instead of `new`/`open` (they raise
there). New chunks go into the graph on screen and start switched off if the graph already
has an Output, so finish with `scene.set_output(last)` or `scene.set_view(last)`.
<!-- /script-only -->

## 4. Run and check it

<!-- script-only -->
The script needs a Python with `pxr` and usd_chunks installed (`pip install -e
".[standalone]"`, or the host's Python). Set `USD_CHUNK_DIRS` if it uses the user's own
chunks. Then:

```
python build_set.py
usdchunks validate set_network.usda -v      # every chunk type resolves
usdchunks run set_network.usda -o check.usda
```

Open `check.usda` (or read it).
<!-- /script-only -->
Confirm the prims the description asked for are there. Then check they do what was asked,
as the user would look at it:

- **Sizes and places:** world bounds (`UsdGeom.BBoxCache`). Standing on the ground means the
  bottom is at the ground's top.
- **Anything that moves:** read the bounds at a few frames across the frame range. A dropped
  body goes down, stops moving, and ends resting on the ground. Up is +Y (or +Z).
- **Signs and units:** a value that sends things the wrong way or a hundred times too far is
  the usual mistake.

If a check fails, fix the param on the chunk that is off and check again.
<!-- script-only -->
A misspelled param name raises at `create`, or with `lazy=True` at that chunk's first cook.
<!-- /script-only -->
Tell the user which files you wrote and what's in them.
