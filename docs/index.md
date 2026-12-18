# USD Chunks

usd_chunks turns a short Python module into a node in a graph, a panel of widgets, and a
command you can run from the terminal. Chunks are `.py` files that load at runtime from
the folders you point it at, in usdview or another host.

New here? The [quick start](install.md#quick-start) takes you from nothing to a chunk on
screen.

## Guides

1. [Install](install.md): quick start, fixing things that don't show up, every
   environment variable, building the docs. In Houdini or Blender, use
   [Houdini](houdini.md) or [Blender](blender.md) instead.
2. [Using the node graph](node-graph-basics.md): creating and connecting nodes, shortcuts.
3. [Output, View and ChunkGroup](core-chunks.md): the chunks that organise a graph instead of
   changing the stage.
4. [Expressions](expressions.md): make one param read another, like `@Box.size@ * 2`,
   and use USD's `${NAME}` variables.
5. [Scripting](scripting.md): build a network from Python with `Scene`, in a script or
   in usdview.
6. [Pipeline examples](pipeline-examples.md): CAD to render, a product configurator,
   URDF for Isaac Sim, batch jobs, scatter, breakage, buildings and water, each a script
   you can run.
7. [Chunks, params and groups](chunk-basics.md): what a Chunk is, an example, and a list of
   params and flags.
8. [Writing a chunk](writing-a-chunk.md): a chunk module's `main()`, `config()`,
   `execute()` and `commit()`.
9. [Building a chunk at runtime](runtime-chunks.md): try an idea in the Python
   interpreter before making it a module.
10. [Making a chunk fast](fast-chunks.md): author specs in one change block, do the maths
    in numpy, and what doesn't help (threads).
11. [Undo and redo](undo.md): what Ctrl+Z covers (chunk edits only, by design), on which
    hosts, and what to use for the rest.
12. [Modelling chunks](modelling.md): model a mesh step by step (select, extrude, bevel,
    boolean, sweep, loft and more), with groups that follow the edits.

> In short: a chunk is a Python module. `main()` sets up its params, `execute(node)` does
> the work, and `config()` holds details like its `description` and `category`.

## The graph is USD

usd_chunks has no file format of its own. The saved graph is plain USD:

- **A node is a prim.** Each chunk is a `Chunk`-typed prim. Its params are `inputs:`
  attributes on the prim, and its position is stored with `UsdUINodeGraphNodeAPI`.
- **A wire is a USD connection.** Execution order follows `inputs:chunk` → `outputs:chunk`.
  Passing a value from one chunk's param to another is a connection plus an expression.
- **Each chunk writes into its own layer.** The layers compose into the final result.

At runtime usd_chunks also keeps a dependency graph in Python (`DagNode`) to know what
needs to recook. It is rebuilt from the USD connections when a scene loads, so saving the
stage saves the graph. What a chunk makes is ordinary USD, so a renderer,
simulator or another DCC can read the result without usd_chunks installed.

## Interactive or headless

You write a chunk once and it runs as a panel, as a node, or from the command line with no
UI at all:

```
usdchunks run layout.usda Transform.tx=5 -o result.usda
usdchunks run layout.usda --procedural -o network.usda
```

The first command flattens the result and removes the Chunk prims. The second keeps them,
so the network can be opened again and re-cooked.

`Transform.tx=5` is an override: the chunk's node name, then the param. One row of a list
is named as a script names it, `Chunk.list.<row>.param`, with rows counted from 0:

```
usdchunks run scene.usda Label.labels.0.label_values=chair Scatter.prototypes.1.proto_path=/bush
```

An override that sets nothing stops the run with exit code 1 before anything is written,
and says which chunk and param it named: a misspelt name, a value the param can't read, or
a list's param with no row. `batch` and `sweep` take the same overrides and stop the same
way.

Procedural chunks rebuild their output when the file loads, so a saved network stores the
steps, not a baked result. Chunks that write files to disk do it in a separate `commit`
function. `usdchunks run` calls it once, after every chunk has cooked. See
[`commit()`](writing-a-chunk.md#commit).

### One network, many files

`usdchunks batch` cooks a network once for each file that a glob in it matches:

```
usdchunks batch proxy.usda Reference.file_path='assets/*.usdc' -o 'lib/{1}/{1}.usda' --relative
```

The glob that matches files decides how many runs there are. The other patterns are filled
from what its wildcards matched. Wildcards are used left to right, and `{1}` names the first
match, so it can be used twice. Above, `assets/fern.usdc` becomes `lib/fern/fern.usda`.
Patterns are read relative to the network's folder.

`--relative` writes each file's asset paths relative to it, so the library moves as one
folder. A file whose result is a single root prim names it as its default prim, so a
scene can reference it without a prim path.

Each run is its own `usdchunks run` and cooks once. `--jobs` sets how many run at a time.
`--dry-run` prints the plan, including the folder the patterns were read against and every
file matched, and stops there.

## Background

usd_chunks started as a way to add tools to usdview without writing a `plugInfo.json` and
Qt code for every one. It has grown past that: a chunk works on a USD stage, and usdview is
one of several places you can run it.
