# Using the node graph

## 🚀 Your first chunk node

1. Open usdview. The graph is the **Graph** tab in the **Chunks** panel.
2. **Right-click the empty canvas** and pick a chunk, for example *Mesh*. If the graph has
   no View yet, one is added and connected for you.
3. Change the node's params in its panel and watch the viewport update.
4. To see the output of another chunk you add later, right-click it and choose **Set
   View**. A View is only added for you when the graph has none.

That's all you need for a working chunk. The rest of this page covers connecting several
nodes, keyboard shortcuts, disabled and locked nodes, and working inside a ChunkGroup. For
how the graph is stored (prims, ports, USD connections), see [The graph is
USD](index.md#the-graph-is-usd). For more on Output, View and ChunkGroup, see [Output, View and
ChunkGroup](core-chunks.md).

## Opening the graph

The **Graph** tab shows the graph you're currently in: the top level, or the inside of a
[ChunkGroup](core-chunks.md#chunkgroup) if you're in one. Each graph remembers which of its
views was active when you saved, and opens on that one.

## The Params page

The **Params** tab next to it has two boxes.

- **The group's box**, at the top, is the graph's interface: the params and the chunks
  lofted to it (see [ChunkGroup](core-chunks.md#chunkgroup)). To put a chunk there,
  right-click it and choose **Loft up chunk**. A chunk made from the Params tab's own create
  menu is lofted for you, so it shows where you made it. Click the box's title to fold it.
- **The search box**, below it, finds any other chunk in the graph. Type in it and it shows
  the chunks that match and aren't lofted. The line under the search bar says how many it
  found, and how many lofted chunks above match too. Searching never changes the group's box.

## Creating a node

Right-click the empty canvas to open the create menu. Chunks are sorted by the `category`
set in each module's `config()` (see [Writing a chunk](writing-a-chunk.md#config)). Pick
one and it's added at the cursor.

If you drag a wire out of **any port, input or output,** and let go on empty canvas, the
same menu opens. The chunk you pick is created and connected to the port you dragged from.
The menu isn't filtered, so you can pick a chunk with no matching port. In that case the
node is created without a wire, and no error is shown.

To build a chain quickly, tick **Auto-connect** in the bottom-right corner, next to the
Output badge. Each chunk you then make from the create menu is wired after the selected
node. With no node selected, or several, it goes after the one the active Output or View
shows. The Output or View moves onto the new chunk, and the new chunk is selected, so the
next one goes after it. The box is remembered between sessions.

A node's header shows its icon, name and type (to set an icon, see [Icons in the node
graph](writing-a-chunk.md#icons-in-the-node-graph)). The **⋮** button at its right opens
the same menu as right-clicking the node.

To make a node wider or narrower, drag its right edge. Double-click the edge to go back to
the default width. The width is saved in the file, on the chunk prim's
`ui:nodegraph:node:size`.

## Wiring

Drag from one port to another port of the same type to connect them. A port lights up when
the mouse comes near it, to show you can start a wire there. A port's colour always shows
its type of value.

While you drag, the ports you can drop on get a white ring. Near one, the end of the wire
jumps onto it, turns solid, and the port lights up: that's where the wire lands if you let
go. Away from any port, the end follows the mouse again, dashed.

A few things work differently:

- **Drop a node onto an exec wire to insert it.** The exec wire is the chain wire between
  `outputs:chunk` and `inputs:chunk`. It's split and goes through the node.
- **Shake a node quickly back and forth to disconnect all its wires.** The exec chain is
  joined back up behind it: whatever fed the node now feeds what the node used to feed, so
  taking a step out of the middle doesn't break the rest. Value wires are just removed.
- Connecting a value port writes a real `@Node.param@` expression, so it's an actual data
  connection, not just a line on screen (see [The graph is
  USD](index.md#the-graph-is-usd) and [Expressions](expressions.md)).

## Nothing cooks without an Output or a View

Only chunks connected to the active [View](core-chunks.md#view) cook, or with no active
View, the ones connected to the graph's [Output](core-chunks.md#output). A new chain does
nothing until it's connected to one.
**Right-click the chunk whose output you want to see and choose Set View 2 or Set View 3.**
That connects that View to the chunk's output (creating it if needed) and makes it active.
The slot already looking at the chunk is shown ticked. Until then, the nodes are
set up but don't run. This is on purpose, not a bug.

A graph can have up to two views, numbered 2 and 3. Press `2` or `3` to switch to one,
and `1` to go back to the Output. To end the graph at another chunk, right-click it and
choose **Set Output**. A key only switches to something the current graph has, so you
can't blank the graph by accident.

## Keyboard shortcuts

| Key | Does |
| --- | --- |
| `F` | Frame the selection (or everything, if nothing is selected). |
| `Ctrl+F` | Find a node by name or chunk type (untick Name or Type to search only the other). `Enter` frames the best match; `Ctrl+Enter` frames the next one each press. |
| `1` | Cook to the Output. |
| `2` / `3` | Switch to that view, if it exists. |
| `L` | Auto-layout the selection, or the whole graph if nothing is selected. With a backdrop selected, only the nodes inside it. It collapses the nodes first, and splits a long chain into short branches joined by a Merge (see [Auto-layout](#auto-layout)). |
| `B` | Put a backdrop around the selection (or at the cursor, if nothing is selected). |
| `N` | Add a sticky note at the cursor. |
| `C` | Collapse the selection, or the whole graph if nothing is selected. |
| `D` | Disable or enable the selection. |
| `Delete` | Delete the selection, backdrops and notes included. A deleted backdrop leaves its nodes where they are. |
| `Esc` | Cancel a wire drag, or clear focus. |
| `Tab` | Open the create menu at the cursor. |
| `Ctrl+C` / `Ctrl+X` / `Ctrl+V` | Copy / cut / paste the selection. A selected backdrop comes with everything in it. |
| `Ctrl+D` | Duplicate the selection. A duplicated backdrop goes just below the original. |
| `Ctrl+G` | Put the selection into a new [ChunkGroup](core-chunks.md#chunkgroup). A selected backdrop goes in with everything in it. |

Some keys do one thing on their own and another with `Ctrl` (`D`/`Ctrl+D`, `C`/`Ctrl+C`).
The plain key is the graph action, and the `Ctrl` version is the usual clipboard action.

## Auto-layout

`L` lays the graph out left to right: every wire runs forward, a chain is one straight row,
and the branches into a Merge stack top to bottom in the order of its slots.

It collapses every node it lays out first, as `C` does, so each is only its header and the
network packs tightly. ChunkGroups, views and locked nodes stay as they are. Double-click a
header, or press `C`, to open a node again.

Before it lays out, `L` shortens long chains. Chunks that don't build on each other move
onto branches of their own, joined by a Merge where the chain ended. A chunk stays on the
branch of the chunks it reads from, so a Transform stays behind the Mesh it moves. A
chunk that builds on an earlier branch, and on nothing after it, moves up into that branch:
a Set Display Color on the box joins the box's branch even if a sphere was made in
between. It doesn't move if a chunk it would pass reads what it writes.

Param wires make it shorter still. When chunks in a chain pass the same value along, each
reading it from the chunk before it (a Transform's Prim Path wired to the Mesh's, a Set
Display Color's wired to the Transform's), `L` wires each of them to where the value comes
from, the Mesh. Each such chunk then starts its own branch from that chunk, so the Mesh
fans out to the Transform and the Set Display Color side by side instead of leading a chain
of them. A param that does more than pass a value on (`@Box.prim_path@/lid`) keeps its wire.

Each of them keeps an exec wire, from the chunk its params read. A chunk left with param
wires and no exec wire gets one back the same way when you press `L`.

The scene cooks the same as before. A Merge reads like a chain: its top branch cooks
first, each branch below sees the ones above it, and the bottom branch wins. So branches
that keep the chain's order give the same result. If the chain fed one slot of a Merge,
its branches take that slot's place instead of adding a second Merge.

Which chunks build on which comes from their last cook. A chunk that hasn't cooked, is
disabled, reads the whole stage or writes into a file layer stays where it is, and no
chunk moves past it. Merges, Switches, Dots, views, Outputs, ChunkGroups, Edit Targets
and locked nodes are never rewired, and a chain is not split across backdrops. A chain
shorter than three chunks, or one whose branches would not be shorter, is left alone.
Pressing `L` again changes nothing more.

The rewired chunks cook again once, as after any rewire.

## Backdrops and sticky notes

A **backdrop** is a coloured box that frames part of the network. Select some nodes and
press `B` to put one around them. Drag its title bar or its edge and every node inside
moves with it. A node counts as inside when the middle of its title bar is in the box.
Drag the bottom-right corner to resize it. Clicking or dragging in the middle of a
backdrop still does what it does on the empty canvas: box-select, or right-click to add a
chunk.

A **sticky note** says what a part of the network is for. Press `N` to add one at the
cursor, then type. Drag it anywhere on its body.

Both are also in the chunk menu (`Tab` or right-click on the canvas), at the bottom, and
you can search for them there.

Double-click either one to edit its text. Right-click its title bar (or anywhere on a
note) to change its colour, fit a backdrop around its nodes, lay out the nodes inside it,
cut, copy, duplicate, put it in a ChunkGroup, or delete it. Select a backdrop and press `L`
to lay out only the nodes inside it. Wires to nodes outside the box are ignored. A plain
`L` keeps every backdrop whole: its nodes are laid out inside it, and the box moves as one
block, with its notes.

Cut, copy, duplicate and `Ctrl+G` on a selected backdrop take everything in it: its nodes,
and the backdrops and notes inside it. `Delete` removes only the backdrop and leaves its
nodes where they are.

Both are saved in the scene as USD `Backdrop` prims next to the chunks. Undo covers them
too. Scripts can make and change them: see [Scripting](scripting.md#backdrops-and-notes).

## Which chunk made this prim?

Select a prim in the viewport and the graph shows which chunks it came from:

- The chunk that **made** it gets a gold ring tagged *made*.
- Each chunk that **changed** it (moved it, bound a material, set a property) gets a teal
  ring with a number: 1 changes it first, and the highest number wins a value they both set.
- A prim inside an asset that a chunk referenced in (a mesh inside a Reference chunk's
  asset) has no chunk of its own. The chunk that **brought it in** gets a lavender ring.

A chunk inside a ChunkGroup you're not looking into rings the group's node. The line at the
bottom of the graph says the same in words, for example
`/World/house/walls ← made by House · changed by Transform3, Paint`. Click a name to jump to
that node, or **frame them** to fit them all in view. Select several prims and the
graph rings every chunk that made or changed any of them.

The other way round, right-click a node and pick **Select Its Prims**. The viewport selects
what that chunk made (the outermost prim it made, such as `/World/house`, not every board)
and each prim it changed.

None of this slows a big scene down. It's worked out from the selected prims' own layers,
only when the selection changes, and nothing happens while you cook or orbit.

## Disabled and locked nodes

A **disabled** chunk (`D`) stays on the canvas, greyed out, so you can turn it back on. It
doesn't cook or produce output.

A **locked** node comes from a layer you don't own, such as a
[ChunkGroup](core-chunks.md#chunkgroup) loaded as a reference, sublayer or payload. It has
an amber header and can't be moved, not even by auto-layout, which works around it. You
can still edit its params. Your edits are written as an `over` in your own edit target, so
a shot can change a shared sequence's params without changing the sequence file.

## Going inside a ChunkGroup

Double-click a ChunkGroup node to go inside and work on its contents as a separate graph,
with its own views. New chunks you create while inside a group are added to that group.
See [ChunkGroup](core-chunks.md#chunkgroup) for how params are shared with the outside
(lofting).

## usdview's panels during a drag

While you drag a slider or a gizmo, the viewport shows every step, but usdview's prim tree,
property view and the panels under it wait until you let go. They catch up once a second
during a long drag. Refreshing them after every step made each step slower: the property
view measures the selected prim's bounding box again each time, and with the root selected
that is the whole stage.

## Auto quick save (usdview)

Tick **Chunks > Auto Quick Save** to have usdview keep a copy of your network while it has
changes you haven't saved. It is off until you turn it on, and the setting is your own, kept
between sessions.

Every 2 minutes, if you edited the network (params, wires, nodes moved, backdrops), usdview
copies it into your own user folder, not beside the shot: `%LOCALAPPDATA%\usd_chunks\autosave`
on Windows, `~/.cache/usd_chunks/autosave` elsewhere. Each network has a folder there, and
each session writes one file in it, named by when it started:
`shot_2026-11-24_14-30-05.usda`. Cooking, playback and File > Reload aren't edits, so a
network you only look at writes nothing. You never need to go there yourself.

When you open a network that has quick saves newer than its file -- at launch or with
File > Open, after a crash or a quit without saving -- usdview asks before the network's
chunks load:

- **Recover** (with several quick saves, one button each, newest first: **Recover latest
  (2026-11-24 14:30)**, **Recover earlier (2026-11-24 11:02)**, ...) opens the quick save's
  network in place of the saved one. The network stays unsaved until you save it, and the
  quick save is kept until then.
- **Discard** (**Discard all**) deletes the quick saves and opens the network as saved.
- Closing the question without choosing keeps them, recovers nothing, and asks again next
  time. **Show Details...** lists where they are.

**Chunks > Save Scene** to the network's own file deletes its quick saves. Saving it under
another name keeps them, as the network's own file still lacks the changes. The 10 newest
quick saves of each network are kept, and any quick save older than 30 days is deleted.

`USD_CHUNKS_AUTOSAVE_MINUTES` sets how often, and `0` keeps quick saves off for everyone;
`USD_CHUNKS_AUTOSAVE_DIR` puts them somewhere else (see
[Environment variables](install.md#environment-variables)). Quick saves already on disk are
offered either way.
