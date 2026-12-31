# Changelog

Notable changes to usd_chunks. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Each version's docs are at
<https://huginstudios.github.io/usd_chunks/>, with a version picker in the header.

This file starts with the first release; development before that is in the commit history.

## [Unreleased]

### Changed

- Edit Mesh holds the latest mesh instead of every edit as a step. A new edit in the viewport puts
  the one before it into the mesh, and Ctrl+Z takes edits back; Apply does it from a script. A
  hand made of 130 edits is one node that opens in 0.3 s (10 s before) and saves in 26 kB (446).
  Keep Steps keeps the rows as before, for a model whose first mesh will still change. Saved
  scenes open with their steps, which the next edit applies. See `docs/modelling.md`.

### Fixed

- Opening a saved scene no longer runs its simulations again. An RBD Solver with Live Settle
  was never kept when the scene was saved, nor was any chunk below it; a project copied or
  moved to another folder missed everything that was kept; and a server that keeps its scene
  on a worker thread, such as the chunks MCP, stored no cook in the cook cache at all.
  Chunk authors get the hooks `open_key` and `read_back`, see `docs/writing-a-chunk.md`.

### Added

- Write To Disk on the RBD Solver and the Particle Solver: the bake is written to a file
  beside the scene (`bakes/<chunk name>.usdc`, or Bake File), and opening the scene plays it
  instead of simulating, also where MuJoCo or taichi isn't installed, such as the browser
  editor. When the solver's inputs have changed since, the readout says so and the file
  still plays until the next Run. Saving the scene writes the bake beside it. Chunk authors
  get the same through `sim_bake.add_disk_params`, `sim_bake.landed` and `sim_bake.load`.
  See `docs/breakage.md`.
- Pose Articulation throws switches. When the part a joint moves has the relationship
  `usdchunks:switch:prim` (a lamp) and the string `usdchunks:switch:variantSet` (one of the
  lamp's variant sets, with Off and On), posing the joint past half way selects On, and back
  Off. For two other variants, set the token[] `usdchunks:switch:variants`, off first.

### Changed

- A new Scatter Brush starts at Radius 1 and Strength 1, not 10 and 0.5, so a first dab
  paints a small spot fully instead of a wide, faint one. Scenes already saved keep the
  paint they have; an unchanged Radius or Strength in them now paints new strokes at the
  new values.

### Fixed

- `scene.set(node, steps=[...])` (and MCP's `set_params`) cooks once for a whole list of rows. It
  cooked after every value: 20 Edit Mesh steps cooked 441 times.
- KITTI Writer takes Pillow 13. It asked for Pillow below 13, so where 13 was installed the
  dependency check counted Pillow as missing, and a load that failed for another reason
  said "it needs Pillow>=10,<13, which is not installed" instead of the real cause.
- `scene.export()` of a network that hosts another by a relative path no longer warns
  "Could not open asset" for it. The result was already right.
- A Reference chunk pointed at a saved network by a relative path (`groups/stairs.usda`)
  hosts it, as an absolute path does. It looked for the file from the working directory,
  found none, and put the network under /<file name>, where its chunks made nothing.
- Nudge works on a mesh of any size. Its Size was 0.25 scene units with a slider that
  stopped at 5, so on a 100-unit grid a stroke landed between the points and moved
  nothing. A new Nudge now sizes its brush to a tenth of the mesh, follows the mesh's
  size until you set Size yourself, and its status line says when Size is smaller than
  the gap between points.
- Scatter Points shows Proxy Share once Proxy is Bounds or Full. It stayed hidden, and a
  script that set it was warned the value had no effect, though the proxy used it.
- `scene.create.<name>` for a name it doesn't have names the chunks close to it, or says the
  USD has no MaterialX node definitions when a MaterialX shader is asked for in one without
  them (pip's usd-core), instead of always asking "is USD_CHUNK_DIRS set?".
- `scene.create.light(intensity=...)` works on a branch the network's output doesn't show. The
  Light was blocked there and never cooked, so the params its cook builds weren't there yet and
  the call raised "has no param 'intensity'".
- Property Editor no longer adds an edit for a float or color it only showed. Its float32
  value (0.18 read as 0.18000000715) and the widget's 0.18 counted as different, so a
  frontend refreshing the widgets added `inputs:diffuseColor = ...` lines nobody set.
- A Vector made with no name no longer logs "Ill-formed SdfPath" on every cook or draws ports
  nothing can be wired to; making one warns instead, since its values can't be saved: give
  it a name, `chunk.Vector("name", ...)`.
- `scene.create.<chunk>()` on a chunk whose module can't load (a package missing) says so and
  names the error, instead of failing with "not enough values to unpack".
- `usdchunks show custom_widget`, and anything else that runs the Custom Widget example with
  no Qt app, describes it instead of ending the process with no message: the example made
  its button in `main()` even with no Qt app to make it in.
- `scene.set(chunk, target=...)` sets the param named `target` (Emit, Attach, Frame Camera, Snap
  To Surface and four more) instead of raising "got multiple values for argument 'target'".
- A network with a chunk that loads as a placeholder (its module missing, renamed or off
  `USD_CHUNK_DIRS`) shows the chain wired above it again: the view stopped at the
  placeholder and left everything above it muted, so a terrain with its flatten chunk
  missing drew an empty viewport.
- Reload Chunks reads again the helper modules beside the chunks too (`mesh_edit`,
  `solid_field`, `groom_core`), which the modelling and groom chunks keep in `sys.modules`:
  an edit to a helper now runs after Reload Chunks, and in the browser Rock no longer stays
  failed, until the page is reloaded, when it first loaded before SciPy had.

- Rest On Surface sets a prim with PointInstancers (a Swedish House, with its windows and roof
  tiles) down on what is drawn: it counted the prototypes under an instancer, which sit where
  they were modelled and not where the instances are, and held the house about 1 m off the
  ground. Prototypes are not a surface to rest on either.

## [1.0.0] - 2026-12-18

### Added

- Hair and fur chunks, in `chunks/groom/`: Groom Guides grows guide strands on a surface,
  styled by key guides you drag in the viewport; Groom Hair fills in dense hair between them
  in three layers (undercoat, main coat, guard hairs), with a preview share and camera level
  of detail; Groom Clump, Groom Bend, Groom Curl and Groom Frizz shape it, stacked in any
  order; Groom Look colours it with MaterialX's `chiang_hair_bsdf`. All of it is plain USD
  `BasisCurves`. See `docs/groom.md`.
- Edit Instances chunk: moves, turns, sizes or removes single instances of a scatter by hand.
  Put it after Scatter Points; with it selected, press B in usdview's viewport and click an
  instance to get a row and a handle to drag it by. An edit finds its instance by where the
  scatter put it, not by number, so a new seed never hands it to another one. See
  `docs/edit-instances.md`.
- A chunk can react to a simulation below it, frame by frame: a module with
  `reacts_to_solver=True` in its config, or a `reacts_to_solver(node)` hook, is cooked at each
  frame as the RBD Solver steps an articulation with a motor (not when it settles), and reads
  where the solver had a body or a joint at the frame before through
  `chunk.cooking_frame(node)` and `chunk.solver_stage(node)`. What it writes (a drive target)
  drives the next step: a controller in the loop. The RBD Solver then writes each driven
  joint's simulated position as `state:angular:physics:position` (or `linear`), kept at every
  frame of the bake. The animated chunks above that no reacting chunk is above are sampled
  before the solve, as without one, so a collider they move moves in it. A solver opts in with
  a `steps_frames(node)` hook (True when its solve steps) and `key_bake.stepper(node)`;
  `chunk.stepped(node)` tells a chunk whether a solver is stepping it or a range is only
  sampled (an export), and `chunk.stepped_below(node)` whether a solver below will step it at
  all. A stepping solve is never read back from the cook cache. See "Reacting to a solver
  below" in `docs/writing-a-chunk.md`.
- Poly Reduce: Thin Pieces mode, for foliage made of loose pieces (conifer needles, leaf
  cards). It keeps Keep % of the pieces and grows each one kept, so a far tree looks the same
  with a fraction of the triangles; the trunk and branches stay whole. Reduce, which shrinks
  each needle, left conifers bald. Foliage picks the pieces by mesh or material subset name
  (leaf, needle, twig, ... by default). In a forest scene, 25% took the trees from 19.2M
  triangles to 5.3M, and a rendered frame from 18.8 GB of RAM to 9.4 GB and from 7.6 GB of GPU
  memory to 4.6 GB.
- Auto-layout (`L`) shortens long chains: chunks that don't build on each other go onto
  short branches joined by a Merge, and a chunk moves up beside the branch it reads from.
  The scene cooks the same. Which chunks build on which comes from what each one's last
  cook read and wrote. Chunks that pass one param value along a chain (a Prim Path) are
  wired to where it comes from, and fan out from that chunk side by side. A chunk with param
  wires and no exec wire gets one from the chunk they read. See
  [Auto-layout](docs/node-graph-basics.md#auto-layout).
- CAD Import: Origin. Bottom Middle moves the assembly so the middle of its base sits on the
  location's origin (along the stage's up axis), as a SimReady asset has it; Centre uses the
  middle of its bounds. As In File, the default, keeps the CAD file's origin as before. A part
  drawn metres from its file's origin made a rigid body Newton's MuJoCo Warp could not step.
- RBD Solver honours UsdPhysics collision filtering: `physics:collisionEnabled` on a collider
  (it touches nothing and adds no mass) and on a joint between two links,
  `PhysicsFilteredPairsAPI`, and `PhysicsCollisionGroup` with its filtered, inverted and
  merged groups. The same USD now collides the same way here as in PhysX and Newton. Up to
  30 collision groups among the colliders of one solve. A collision prim is built as one
  body, so a filtered pair or a group naming only some of the colliders under it is ignored,
  with a warning.
- Scatter Points: Rules Per Row. Turn it on and each Prototypes row gets Fields, a slope band,
  its own Spacing, and Keep Away From / Stay Near the rows above it. A row with a rule is
  placed in a pass of its own, so one Scatter Points can lay out every layer of an island.
  Off (the default), rows scatter as before and the rule params stay hidden.
- Noise Field has a Fractal pattern: layered OpenSimplex2 noise for land and rock, with
  Detail, Roughness, Warp, Erosion and Ridges, read on the ground plane or in 3D. It paints
  a 0..1 primvar and moves nothing, so a shaper chunk can move the points by it. Patches,
  today's blobs, stays the default and needs nothing new; Fractal asks to install
  `pyfastnoiselite` the first time it cooks. Presets fill a tested look.
- Noise Field: below a drag (a handle, or a slider once sliders drag), each step paints the
  last values again instead of working the noise out over every point; the release paints in
  full.
- Keys on params, a first step towards animation in chunks: `chunk.set_key(param, frame,
  value)`, `chunk.get_keys`, `chunk.is_keyed`, `chunk.clear_key(param, frame)` and
  `chunk.clear_keys`, on number and vector params. Keys are time samples on the param's
  `inputs:` attribute, beside its value, so they are saved in the network. Keying cooks the
  chunk again, as a new value does. See "Key params" in `docs/scripting.md`.
- `chunk.key_source(param)` and `chunk.value_at(param, frame)`: a param wired to another with
  a plain `@Node.param@` takes that one's keys, so one keyed param can animate many.
  `chunk.key_value(keys, frame)` gives the value keys hold at a frame. See "Baking keyed
  params" in `docs/writing-a-chunk.md`.
- Keys animate any chunk: in a host with a timeline, a keyed param's value (and that of each
  param wired to one) is the keys' value at the current frame, and a frame change sets it as
  moving the slider does. The chunk cooks, and so does every chunk below it: a grid keyed to
  grow carries the Scatter Points on it as the timeline scrubs. A frame whose keyed values are
  the last one's cooks nothing. The slider value saved in the file stays as it was.
  `Scene.export` and `Scene.commit` cook every animated chunk, keyed or below a keyed one, at
  each frame of the stage's frame range and write them as time samples. A camera's keyed focal
  length or focus distance animates with no code in the Camera chunk. A chunk that bakes its
  keys itself declares `reads_keys=True` in its config and is cooked once. A chunk that bakes
  a range says which frames with a `baked_frames(node)` hook: while it cooks, the animated
  chunks above it hold those frames as time samples, and a frame change does not cook it
  again. The RBD Solver and the Particle Solver do, so they follow a keyed pose. See "Baking
  keyed params" in `docs/writing-a-chunk.md`.
- Transform's keyed translate, rotate and scale (wired to a keyed param too), and Pose
  Articulation's keyed joints with their drive targets, read the frame like any chunk's
  keyed params, so a solver downstream follows them. Pose Articulation's helpers for posing in memory (`rest_locals`, `posed_locals`,
  `rest_locals_reader`, `upstream_is_animated`) let a chunk downstream bake a range over
  keyed joints.
- A keyed param's field is green, brighter while the timeline is on one of its keys, with its
  key frames as the tooltip. It shows the value at the current frame, and a value typed into
  it keys it there. Its right-click menu has Set Key (Replace Key on a key's frame), Clear Key
  and Clear All Keys.
- Dragging a keyed param's handle keys it at the current frame, with the value it was dragged
  to; its slider stays as it was. On a param wired to another, the drag keys the source and
  the wire stays.
- `chunk.Gizmo(..., marker="cube")`: a translate, rotate or scale handle drawn as a shape
  ("cube" or "sphere") at its anchor whenever its chunk is selected, like a one-number handle,
  so it can be seen and clicked. For a handle on a locator the chunk makes, which nothing in
  the scene draws. The marker is recorded on the chunk prim with the handle's other settings,
  for the host to draw; a marker on a shape handle, or an unknown shape, fails at load.
- Pose Articulation writes each joint's start state (`PhysicsJointStateAPI`, mirroring its
  drive target, time samples included), so a posed robot starts in that pose in PhysX
  instead of snapping to rest on the first step. `write_joint_state(joint, axis)` does the
  same for a chunk that writes its own drive targets.
- Pose Articulation's Max Force caps each joint motor it targets
  (`drive:<axis>:physics:maxForce`): how hard a gripper squeezes. 0, the default, keeps what
  is authored upstream.
- `usdchunks run`, `batch` and `sweep` set one row of a list the way a script does:
  `Chunk.list.<row>.param=value`, rows counted from 0
  (`Label.labels.0.label_values=chair`, `Scatter.prototypes.1.proto_path=/bush`). A row past
  the end grows the list, as `scene.set` does.
- Modelling chunks, to model a mesh step by step in the network: Select, Group Edit and
  Delete pick and combine groups of faces, points or edges; Move Points, Nudge, Edit Mesh,
  Extrude, Inset, Knife Cut, Loop Cut, Boolean, Bevel, Deform, Displace, Subdivide, Mirror,
  Bridge, Solidify, Separate, Normals and UV Project edit it; Profile Solid, Revolve, Sweep,
  Loft, Rounded Box, Superellipsoid and Boxes make solids; Copy to Points, Snap to Surface,
  Rest On, Rest On Surface, Rope, Cable, Lattice Cage, Lattice and Rock place, hang and shape
  things. Groups follow the edits below them, and every box that takes a group takes
  selection text too (`faces 0-11`, `* ^top`). See `docs/modelling.md`, with its known gaps,
  and `examples/scripts/mug_door_table.py` and `jar_bowl_panel.py`. Boolean and the outline
  language's shapes need manifold3d, and Rock scikit-image; each chunk asks for what it needs.
- Melt: melts scattered rocks into each other and into the ground with soft fillets, through
  signed distance fields. Each group of touching rocks becomes one mesh with the ground's
  material and a `melt` primvar (1 on the rock, 0 on the ground) to mix materials by. Keep
  Parts leaves trees and scanned rocks as they are and raises the ground round each foot;
  Draft melts at half the Resolution while a scene is laid out. Moving one rock melts again
  only what it reaches. Needs scipy and scikit-image. See "Melt" in `docs/modelling.md`.

### Changed

- A handle move cooks its chunk, and every chunk below it, once. Each param the handle set
  cooked them on its own: a Transform handle cooked three times per mouse move.
- The node graph builds a node's params panel when the view first gets close enough to show
  it, not all at once when the graph opens. In usdview a 300-chunk network opened with none of
  its nodes on screen spent 31 s building panels it then didn't show, and now builds none. Until
  then a node is drawn at the height of a built node like it, or an estimate from its params,
  and auto-layout (`L`) spaces it at that height.
- A node's params panel in the graph takes about a third less time to build. In usdview the
  first dive into a group of 14 open nodes builds their panels in about 3.1 s of CPU instead of
  4.3-5.3 s. The panels look the same.
- The open and cook caches recognise the same `usd_chunks` code by what its files hold, not
  by where they are and when they were written: a second worktree, a fresh clone or a
  checkout that rewrote unchanged files reads cached results back instead of cooking every
  chunk again.
- An update to the node graph, the widgets or a host app (usdview, Houdini, Blender) no longer
  empties the open and cook caches: the next open reads cached results back instead of cooking
  every chunk again. Only changes to the rest of `usd_chunks` or to a chunk's own folder do.
- Editing a chunk whose cook is cached no longer stalls for about 0.7 s while the cook cache
  checks its size. It read each file's size one by one (17,000 files in a full 2 GB cache)
  and now reads the folder in one listing (~35 ms). In usdview the stall came half a second
  after the last edit, so right after a slider drag stopped.
- Checking whether a chunk's packages are installed no longer runs pip. When one was not in
  the saved package list (a package that is not installed, say), the check ran `pip list`
  twice, about 1 s, on top of reading what Python can import; now it only reads. A package
  that only pip could see, and this Python cannot import, no longer counts as installed.
- The node graph no longer rebuilds every wire after each cook, or when a number changes. In
  usdview a keyed turntable plays at about 47 ms a frame instead of 80, and a single edit
  takes about half as long. Wires are still redrawn when one is made or cut.
- A folded node builds its params panel the first time it is opened, not when the graph is
  drawn. In usdview the first dive into a group of folded nodes takes about 0.3 s instead
  of 1.5-4.7 s; opening a node for the first time takes a moment longer (0.2-0.7 s).
- **Breaking:** Scatter Points: Prototypes rows that name the same prim (and the same variants)
  share one prototype prim, so a renderer loads that asset once. Before, each row made its own
  copy: a forest with the same firs in two rows used 2.7 GB more RAM and 1.5 GB more GPU memory
  in Storm. The prototype prims are numbered once per prim, so in a scatter with such rows a
  later row's `Prototypes/proto_N` path changes; a chunk that named one by path should name
  the first row's.
- In usdview, dragging a slider or a gizmo refreshes usdview's prim tree and property view
  when you let go (and once a second during a long drag), not after every step. The viewport
  still shows each step. See
  [usdview's panels during a drag](docs/node-graph-basics.md#usdviews-panels-during-a-drag).
- **Breaking:** Auto-layout (`L`) collapses the nodes it lays out first, so each takes only its
  header's height. Press `C` or double-click a header to open one again.
- Auto-layout (`L`) never draws a wire backwards: each node sits right of everything wired
  into it. A chain is one straight row, the branches into a Merge stack in slot order and
  pack as tightly as their columns allow, and a branch nothing feeds starts just left of what
  it feeds instead of at the far left. A wire keeps its row clear of nodes.
- A chunk no longer warns that it "reads prims that ... edit, but isn't wired above it" about
  a branch after its own in a Merge it feeds. A Merge reads like a chain, so that branch is
  below it, the way a chunk after it in a chain is.
- Scatter Points: Sampling Tiles fills its tile about four times faster, with the same
  points. Changing the seed, spacing or scales of a Tiles scatter spent most of its time there.
- **Breaking:** RBD Solver: two links joined by a joint no longer collide with each other
  where the base is fixed to the world (a motorised robot anchored on its mount) or the joint
  is kept out of the tree (`physics:excludeFromArticulation`), as UsdPhysics says unless the
  joint's `physics:collisionEnabled` is true. MuJoCo already parted a body from its parent
  everywhere else. To keep a pair colliding, set `physics:collisionEnabled = true` on their
  joint.
- Scatter Points: below a drag (a handle, or a slider once sliders drag), each step keeps the
  last layout and drops it onto the ground as it is now, instead of scattering again; the
  release scatters in full. A drag on the scatter's own params still scatters on every step.
- Scatter Points, Sampling Tiles: what depends only on the ground (slope bands, their cells and
  search trees) is worked out once per ground, not once per rule row. Same layout; seven rows
  on a 700 x 700 ground cook in 6.0 s instead of 10.6 s.
- Scatter Points: a Density Field lookup no longer splits the ground into grid cells it never
  reads when scipy is installed. Same weights; about 1.6 s less on an island recook with two
  scatters on a 700 x 700 ground.
- Proximity Field and Scatter Points' Grow Near weigh each source only as far as it reaches:
  with sources of very different sizes (boulders beside grass tufts), every point used to look as
  far as the biggest one. Same values; an island with 60,000 rocks and plants recooked after one
  change in 30 s instead of 36 s.
- Proximity Field: below a drag, each step paints the last full cook's values again instead of
  weighing every vertex afresh; the release paints in full. Changing its own settings in a
  drag still weighs afresh.
- A slider drag in the Params panel or on a node is a drag, as a handle drag is: the chunks
  below may cook a preview meanwhile (`chunk.preview_cook`) and cook in full on release. A
  drag whose steps take longer than a quarter of a second cooks where the mouse rests and
  where it is let go, instead of on every step it moves: dragging a slider above a slow
  network no longer freezes it for a whole cook per step.
- Mesh: a Grid builds about 30 times faster (700 x 700 points: 2.2 s to 0.08 s), with the same
  points, faces and UVs as before.
- Scatter Points, Sampling Tiles: a Count well below what the ground holds cooks about twice as
  fast (4,000 stones over a 260 m island: 22 s to 10 s), with the same layout as before.
- A handle drag whose cooks take 50-250 ms keeps cooking while the mouse moves, as often as
  leaves the viewport half its time, instead of freezing until the handle rests or is let
  go. Slower cooks still wait for the rest or the release. Whether a drag is slow is judged
  on a running average of its cooks, so one spike does not slow it, and the 1/30 s between
  drag cooks counts from when the last one began, so a 45 ms cook runs about twice as often.
- A chunk wired below many others (the end of a long chain, or below a Merge of many branches)
  cooks faster: each cook looked up the parents of every chunk wired to it, one by one. With 300
  chunks wired to it, that took 7.5 ms a cook and now takes 0.35 ms.

### Removed

- **Breaking:** RBD Solver's set-down goal (`setDown:*`, added in 1.0.0-rc.3). The RBD Solver
  now ignores a `setDown:*` goal on a robot, so a network that wrote one for it (Robot Policy's
  Set-Down Aim) solves without the correction. A chunk above the solver that reacts to it does
  the same, frame by frame, from what it reads of the simulation (see "Reacting to a solver
  below" in `docs/writing-a-chunk.md`), and works under any solver that steps.

### Fixed

- A network with an AMD MaterialX Library chunk opens with no cached material catalog
  when the library can't be reached (offline, in the browser editor, or when its server
  refuses the request): the chunk says "Catalog lookup failed" in its status instead of
  failing the cook, which stopped `Scene.open`.
- A chunk saved inside a chunk that can't load (its module is missing, or needs a package
  not installed yet) stays where the file put it. Opening such a network in usdview or the
  browser editor gave each one a new, unwired copy in the graph above, which was blocked.
- Render Product no longer warns that a Windows path such as `C:/renders/beauty.png` is
  relative when the network is opened in the browser editor, on Linux or on macOS.
- A group with no Output or View inside cooks again when its last chunk is also wired
  straight to a chunk outside it, as networks saved before Ctrl+G dropped crossing wires can
  be. That wire made the last chunk look taken, so the group had no end, handed on nothing,
  and every chunk in it stayed held: the living-room demo drew no bowl or apples in usdview,
  and in the browser editor nothing at all.
- A cook read back from the cook cache or the open cache defines the parents of its prims as a
  cook would. Its `/World` was a `def` or an `over` by what else was defined where it was
  cooked, so two Meshes under one parent, read back in the other order, left one rock with
  only an `over` above it. It was not in the scene, and the Transform below it was blocked:
  "/World/rocks/a is made by Mesh1, which isn't wired above Transform".
- A new node not yet wired in shows the params its menu picks: a Mesh switched from Cube to
  Grid kept showing the Cube's params, in usdview and in the browser editor. A node held
  until it is wired is blocked, which dropped its params' notices, and muted once the graph
  recooks, which skipped its callbacks. The param widgets now set a held node's values with
  `set_param_visibly` (moved to `chunk_notice`; `engine.set_param_visibly` still works), and
  Mesh's show/hide callback runs `without_edit_context`, so a muted Mesh runs it too.
- A reopened Mesh (Cube, Sphere, Torus, Cone, Tube, Grid, Ground, Plane) shows its shape's
  params again. One whose cook took 50 ms or more (a dense torus, or any shape on a busy
  machine) was read back from the cook cache on reopen and showed none of them.
- A network built in `chunk.change_block()` no longer blocks a Transform below a Mesh that was
  made after another branch but merged before it. The Mesh's first cook saw that branch
  define `/World` and wrote only an `over "World"`, so the Transform, which doesn't see that
  branch, found the rock undefined: "/World/rocks/b is made by A, which isn't wired above
  MoveB". A first cook now writes `def` for a parent that only a branch it doesn't see defines.
  A later cook that sees another branch define the parent keeps the `def` and doesn't count it
  as a change, so the first edit after merging doesn't recook everything under `/World`.
- Picking a chunk that can't load (a library this Python lacks, an error in its module) now says
  why in the Flet, ImGui, Blender and web editors, instead of creating nothing without a word.
  The log names the module too, where it said "Could not load module None".
- An edit made after undoing a param back to its default is saved and can be undone. Change a
  param, Ctrl+Z, change it again: the view followed, but the file kept no value for it (lost on
  reopen), and Ctrl+Z skipped that edit and every later one to go further back.
- Duplicate Prim copies an instance with its reference or payload, so its geometry comes along.
  It came out as an empty prim. A reference to a prototype inside the copied prim points at the
  copy's prototype, also when the instance is inside an asset the stage references.
- A chunk whose cook was read back from the cook cache no longer cooks again at every edit on
  another branch of the same Merge. Read back, what it reads was unknown, so it counted as
  reading everything, and each cook read it back again. Its next cook now runs the module once,
  and after that it is skipped as usual.
- A new Light or Prim no longer logs "light_type: '' is not one of [...]": a Menu declared without
  a default starts at its first item without a warning. A value that names no item still warns.
- A list row taken away (Scatter Points' Prototypes, a Wedge range) stays gone after a save:
  the file kept it and it came back on reopen. Undo of a row added (a click in Edit Instances)
  takes the row away again, and undo of a row deleted brings it back; before, the list kept
  the rows it had.
- Opening a network cooks a chunk below a chunkgroup once, after the group's inside. It
  cooked first without the group's result and again for each group above it: a turntable
  below two groups cooked three times on every open.
- A Light opened with a network cooks once, with its saved values, and so do the chunks
  below it. Its first cook used its defaults and it cooked again once the values were
  restored.
- MaterialX Shader: a menu on a number or colour input changes the material. Picking TRS for
  place2d's Operation Order, a ramp or noise type, triplanar's Up Axis or luminance's coefficients
  wrote the option's name onto an int or colour input, which failed without a word, so nothing
  changed. The input now gets the value the option stands for. Such nodes also no longer log
  "'0' is not one of [...]" when created.
- An edit above a chunkgroup reaches the chunks inside it that read what changed, right
  away. Before, a Scatter inside a group kept scattering on the ground as it was before the
  ground grew, until the next dive in or out of a group, wire or view switch, which then
  cooked every chunk in the group. An edit inside a group no longer has that next view
  switch cook the whole group again either.
- A group on a Merge's branch no longer cooks again, every chunk inside it, when a chunk on
  another branch cooks. With two groups on one Merge, every dive out of a group, wire or
  view switch after an edit cooked the whole network.
- A Merge's branches cook one after the other, top input first, whatever their lengths. A
  chunk that reads what an earlier branch makes cooks again when that branch changes, or when
  a chunk on it is disabled. Before, an edit on one branch left such a chunk with its old
  result, and a file opened again could cook it before the branch it reads was done.
- A network opens when a file it names is missing (moved, or opened on another machine). One
  missing file used to abort the whole open with "path for attribute value does not exist". Now
  a warning names the chunk and the file, the path is kept, and only that chunk fails to cook.
  Setting a missing file by hand is still refused, and that error now names the chunk and the file.
- In a graph with no View and no Output, a Merge's bottom input stays the strongest when the
  file is opened again, or another chunk is made. The longest branch used to win.
- A chunk that names a prim nothing has made is no longer blocked by a chunk on another
  branch that only makes the prim's parent (`/World` for `/World/roots`).
- In the first file a program opens, a chunk that reads a prim from a branch it is not wired
  to says so right away, as in every file opened after it. It used to say so only at the
  first edit.
- The `chunkgroups/examples/variant_switch.usda` example shows its variants when opened. Its
  Set Variant sat beside the two References instead of after them, so an editor's Output showed
  only the empty prim.
- Undoing a change that takes a node out of the graph also moves the other nodes back to
  where they were. They stayed put until the graph was opened again.
- A chunk wired to another only by a param wire is below it in a file opened again, as it
  was before saving: it sees what that chunk made. It used to lose it on reopening, and
  was blocked ("isn't wired above") if it read a prim that chunk made.
- A node whose cook failed says why when you hover over it. It only said that the cook had failed
  or been cancelled, and the reason went to the console. A node blocked by a missing wire could
  also keep the text of an earlier failure.
- **Breaking:** `usdchunks run`, `batch` and `sweep` stop with exit code 1, before writing
  anything, when an override sets nothing: a misspelt chunk or param, a value the param can't
  read, or a list's param named without a row. The error names the chunk and the param. Before,
  the run printed `Param not found` and cooked the saved value, and
  `Label.labels.label_values=x` set no row and printed nothing at all. A job that passed an
  override its network doesn't have now fails: fix or drop the override the error names.
- A network saved with an older version of a chunk opens when a param of that chunk has since
  become a list or a group (a text box turned into rows). The saved value is skipped with a
  warning; before, the open stopped with an AttributeError and every chunk in the file was lost.
- A script setting one row of a list that sits inside a group (`scene.set(node, **{"rows.1.value":
  2.5})`) no longer hangs. Finding a param by a dotted path looped forever when the path started at
  a group below the chunk's own level.
- RBD Solver: a flat collider (a CAD glass pane, a label, a leaf card, one flat piece of a
  convex decomposition) no longer stops the solve. MuJoCo refused the whole model ("mesh has
  coplanar vertices"); such a collider now collides as a slab of the same outline, a hundredth
  of its size thick. This holds for jointed links, single bodies and instances.
- RBD Solver bakes a link nested under another simulated link (a door under the body it hinges
  on) where it was simulated. Its parent's motion was baked into its own transform as well and
  applied twice, so it ended up away from the body it is attached to.
- CAD Import leaves out the mesh points no triangle uses and closes up the triangles with no area
  (a sphere's pole, a cone's tip), also those that would have none once scaled to the stage's
  units. NVIDIA's asset validator failed a mesh with such points and warned on such triangles.
  A part with a pole now gets its `st` per face corner (`faceVarying`), so the texture round the
  pole stays as it was. A flat sliver with no two corners on one spot is dropped, not closed up.
- A Transform made by a script with a pivot and a rotation turns about that pivot. Before, the
  pivot was taken as a move and translate shifted to make up for it: inside `chunk.change_block()`
  always, and outside it whenever a translate axis was left out. A part drawn 7.7 m from its
  origin landed 10 m away.
- Moving a Transform's pivot right after reopening a saved scene, or after Reload Chunks, keeps
  the prim in place, with the pivot slider, the pivot handle or Center Pivot. Before, with the
  open cache on (the default), the move started from a zero pivot instead of the saved one and
  the prim jumped.
- A readout in a graph node fits its text. One already set when the node was built (a chunk
  that cooked while the network opened) kept the height its text needed at the narrow width it
  was first laid out at: a tall empty block round a few lines. It now shrinks when it gets
  wider or its text shorter.
- A param hidden on its own inside an open group (a box a menu shows only for some choices)
  has no port on its graph node unless it is wired. It had one parked at the middle of the
  group: a stray dot beside whichever row sat there. A wired one sits on its group's header,
  or at the top of the body when it is in no group. It, and a param in a folded group, now
  gets its port however it was wired (a script, an expression, a paste); before, such a wire
  could go undrawn.
- A node's ports rebuilt while the graph is zoomed far out (a menu showing a box, a wire made
  from a script) are no longer lost. Before, they stayed gone after zooming back in.
- Scatter Points places nothing on a surface with no face to place on (a mesh emptied upstream,
  or every face past Max Slope) and says why. Before, it put down the preview grid, or filled
  the emptied mesh's old bounds.
- A hidden param in a folded group stays hidden when the group is first opened. Before,
  opening it showed every param hidden in it, such as Scatter Points' Proxy Share under
  Viewport Proxy while Proxy is Off.
- Noise Field, Proximity Field and Height Field say when their Primvar is not a name USD can
  use (a space, a slash, a leading digit). The cook raised a USD error instead.
- Scatter Points cooks again when a prototype built in the same network changes, such as a
  Rock or a Mesh upstream. With the cook cache on, it read back the scatter made for the old
  prototype: spacing for the wrong size, and a stale triangle count.
- Scatter Points labels the two numbers it reports, Instances Made and Prototypes Used. Its
  node ended in two bare sliders, and nothing said what they were.
- Every output param (`ParamFlags.OUTPUT`) shows its label on the Params tab and on its node,
  and a number output shows as just the number. Most outputs, such as CAD Import's Parts Out
  and Poly Reduce's Triangles Out, came with no label and showed as a greyed slider stuck
  near 0, which read like a broken control.
- A network cooks the same after you save and open it again. A float param is saved at
  32 bits, so 0.47 came back from the file as 0.4699999988, and noise, cliffs and scatters
  moved after a reopen. A value read back is now the shortest decimal that is the same
  32-bit float: 0.47 again.
- A text field in a list row that a chunk hides and then shows again (a switch that shows
  more of each row) comes back with its row. The row showed its label and no box to type in.
- A chunk read back from the cook cache shows the readout of the cook it was stored from.
  An entry made by a recook that wrote the readout already shown held none, and the read-back
  left whatever the readout said before (a Scatter Points saying "no prototype found").
- Undo and redo move a list's rows back too: Edit > Undo after changing a Scatter Points
  prototype row (its Scale, say) put the saved array back but left the row's value as edited.
- A group inside a `ListGroup` row keeps each row's values: they are saved (as
  `inputs:<list>:<group>:<param>`, one value per row) and come back on reopen. Before, the
  params in such a group were never written, so they reset to their defaults.
- A param of a chunk that rebuilds its groups when it cooks, such as a MaterialX shader's
  `base_color`, can be set again. Its name still found the param the rebuild replaced, an
  orphan no cook reads, so `scene.set()` set a value that never reached the shader.
  `scene.clear()` now forgets the chunks it removed in the same way.
- A keyed network opens as it was saved: a chunk baking from keys, or wired to a param
  another chunk makes on load, cooks again once its wire resolves, and a param a chunk makes
  in its own cook gets its saved value, wire included, before the network is shown.
- Keys are set and cleared at the frame they show at when the layer holding them counts time
  differently from the stage: a Stage Settings chunk taking the rate from 24 to 25 fps, or a
  sublayer with a time offset. A key set at frame 10 showed at 10.42, and Clear Key and Clear
  All Keys left the keys they were asked to clear.
- Pose Articulation's joint handles sit on the joints as the arm is drawn, at any frame,
  instead of at the pose of the default time.
- Curves to Mesh's tubes face outward. They were built inside out: they shaded dark in a
  renderer that lights one side, and a displacement or anything else that moves points along
  their normals pushed them inward. Ribbons are unchanged.
- Pose Articulation no longer treats URDF Import's world anchor (Fixed Base) as a joint to
  pose: no drive target or state is written on it.
- A graph node is only as tall as its rows when a readout in it wraps over several lines.
  Before, a readout that got long text after the node was built (a cook's report) left a
  tall blank block under the node's last row.
- Mesh writes normals on the cube, grid, tube and sphere, as it did on the torus and cone.
  Without them a MaterialX material that reads the normal (`triplanarprojection`) failed to
  compile in usdview's Storm and the shape drew grey. The cube and the tube's caps shade flat.
- UV Unwrap carries a polygon mesh's normals onto the triangles it makes, as it did its
  primvars. Normals per face corner or per face were left as they were, too few for the
  triangles: a Mesh cube ended with 24 normals for 36 corners.
- A chunk that bakes a frame range (a solver) follows the keys of the chunks above it when an
  edit in a change block cooks it: a script's `chunk.change_block()`, or the full cook a chunk
  that previews a drag gets once the handle is let go. Every frame was baked from the same
  keyed values, so an arm posed with keys in Pose Articulation was solved as if they never
  changed, and an arm baked to follow a keyed path kept joint angles up to 15 degrees off a
  fresh bake after one of the keys was dragged.
- Dragging a Transform's pivot handle cooks it, and every chunk below it, once per move. Each
  pivot and translate param the drag set cooked them on its own: five cooks per mouse move on
  a rotated Transform.

## [1.0.0-rc.3] - 2026-12-01

### Added

- Blender: the add-on preference Node Dropped on a Wire. Merge (the default, as before) joins
  the node beside the wire's chunk through a Merge; Insert puts it in the wire, A -> node -> B,
  as Blender's own nodes do, for a node that works on what comes down the wire.
- `optional_requirements` in a chunk's `config()`: packages only some cooks need. They are
  not installed when the chunk loads; the cook that needs them calls
  `chunk.require_packages(node, [...])`, which asks (or installs) as a missing requirement
  does. See "Packages only some cooks need" in `docs/chunk-requirements.md`.
- Blender: Frame Stage, in the 3D view's View menu and the USDChunks Stage panel, fits the
  view to the USD stage the add-on draws: the picked prims (Ctrl+Click), or all of it when
  none are picked. Home and Frame Selected see only Blender's own objects, so a stage could
  not be framed.
- MaterialX Shader has File Colour Space on a node that reads a texture file (image,
  tiledimage): the colour space the file is read in, `srgb_texture` for a colour map or
  `raw` for a normal or roughness map, written as the file input's colorSpace.
- `chunk.preview_cook(node)`: True while a handle is dragged in the scene, so a slow chunk
  below it (an IK bake over every frame) can cook a cheaper preview that keeps up with the
  mouse. The framework cooks it again, in full, when the drag ends. See "Cook a preview while
  a handle is dragged" in `docs/fast-chunks.md`.

### Fixed
- Undo no longer crashes Blender after grouping. Undoing a group (Ctrl+G, Tab in, Ctrl+Z,
  then Ctrl+Z in the 3D view) could crash in USD ("Concurrent changes to layer(s)") and load
  chunks twice: the chunks the undo took out or brought back were deleted, loaded and cooked
  while USD was still handing the change round. An undo or redo now restores in one batch,
  and the chunk system reacts once it is in. An undo that a chunk's cook complained about
  no longer leaves the undo history a step behind.
- Blender: renaming a node with F2 renames its chunk. Only the node's label changed, so the
  old name came back on the next rebuild and the saved network kept it.
- Blender: Tab inside a group with no group selected goes back out, as Tab does in a
  Blender node group. It said "select a chunkgroup to dive into"; Ctrl+Tab still works.
- Blender: undoing a group while inside it takes the editor back up to the graph that holds
  it. The editor stayed inside the removed group, empty, with the chunks out of sight one
  level up.
- Blender: with two node editors showing two networks, you can work in either. Selecting a
  node, Shift+A or X in one makes its network the live one. Before, only the network opened
  last was live: X in the other editor said "nothing to delete", its nodes showed
  "<no chunk>", or, when the networks shared chunk names, the other network's params.
- A network a script builds and saves opens with its Output at the end of the chain. The
  Output was placed beside its chunk before the save laid the network out, so it opened at
  the far left with a long wire looping back to it, and the chain started after it.
- A colour or vector in a list row is saved with the file. A Wedge's Colour row lost its Min
  and Max Colour on save (the rows' arrays knew only numbers, text and booleans), so a
  `usdchunks sweep` sampled the whole colour cube instead of the range it was given.
- Opening a second network in a session no longer asks to install packages that are
  installed. The package cache was emptied on every stage reload and never listed again, so
  a chunk loading for the first time read numpy as missing: Blender asked to install the
  numpy it ships, and the dialog took the keyboard, so X and Ctrl+Z did nothing.
- URDF Import asks to install trimesh and pycollada only for a robot with a DAE, OBJ or glTF
  mesh. Adding it asked for both every time, though a robot of STL meshes reads neither.
- Blender: a chunk added with Shift+A lands under the mouse and follows it until you click,
  as Blender's own Add does (Esc leaves it where it landed). The first chunk added to a new
  network landed away from the mouse.
- Blender: the node editor's sidebar (Node > Properties) lists a chunk's params in the
  chunk's own order, each group a folding panel with its name. It listed every button
  first and the fields after, away from the buttons that use them, with no group headers.
- Blender: a Vector param (Duplicate Prim's Translate, Rotate, Scale and Pivot, Transform's
  Aim Point, UV Texture's st) shows as number fields, X/Y/Z for an XYZ vector. It showed
  as a colour swatch, clamped to 0-1, and a two- or four-long vector had no field at all.
- Blender: a new Blender Import imports nothing until you pick a collection. It started on
  Scene Collection, so adding it imported the whole scene at once and hid the camera and
  the lights in Blender with it. Saved imports keep the collection they had.
- Blender: chunks a script adds to a new network (an agent, the MCP, the Scene API) show as
  nodes. The editor stayed at the top level, where the network's group was one "<no chunk>"
  node and none of the work; it now opens the group, as Shift+A does.
- Blender: hovering a chunk's button shows what it does -- the button's own tooltip, or
  which button of which chunk it is. It showed a note about how Blender dispatches clicks.
- Blender: a network opened (or started with New) from a script -- an agent, the MCP, a
  startup script -- survives undo. The first Ctrl+Z after an edit, or changing a value in
  Adjust Last Operation (which undoes and redoes), went back to before the open and the
  whole network was gone: Blender pushes no undo step for a scripted operator call, so
  Open and New Chunk Network now push their own.
- Duplicate Prim's copies are in the scene when the destination is under a new folder
  (`/World/cones/left`): the folder was left undefined, so the copies were too, and no
  renderer, physics engine or child list saw them. Copies of a typeless prim (the folder a Mesh
  chunk makes above its shape) are now placed one offset apart; their offsets were ignored, so
  every copy stood on the source.
- A script can wire one MaterialX node's output into another's input with an expression
  naming the output: `base_color=f"@{cc.name}.out@"` puts a Color Correct between a
  texture and a Standard Surface. It warned "Expression ref not found", since outputs are
  ports and not params, and the surface kept its plain value.
- `scene.create.<chunk>(None, ...)` starts a chain, as leaving the input out does, instead of
  failing with `'NoneType' object has no attribute 'get_dag_node'`.
- A list param's rows set from a script (`rows=[{"min": (0, 1, 0)}]`) give a vector its values; they
  were silently left at their defaults.

- `usdchunks list` (and anything searching the chunk catalog) finds MaterialX nodes by what
  they do: "tint", "brighten texture" or "colour correction" find Color Correct, "desaturate"
  HSV Adjust. Their definitions carry no documentation, so only a node's own name found it.
  Entries whose label is shared (MaterialX's Mix and Multiply, which are also shading-layer and
  Math Ops entries) are listed under their module with their presets instead of left out, and
  "hide part of an asset" or "set an attribute" find Mute Prim and Property Editor.
  "colour" and "color" (and "grey" and "gray") now find each other.
- Render: render products named for a frame (`frame.####.exr`, `frame.{frame}.exr`) get one
  file a frame. FrameRecorder writes a product to its name as it stands, so a frame range
  wrote every frame over one file called `frame.####.exr` -- while Render's Output listed
  `frame.0001.exr`, `frame.0002.exr`, ... as written.
- Setting a vector param (a script's `.value = (x, y, z)`, a translate handle's drag) cooks
  what it drives once, not once per component plus once more.
- Editing a MaterialX Shader's vector input (a float3 such as a multiply's `in2`) in a
  reopened network stuck only partly: its first changed component went back to the saved
  value, by script or in the UI. Vectors a chunk makes at load are now bound to their saved
  value as the load restores them.
- A vector param's wire that waits for a chunk further down the file no longer warns
  while the file loads; it is retried, as a scalar's is, and warns if still missing.
- In usdview, the current frame reached chunks as a `Usd.TimeCode` instead of a number.
- Pose Articulation and the RBD Solver read an articulation with a closed loop whose closing
  joint has `physics:excludeFromArticulation` set (a four-bar linkage, a closed chain) as the
  open chain it closes. Before, the closing joint gave a link a second parent, and with no
  root left the mechanism was skipped.
- A text field in the Params tab, such as a ChunkGroup's Description, can be made taller:
  drag the bar under it. It stayed at the few lines its param asked for, so a long
  description was read through a slot.
- usdview's free camera follows a change to the stage's up axis, such as one a Stage Settings
  chunk makes. It kept tumbling around the axis it read when the file opened, so a scene
  turned Z-up still orbited around Y until it was opened again. The camera keeps its place
  and stands upright on the new axis.
- A chunk that stops writing a prim (a Move Points whose group came out empty, a chunk turned
  to do nothing) no longer cooks every chunk below it again. The parent overs that went with
  the prim (`over World`) counted as a change to `/World`, above everything; in a 109-chunk
  modelling network one such edit cooked 66 chunks in 1.2 s, now the 20 that read it in 0.35 s.
- `usdchunks run net.usda Chunk.active=false` leaves that chunk out of the run, as `D` does in the
  graph (a disabled chunk is saved as `active = false`). It printed `Param not found` and cooked
  the chunk anyway. `Chunk.active=true` brings back a chunk saved disabled.
- A param takes a numpy number (`np.float64`, `np.int64`, `np.bool_`) as the plain number it
  holds. A value worked out in a script with numpy raised `ValueError: Value of 4.43 is not
  supported ... numpy.float64`, so every one had to be cast to `float` first.
- A prim-path param holding text that isn't a prim path no longer freezes usdview. Wiring
  Edge Field's Primvar output ("edges") into Scatter Points' Painted Points hung the cook,
  and so did any plain word in a path param that a chunk looks prims up by (Camera's Aim
  At, ...). Text like `1.5` or `..` no longer reaches a chunk as an empty path, and `*` no
  longer matches the stage's root, so Mute Prim, Prune Prim, Variant, Semantics, Inherit
  and others stop with nothing to do instead of an error. Scatter Points' readout now says
  when Painted Points isn't a prim path.
- Scatter Points says when its Density Primvar does nothing: a name the surface doesn't carry
  (it placed evenly without a word), or a field that is 0 everywhere (it placed nothing and
  blamed the surface mesh and prototype paths).
- Blender, Flet, ImGui: a wire from one node's chunk port dropped on a folded node's "+"
  chains the node. The "+" sits right under the chunk port (in Blender, 1 px apart at Home
  zoom), and the drop only said "nothing there takes that wire".
- RBD Solver with Shape Type Convex Hull collides a moved PointInstancer's instances where
  they are drawn. Each hull carried the instancer's own transform, so under a moved or
  rotated instancer (the Open Chess Set's pawns) the instances fell through what they should
  land on, or spun off it.
- URDF Import reads robots whose names keep xacro arguments, as many ROS 2 descriptions do
  (`${namespace}base_footprint` in the TurtleBot3's). The import failed: USD cannot name a prim
  with `$` or braces.
### Added

- URDF Import brings in robots with DAE, OBJ, glTF and PLY meshes (a UR5, a Franka Panda),
  converted as STL is, with the file's own colour. They came in as joints with no geometry.
  `package://` mesh paths are found from a `.urdf` in its package's `urdf/` folder, as ROS
  finds them. Needs `trimesh` and `pycollada`; a robot of STL meshes needs neither.
- Render: **Show Dome Light** shows a dome light's sky behind the scene, as usdrecord's
  `--enableDomeLightVisibility`. Off by default: the dome lights the scene and the background
  stays black, as before.
- Particle Solver: soil. Sand's **Stand Height** (m) is what holds it together, as the tallest
  wall it stands unsupported: 0 is dry sand, as before; about a metre is damp soil, whose cut
  walls stand and whose scoop comes up as a lump and breaks into clods. And a **Render As**
  of **Instanced Grains**: each particle one of a few lumpy shapes, at its own size, turn and
  shade, so the material reads as soil or gravel rather than as balls.
- Auto quick save in usdview, off until you tick **Chunks > Auto Quick Save**. Then an edited
  network is copied every 2 minutes into your own user folder (never beside the shot), one
  file per session named by date and time, and offered back (Recover or Discard) when you
  open the network again after a crash. Save Scene deletes its quick saves; the 10 newest per
  network are kept, and any older than 30 days are deleted.
- URDF Import: a Fixed Base option (on by default) anchors the base link to the world with
  a fixed joint. Turn it off for a robot that walks or drives.
- CAD Import reads DXF drawings, through `ezdxf` (now in the chunk's requirements). Blocks
  become instanced parts and their INSERTs (MINSERT arrays too) placements, and model space
  becomes one Xform per layer, leaving out layers that are off or frozen. Meshes, polyface
  meshes, 3D faces and flat-faced ACIS solids come in as double-sided meshes that keep the
  file's quads and shared points, and lines, arcs, circles and splines as BasisCurves.
  Curved ACIS solids, text, hatches and dimensions are skipped and counted in the readout.
- RBD Solver drives joint motors: a joint whose UsdPhysics drive has a `targetPosition` and
  a stiffness becomes a position actuator, with `maxForce` as its force limit. An animated
  target (keyed, or from Pose Articulation) is followed frame by frame with gravity and
  contacts, and the solve starts at frame 0's target. Stiffness and damping are per degree
  for an angular drive, as UsdPhysics defines them. A drive without a target stays passive.
  A robot anchored to the world and driven by motors stays on its mount; one with no
  anchor (something that walks) keeps a free base.
- RBD Solver reads a joint's `physxJoint:armature` (the motor's rotor inertia): what lets a
  stiff drive move light links without the solve ringing apart.
- RBD Solver simulates an articulated asset and the plain rigid bodies selected with it in one
  world, so its links can close on a body and lift it by friction alone (with MuJoCo's no-slip
  pass, so a held body does not creep out). Before, an articulated asset had a solve of its own and
  passed through everything else.
- RBD Solver honours `convexDecomposition` on an articulated asset's collision meshes (URDF
  Import's Collider menu): each is split into convex pieces instead of one hull, so a
  curved part no longer simulates as a solid wedge.
- RBD Solver: Live Settle settles to rest on every cook, inline, so posing an articulated asset
  upstream (Pose Articulation) shows at once where its motors, gravity and contacts let it rest. It
  writes the resting pose only, no animation, and keeps each robot's compiled model between
  cooks, rebuilding it only when the robot, its colliders or the solver's settings change.
- RBD Solver: a **set-down goal** (`setDown:*` on an articulated asset's prim: a goal point, a
  body, the link holding it, the joints, the frames it is held over and a gain). Each of those
  frames the solver predicts where the held body will land and shifts the joints' drive
  targets, at most 10 degrees, so it lands on the goal.
- `sim_bake.run(..., inline=True)` runs a bake straight through on the calling thread even
  where a worker is available, for a solve short enough to finish inside its cook.
- Blender: **Add Chunk Folder** in the USDChunks sidebar adds a folder of chunks (your own
  library, say) to `USD_CHUNK_DIRS` from inside Blender. Its chunks join the Add menu at once
  and the folder is kept in the add-on's new **Chunk Folders** preference. **Add
  Renderer...** in the viewport's Renderer menu does the same for a Hydra render delegate
  (Aurora, ...) built against Blender's USD; it is listed after a restart.
- Pipeline examples: seven scripts in `examples/scripts/` and a short guide,
  [Pipeline examples](docs/pipeline-examples.md): a valley biome scattered by height, a
  street of houses, a forest, the SO-101 robot for Isaac Sim, CAD to render, a product
  configurator, and a batch over a folder. Each saves its network, exports USD and renders
  a picture. They are built from chunks. `example_assets.py` fetches the free assets they
  use, once.
- Height Field chunk: marks a band of height on meshes. Use it as a Scatter Points' Density
  Field to keep trees below a tree line, or its Face Subset to give a shore sand. Show Field
  tints the band so you can see it.
- Edge Field chunk: marks the sharp edges or the inner corners of meshes. Use it as a Scatter
  Points' Density Field to drop rubble along edges, or read it in a material for worn paint
  or dirt in corners. Multiply With a Noise Field breaks it into patches; Show Field tints it.
- Bind Material has a Strength. Weaker than Descendants lets a face subset keep its own
  material: bind a tree to bark, and its leaves stay leaves.
- The build-network skill has a chunks-by-task page: every chunk by the job it does, with
  when to pick it over its neighbours. Agents now look for a chunk that builds an object (Fence,
  House) before they model it from boxes.
- Vine › Hanging has Curl and Curl Length %. The end of each hanging tendril curls round,
  out and back up, like a hook or a loop. Curl is 0 by default, so tendrils hang as before.

### Changed

- **Breaking:** URDF Import gives every moving joint a motor (UsdPhysics.DriveAPI), so a robot
  opens in Isaac Sim and Isaac Lab ready to drive: a position drive holding the rest pose on a
  joint with limits, a velocity drive on a wheel. In the RBD Solver an imported robot now holds
  its pose instead of hanging limp. Turn off Joint Drives > Drives for the old passive joints;
  Stiffness, Damping and Wheel Damping set the motors.
- Particle Solver: an animated mesh collides by its own surface, moving with the part of it the
  material touches, where it was one sphere round its bounds. An excavator's bucket now
  scoops, carries and tips its load. An instancer (the RBD Solver's bake) is still a sphere an
  instance, and a mesh past 60,000 triangles one sphere.
- **Breaking:** URDF Import reads `<limit effort velocity>`: effort becomes the joint drive's
  `maxForce` (N m, or N on a prismatic joint, in the stage's units) and velocity PhysX's
  `physxJoint:maxJointVelocity` (degrees a second). RBD Solver applies the max force, so a
  robot re-imported from a file with low effort limits now has weaker motors than before.
  To keep the old behaviour, author a larger `maxForce` downstream of the import. A zero or
  missing value is still left out.
- **Breaking:** RBD Solver takes friction from the physics material bound to each collider
  and each robot link's collision prim, and its substeps from the physics scene's
  `physxScene:timeStepsPerSecond`, so a bake and a PhysX run of the same file agree. Its
  Friction and Substeps sliders now apply only where nothing is authored. A scene whose
  colliders carry a physics material bakes with that material's friction; change the
  material, not the slider.
- RBD Solver builds mesh colliders (an imported asset's STL links) about 50 times faster; a
  live settle of a six-joint arm went from 9 s to 50 ms a move. It splits a collider marked
  convexDecomposition once per mesh and reuses the split (a re-solve: about 1 s, down from
  20 s), and writes a settled pose in one change block, so a live settle
  sends the viewport one change notice per move instead of three per link.
- `usdchunks list <words>` finds chunks by task words, best first: whole words only ("rain"
  no longer lists every fence for "terrain"), every word of the query, the name counting most.
  Scatter Points is found for rocks, trees and grass, Inline USD for keyframes.

- Vine's hanging tendrils grow to different lengths, Hang Length the longest and a third of it
  the shortest, and carry two leaves in three at 80% of the size. All the same length and
  leaved like the wall, they hung like a fringe cut straight, in clumps.

### Fixed

- Importing a library that walks every loaded module (PyTorch does) failed with another
  chunk's missing dependency (`No module named 'fbx'`) once chunks were discovered. Reading a
  chunk module's `__file__`, `__name__` or `__class__` no longer runs a chunk nobody has used.
- Painting a Scatter Brush that is not in the chain the Output cooks says why and does
  nothing, instead of failing inside the stroke with a traceback ("Layer ... is not in the
  local LayerStack") and losing it. It happened with two brushes made one after the other,
  when the Output was wired to the second: wire the brush in, or set it as the Output.
- Making or opening a Camera no longer warns "camera_preset: '' is not one of [...]; using
  'Iphone 13 Pro'". The camera was right (an X-T5); the warning read like the wrong body.
- Blender: ticking Allow Online Access in the "Missing chunk dependencies" dialog no longer
  declines the install. The box holding the switch disappeared, so the dialog shrank under
  the mouse and the click on Install landed outside it. The box now stays and says that
  online access is on.
- **Breaking:** a Camera's lens is written in the stage's units. USD keeps focal length and
  aperture in tenths of a scene unit, and the chunk wrote its millimetres as they are, so in
  a scene in metres (every new one) a 50 mm lens was a 5 m lens. The framing was right but
  depth of field blurred about 100 times too much: f/2.8 needed an f-stop of 280. The camera
  prim now gets 0.5 for 50 mm in metres (centimetre scenes are unchanged), and Blender's
  mirror camera reads it back as 50 mm. If you set an f-stop like 280 to make up for it, set
  the real one again.
- A new Camera's sensor reaches the camera prim. The default preset is an X-T5 (23.5 x 15.7
  mm), but the prim kept USD's 20.955 x 15.29 until you moved a Sensor slider, so the camera
  framed wider than the chunk showed and its image had another aspect. Any lens value left
  at its default had the same problem; the focal length only looked right because 50 is
  also USD's default.
- A new chunk fills only its first prim field from the selected prim. Every prim field took
  it before: a Scatter Points made with the ground selected also used the ground as its
  Grow Near and its prototype, an Inherit inherited from itself, a Collection excluded what
  it included, and a Render Settings took a mesh as its camera. Camera, dome and sun fields
  (Render, Render Settings, Render Product, Frustum Prune, Finish Frame) now take only a
  camera or that light. A chunk declares this with `LineEdit(..., prim_types=("Camera",))`.
- **Breaking:** two Scatter Brushes on one mesh keep their own paint. Every brush wrote the
  same field, `scatterDensity`, so on a shared mesh one brush's paint won and both Scatter
  Points (or Vines) read it: ivy painted on a cliff face regrew on the clifftop grass. Each
  brush now paints `scatterDensity_<chunk name>` and shows that name on its Density Field
  output. A Scatter Points or Vine wired to that output follows it, renames included. If you
  typed `scatterDensity` into a Density Field by hand, wire it from the brush instead.
- Blender: opening a folded node with the arrow in its header shows its params. Before, the
  node opened empty except for its status line, and the next reload folded it again; only H
  opened it properly.
- Blender: a chunk's read-only text, like the Swedish House's size readout or a download
  status, shows as plain text. It was an editable field with the param's name in front
  ("not built yet | 8.5 x 4.7 m").
- Blender Import brings a subdivided mesh in smooth, as Blender shows it. Blender's USD export
  wrote a Subdivision Surface modifier as the low-poly cage plus a subdivision scheme, and the
  viewport drew the cage, so a smooth Suzanne came out faceted. A new Blender Import applies
  the modifier; its new Subdivision menu has **As USD subdivision** for the cage and scheme.
  Imports saved before keep As USD subdivision, so they cook as they did.
- CAD Import, Reference and Payload keep their location when you pick a new version of the
  same file from another folder: `widget.stp` stays at `/widget` instead of moving to
  `/widget1`, so the chunks downstream that read `/widget` keep working.
- Blender: a file param a chunk makes while it cooks, like a Dome Light's texture file, has
  a browse button instead of a bare text field. A path Blender writes relative to the
  .blend (`//sky.exr`, with the Relative Paths preference on) now reaches the param absolute,
  since USD cannot resolve it.
- RBD Solver simulates every articulated prim in its selection in one world, with the plain
  rigid bodies: two mechanisms touching one part touch it and each other. Each was solved on
  its own, the bodies joining only the first, so the second passed through what the first
  held. Two copies of one asset (the same link names) no longer clash.
- RBD Solver on a body whose transform is animated upstream (an Attach carrying it) divides
  that animation out frame by frame, as it already did for articulated links. The bake
  showed the simulated motion with the animation played on top of it.
- RBD Solver no longer drops the contact between an articulated link and a collider it
  starts inside: a link posed into the table passed straight through it.
- A Vine's leaves no longer flicker as Growth % changes. Each leaf keeps its place, its id
  and, through Scatter Points, its leaf shape, turn and size; leaves still grow in from Tip
  Leaf Size behind the tips. Scatter Points picks the prototype of a point with an id from
  that id, so on a Vine's leaves the mix is a share, not an exact quota.
  Dragging Growth % places the grown vine's leaves once and only cuts them after that.
- Scatter Points' Keep Away From keeps instances off the ground under a mesh, not only off
  its points: rocks no longer land inside a house. Keep Away Distance counts from the edge
  of that ground. A fence covers no ground from above, so a fenced yard still fills.
- Chunks > Reload Chunks in usdview keeps the network and runs your edited code. It built
  fresh chunks instead: every param went back to its default, wires were lost, and the new
  chunks went into a second root group, so the graph looked empty. The old module also stayed
  loaded, so edits to `main()` and `execute()` never ran. It now reads the edited files again
  and rebuilds the graph from the stage, as File > Open does.
  **Breaking:** `ChunkRegistry.reload_modules()` is gone; call
  `chunk_stage.ChunkStageSync().reload_chunks()` instead.
- CAD Import instances a part used more than once even when it has a colour, as most STEP
  parts do.
- CAD Import in `chunk.change_block()` keeps the location the script gave. It used one made
  from the file name.
- A Light's colour set when it is made can be changed later. It was written where the
  Light could never change it again.
- A run with a Light in it no longer logs `ERROR Could not send notice ... is not in the
  local LayerStack`.
- URDF Import writes each link's whole inertia, scaled with Scale. It wrote only part of it,
  and usdchecker rejected every link.
- Prim can make a PhysicsScene, a physics joint, RenderSettings or RenderProduct. Asking for
  one gave an Xform.
- Render in Command mode finds files next to a network made with `Scene.new(path=...)`.
  They were missing from the render.
- Reset Transform resets every prim you give it, not just the first.
- Property Editor can make a new relationship: `rel physics:body1 = "/World/robot/base"`.
  The edit was skipped.
- A reopened Vine hides what its saved values make useless again: Start/End Frame with Animate
  off, Step with Auto Step on. A test now reopens every chunk with the open cache on and checks
  it shows the same params as before.
- A menu value in another case or with underscores now picks its item:
  `light(light_type="distant_light")` makes a DistantLight. It made a DiskLight without a word,
  and the build skill showed that call. A value that names no item still falls back to the
  first one, now with a warning.
- A reopened Shape chunk (USD Cube, Sphere ...) shows its own params again. A USD Cube showed
  Axis and hid its Size: with the open cache on, the reopened chunk never cooked, and nothing else
  put its params back.
- `usdchunks show` on a chunk that can't load says why (the missing package or import error) and
  what it needs, instead of listing no params as if it took none.
- RBD Solver moves an animated collider (a sweeping paddle, a door swinging shut) when it
  simulates a jointed asset. The collider stayed where it started, and one whose rest pose
  overlapped the asset never touched it at all.

## [1.0.0-rc.2] - 2026-11-19

### Added

- Vine has a Growth % slider: how far the vines have grown, from the roots to fully grown.
  Every vine is cut at the same moment, so a low value is a young vine. Changing it does
  not grow the vine again. Each curve point also carries a `growth` primvar, 0 at the roots
  to 1 at the last tip, so a shader can animate the vine growing.
- Vine grows over every mesh picked in Surface Mesh, or matched by a pattern like
  `/World/Walls/*`, and crosses from one to the next where they touch. It read only the
  first. Roots, Min Branch, Smoothing and Max Points are sliders now; saved values load as
  they were.
- Vine leaves alternate left and right of the stem (Spread), instead of all sitting on top
  of it and hiding it. Bare Base % leaves the oldest part of each vine without leaves, as
  on mature ivy. The leaf points carry the same `growth` primvar as the curves. Set Spread
  to 0 for the old placement.
- Vine can hang tendrils off its tips (Hanging group: Hang %, Hang Length %). They fall
  under gravity, drape over the painted mesh instead of passing through it, and stop at
  the lowest point of the surface. Off by default.
- Vine can write its growth as an animation (Animation group: Animate Growth, Start Frame,
  End Frame): nothing at the start, Growth % at the end, one time sample per frame. Each
  frame is what Growth % draws at that point. A 100-frame animation on a 131k-triangle
  rock takes 0.6 s.
- Curves to Mesh sweeps animated curves into an animated mesh: every time sample of the
  curves is swept and written at that time. A Vine with Animate Growth on now grows as a
  mesh too. A `growth` primvar on the curves is carried onto the mesh, one value per point.
- Leaves grow in with an animated vine. With Animate Growth on, Vine's leaf points are the
  grown vine's leaves, each from the frame the vine reaches it, with a stable id; Scatter
  Points hides each leaf instance until its point exists (`invisibleIds`). Before, every
  leaf showed from the first frame.
- `examples/scripts/ivy_wall.py` and a Vines page in the docs: ivy on a stone wall, painted,
  grown, swept to a mesh, shaded and lit, ready to render in a renderer that draws no curves
  (Aurora). `animate=True` grows it over 48 frames.
- Vine's leaves point away from their stem and are smaller toward each growing tip (Tip Leaf
  Size). The leaf points carry a `direction` and a `scale` primvar; Scatter Points points
  the Up Along Surface axis along a painted point's direction, when it has one, and
  multiplies its scale by the painted scale.

### Changed

- Vine's hanging tendrils sway in long loose curves, and the leaves on them face every way
  round the strand. They hung dead straight with every leaf facing out the same way, which
  read as a flat plastic ribbon. The same seed hangs differently than before.
- Vine cooks faster and grows the same vines. Changing Thickness, Taper, Lift, Smoothing,
  Form, the leaf settings or the colours no longer grows the vine again: on a
  131k-triangle rock, 830 ms → 80 ms. A full grow with a fine step: 3.9 s → 1.2 s.
- **Breaking:** Vine grows winding, branching stems by default instead of evenly spaced
  parallel ones. A new Meander slider swings them from side to side in long curves, and
  the defaults changed: Meander 0.8, Climb 0.15, Density 0.2, Influence 24, Kill Distance
  5. A saved Vine left at the old defaults grows the new way. To keep the old look, set
  Meander 0, Climb 0.35, Density 0.5, Influence 12 and Kill Distance 2.
- Curves to Mesh sweeps vines faster and makes the same mesh: every strand goes through
  one array pass instead of one at a time. A 20,000-point vine (793 strands): 290 ms →
  80 ms.
- **Breaking:** Curves to Mesh hides the curves it sweeps (Hide Curves, on by default), so a
  renderer that draws curves (Storm, V-Ray) no longer shows the vine twice. Turn Hide Curves
  off to keep them showing. Sides and Segments are sliders now.

### Fixed

- Vine's hanging tendrils hang down to the foot of the mesh they grow on. They stopped at the
  lowest painted point, so ivy painted on the arches of a wall could not hang below the
  arches.
- Blender: after installing a chunk's packages, the status bar names the package and how
  many chunks cooked again ("Installed scipy; 4 chunk(s) recooked"). It said "0 chunk node
  type(s) now available", which read like a failure.
- Blender: the dialog that offers to install a chunk's packages names the packages without
  their version ranges, and the nodes in the open network that wait for them: "OK to
  install scipy for scatter_points (Bushes, Ferns, Grass, Trees)?". It showed
  `scipy>=1.11,<2` and the module name only. The sidebar's Missing dependencies box too.
- Blender: with `USD_CHUNK_AUTO_INSTALL=1`, a chunk's missing packages install in the
  background, with progress in the status bar, and the chunks recook after. pip ran while
  the network opened and froze Blender for the whole download, with nothing on screen
  (biome example: open 22 s → 2.7 s). A host can take an install over the same way with
  the new `SceneSender.install_later()`.
- Installing a chunk's packages no longer installs again what the host Python already has.
  Installing scipy for Scatter Points in Blender also put a second numpy into the
  dependency dir; now pip is asked first what is really missing, and only that is
  installed (the folder: 189 MB → 134 MB). With a pip older than 22.2 it installs as
  before.
- Vine no longer runs into Max Points on curved surfaces. A node whose attractors sat
  behind it sprouted a short stub every growth step, 50 to 80 from one node, and the stubs
  used up the points before the paint was covered. A node now grows at most four branches.
  Vines on rocks and other curved meshes cover more and cook faster (a dense rock:
  3 s → 1.1 s); the same seed grows a slightly different vine than before.
- Vine no longer roots its vines on the underside of what it grows on. A brush stroke along
  the foot of a wall also paints its bottom face, buried in the ground; that was the lowest
  paint, so the vines started there and grew out of sight. Asking for more roots than fit
  no longer starts two vines on the same point.
- Curves to Mesh always writes its mesh, empty when there is nothing to sweep. Before
  anything was painted for a Vine above it, it wrote nothing, so a material bound to the
  Mesh output warned and did not bind. Curves of different types picked together (linear
  and cubic) are each swept as what they are; all were swept as the last one's type.

## [1.0.0-rc.1] - 2026-11-19

### Changed

- Cooks in a network with big layers are faster. Each cook checked whether it read
  anything another branch writes by walking every other chunk's layer; what a layer writes
  is now kept until that layer changes. Building a 300-chunk village from a script: 24.8 s
  → 16.1 s; opening it with every chunk cooking: 9.9 s → 7.3 s.
- Chunks that write into the session layer (MaterialX Shader) cook faster in big networks.
  After each such cook, the next one compared the whole session layer with its own copy and
  found nothing to change. A 300-node MaterialX network: build 16.2 s → 13.9 s, open with
  every chunk cooking 11.9 s → 9.3 s.

### Fixed

- A version tag now makes a GitHub release with the Blender add-on zip attached. Two
  workflows each tried to make the release for the same tag and both failed, so
  `v1.0.0-rc` got no release and no zip.
- A param a chunk disabled before its panel was opened (a slider greyed out because a
  switch is off) now shows greyed out. Sliders, checkboxes and menus showed live until the
  state next changed, and a disabled slider's handle now dims so it reads as off.

## [1.0.0-rc] - 2026-11-11

The first release candidate.

### Added

- Releases: pushing a version tag such as `v1.0.0` publishes that version's docs to
  GitHub Pages and makes a GitHub Release with its changelog section and the wheel. See
  "Making a release" in `CONTRIBUTING.md`.
- **Opening a saved network reads results back instead of cooking.** Saving keeps each
  chunk's result in the cook cache folder; opening reads it back while nothing the chunk
  depends on has changed (its params and the files they name, its code, the chunks above it,
  and the network file's own content and sublayers). Anything else cooks as before. In
  usdview a 300-chunk village is ready in 10 s instead of 14 s, a 300-Transform chain in 8 s
  instead of 18 s. A chunk does work once it really cooks (a first import, a first scatter),
  so the first edit that reaches it can take longer than it did. A chunk that writes
  outside its own layer (MaterialX Shader) still cooks on open. A module that must always
  cook sets `cook_on_open=True`; `USD_CHUNKS_OPEN_CACHE=0` turns it off.
- `chunk.TextEdit(..., wrap=True)` makes a prose field: in the Qt params panel its lines wrap
  at the field's edge, in the UI's own font, so a paragraph is not one long line scrolled
  sideways. Without it a `TextEdit` stays a code field (fixed-width font, no wrapping).
- Houdini: **viewport handles** for chunk gizmos. Select a chunk node and press Enter: a
  box gizmo (Blockout Box, Blocking Volume) is Houdini's bounding box handle, where you
  drag one face at a time, and a translate gizmo is a move handle. Drags go through the
  chunk's own hooks (snapping, landing on the roof) and undo as one step.
- **Which chunk made this prim?** Select a prim in the viewport and the node graph rings
  the chunk that made it (*made*), each chunk that changed it (numbered in the order the
  changes apply) and, for a prim inside a referenced asset, the chunk that brought it in.
  A line at the foot of the graph names them, with links that jump to each node. A node's
  right-click menu has **Select Its Prims** for the other direction. Scripts ask the same with
  `scene.get_chunk_stack(path)` (the chunks, strongest first, like `GetPrimStack()`),
  `scene.trace_prim(path)` and `scene.get_chunk_prims(chunk)`. Both read each chunk's own layer,
  and the graph asks only when the selection changes.
- Blender: **other Hydra renderers in the live view.** Add-on preference **Hydra Delegate
  Folders** (or `USD_CHUNKS_HYDRA_DELEGATES`) makes a render delegate built against
  Blender's USD appear in the sidebar's **Renderer** menu, next to Storm. The live view
  renders with the stage's RenderSettings prim (a path tracer's samples, denoising, ...),
  and a progressive renderer keeps refining until it is done.
- `scene.connect(upstream, downstream, slot=None)` wires chunks that already exist. Into a
  Merge the new branch is the strongest, as a wire dropped on the Merge in the graph is,
  unless you give a slot. `scene.get_inputs(chunk)` lists what is wired in, strongest first.
- Blender: drag a node with no wires onto a wire and it joins the wire through a Merge, as
  in the Qt graph: A and the node into a new Merge feeding B, the dropped node winning. A
  wire into a Merge takes the node into that Merge instead.
- Blender: **box handles** (Blockout Box, Blocking Volume) in the 3D viewport. Pick the
  prim, or select its chunk in the node editor, and a wire box shows; hover a face to light
  it and drag it to move that face. Esc puts it back.
- Blender: **File > Import > USD** of a network file opens its chunk network in the
  USDChunks Editor, in a node tree of its own.
- **One-file Blender add-on.** Each release (a `v*` tag) carries
  `usd_chunks_blender-<version>.zip`: install it with Install from Disk and it works, with
  usd_chunks and its chunks inside. No pip, no `--target`, no `USD_CHUNK_DIRS`. Built by
  `tools/build_blender_addon.py`; the steps from a clone still work.
- **Frames to Movie** chunk: makes an H.264 `.mp4` or ProRes `.mov` from a rendered image
  sequence (`render.####.png`, or wire in a Render chunk's Output) with ffmpeg from
  `imageio-ffmpeg`. It runs on Make Movie and on every `usdchunks run`; odd image sizes
  and gaps in the frames work.
- Render chunk: **Run in Background**. Render Now saves the scene to a file and renders it
  in its own process through Render Command (usdrecord with the chosen Renderer), so you
  keep working while it renders. **Stop Render** ends it and every process it started,
  and a status line shows Rendering, Done, Stopped or Failed. Render on Commit
  (`usdchunks run`) still waits for the render to finish.
- **Points to Instancer** chunk: turns an animated Points prim into a PointInstancer of a
  low-poly mesh sphere (or a prototype you pick), one instance per point on every frame.
  For renderers that draw no Points (Aurora) or draw each as one pixel (V-Ray). Instances
  can shrink with each point's opacity, so fading points still vanish.
- `examples/scripts/shot_departments.py`: a shot on a set file, in layout, lighting and
  camera layers side by side, exported as `shot.usda` plus one file per department. A test
  runs it as written, from another directory.
- Export USD's **Session File Name** names the session layer's file, which in a department
  network is the shot: `session_file_name="shot"` writes `shot.usda`. With Bake all on, the
  session layer is written like the rows, without the network's bookkeeping.
- `examples/scripts/cubes_mesh_or_gprim.py`: a cube and a sphere as polygon meshes (`cube`,
  `sphere`, the Mesh chunk) and as USD's own Cube and Sphere prims (`usd_cube`,
  `usd_sphere`, the Shape chunk), with how each sits on its origin. The build-network
  skill's Common jobs table says which to pick.
- Ready-made ChunkGroups in `examples/groups/`: `scatter_on_terrain.usda` (instances so
  many per m² over a terrain, up to a slope, resting on it) and `spiral_stairs.usda` (a box
  copied, risen and turned: stairs, or a row). A scene references one and sets its params;
  `build_groups.py` makes them and `examples/scripts/use_groups.py` uses both.
- One row's param of a list lofts onto a group (`Scatter_proto_path`, Scatter's first
  prototype). It warned "has no USD attribute bound" and lofted nothing: a list keeps each
  column in one array, so the group's attribute now records the row it drives.
- Gizmos per list row: a chunk module's `gizmos(node)` hook returns handles worked out
  from the chunk as it is, and a driver entry can name one row of a list, `doors.u[2]`.
  A row added gets its handle and a row removed loses it, so a list of placements can
  each have their own handle in the viewport. A gizmo's `anchor` can be a literal prim
  path (`/Building/Doors/door_2`), so a row's handle hangs off the prim made for that row
  and is offered on that prim only.
- A `box` gizmo type: a box whose faces are the handles. A host picks the face under the
  mouse and pulls it along its normal, and only that face moves. It drives six params, the
  distance to each face. `gizmo.runtime.pick_box_face` and `drag_box_face` do the picking
  and the drag for every host, against the box itself, never the geometry inside it.
- Scatter Points: a prototype row takes a collection, `%trees`, for one prototype per member of
  the collection named trees. Deactivated library entries count, and the meshes under a member
  are not prototypes of their own. Variant selections work on it too: `%trees{season=*}`.
- Transform: an **Aim** section. **Aim At** (a prim) or **Aim At Point** with **Point** turns the
  prim's -Z axis, the way lights and cameras face, toward the target on every cook:
  `scene.create.transform(light, primpath_location="/World/key", tx=3, ty=4, tz=3,
  aim_at_point=True, aim_point=(0, 0.75, 0))`.
- The build-network skill has a Common jobs table: naming a node and overriding it from
  the CLI, bringing in a file, moving or editing a prim from it, stage settings, one file
  per layer, and what to do for animation. `usdchunks list` ends by pointing at it, and
  `docs/scripting.md` opens with a pointer to it.

- The chunk menu (`Tab` or right-click in the node graph) lists Backdrop and Sticky Note,
  and search finds them.
- Camera: **Aim At Point** and **Point** keep the camera pointed at a world-space point, as
  Aim At does for a prim: `scene.create.camera(tx=0, ty=3, tz=15, aim_at_point=True,
  aim_point=(0, 1, 0))`.
- Scatter Brush with Surface Mesh left empty: Points and Spray paint on anything under the
  cursor, and Clear removes them. With a Surface Mesh set, the brush paints only that mesh.
  Density still needs a mesh.
- Scatter Brush: a Stack checkbox. In Points mode, spacing then only counts the current
  stroke, so with Surface Mesh empty each new stroke can land on top of the instances
  earlier strokes made, to build towers.
- `Scene.new(path=...)` names the file the network will be saved to. Its relative file
  paths resolve from that folder while it is built, and `scene.save()` writes there.
- Stage Settings' **Relative File Paths** (on by default): saving a network writes the files
  its chunks read relative to its folder where they sit under it. `scene.save(path,
  relative_paths=...)` overrides it for one save.
- A warning, once per chunk and path, for an input file given as an absolute path (the
  network is not portable) or one that is not found (naming the folders searched).
- `chunk.resolve_file(node, path)` and `chunk.anchor_file(node, path)`, for a chunk to
  find or author a param's file as USD would.
- A list param takes a Python list in `scene.create` and `scene.set`, one item per row:
  `scene.create.sublayer(imports=["a.usda", "b.usda"])`, or a dict per row where a row has
  several params (`prototypes=[{"proto_path": "/rock", "proto_weight": 200.0}]`). The list
  then has exactly those rows. Setting a list used to mean setting
  `get_param("imports").size` by hand and then each row's params one by one.
- A script can name one param of a row the list doesn't have yet
  (`**{"imports.2.sublayer_path": "c.usda"}`), and the list grows to hold it; it raised
  KeyError. A misspelt row param still raises.
- `usdchunks show` lists the row params of a list with no rows yet, such as a new
  Sublayer's `sublayer_path`, and gives the list form to set them.

- An Output node: what a graph delivers. A new graph gets one wired to the end of its chain
  instead of a View. With no active View a graph cooks to its Output, a ChunkGroup
  delivers its inner Output, and `usdchunks run` cooks to the Output whichever View the file
  was saved with. Views are for looking. Files saved with only Views keep working as before.
- `chunk.change_block()`: values set inside it are one change, so what they affect cooks
  once when the block ends rather than once per value. For scripts, and for modules that
  set many params of their own (the Wedge uses it).
- Cooks nothing reached are skipped. A chunk that
  only the chunks above it changed doesn't cook unless one of them changed a prim it reads.
  What it reads is not declared: each cook runs on a stage holding only its inputs and its
  last output, and a cook that looks up anything else is cooked on the whole stage from then
  on. On an interior set with a 5000-instance Scatter below a Transform and a Light, an
  edit of either takes 18 ms instead of 270 ms, with an identical result. Framework code
  that works on the scene during a cook uses the new `get_scene_stage()`.
- A cook cache for slow chunks. A module that sets `cache_cook=True` in its config has its
  cooked layer kept on disk and read back when its params, the files they name, its code
  and the stage's units all match, including on reopen; a `cache_key(node)` hook adds
  inputs that are not params. Each such node gets a Cache Result checkbox, and
  `USD_CHUNKS_COOK_CACHE=0` turns it off everywhere. URDF Import, Poly Reduce, Mesh, House
  and CAD Import use it: the duck robot opens in 0.5 s instead of 1.1 s, and with a 25%
  Poly Reduce on it in 0.7 s instead of 4.9 s.
- A chunk prim records which version of its module's code it cooked with, as
  `info:moduleHash` beside `info:chunkType`, and reopening a scene warns once per chunk type
  whose saved code differs from what is loaded now -- naming both hashes and the module file
  to diff. Written by the cook, not by a save, so output that was never re-made keeps the
  hash it was made with; a file from before this, or a chunk that never cooked, is not
  treated as changed.
- `from usd_chunks import Scene` builds and runs chunk networks from a plain script:
  `scene.create.<chunk>()` for every chunk module and menu variant (`scene.create.cube()`,
  `scene.create.rect_light()`), input chunks passed positionally, and `with chunk:` to
  nest into a chunkgroup or run after any other chunk -- so `with
  scene.create.edit_target(...)` authors what is inside into that layer. `save()` writes
  the network, `export()` the plain-USD result. Examples in `examples/scripts/`.
  The same calls work on any host's scene: `usd_chunks.current_scene()` inside usdview
  builds into the network the graph is showing.
- Mesh has one menu entry per shape: Cube, Grid, Tube and Ground. A Plane entry is a
  Grid with one face.
- A Shape chunk for USD's own shape prims: Cube, Sphere, Cylinder, Cone, Capsule and Plane,
  each in the menu as USD Cube, USD Sphere and so on. Renderers tessellate them; Mesh is
  still the one for polygon meshes with UVs.
- Duplicate Prim makes a row of copies: Copies sets how many, and Translate, Rotate, Scale
  and Pivot step each copy from the one before, so a row, a ring or a spiral staircase is
  one chunk. As Instances makes the copies share one prototype instead of being full
  copies.
- Scatter Points' Density (per m²) sets the count from the surface's area: the area of
  the faces within Max Slope, in square metres by the stage's metersPerUnit.
- Stage Settings sets the stage's Default Prim.
- `usdchunks list [query] [--json]` lists every chunk and menu entry with the first line
  of its description and the name a script creates it by; `usdchunks show <name>` prints
  one chunk's description and params. They run from the shell, for people and agents
  picking a chunk.
- Every chunk's description starts with a one-line summary of what it does, which
  `usdchunks list` shows. A test holds every chunk to it, and the write-chunk skill and
  `docs/writing-a-chunk.md` say how to write one.
- `docs/scripting.md` has a recipe for department layers side by side (layout, lighting,
  anim) instead of each nested in the one before.
- Viewport picking in Blender falls back to a CPU ray against prim bounds when Hydra's
  own pick is unavailable -- on some builds `TestIntersection` raises on pending GL errors
  left in the queue by whoever drew last, and a click did nothing but print a traceback.
  A click on a mesh now also finds the chunk driving the Xform above it.
- Viewport handles in Blender: a prim picked in the live Hydra view shows the chunk
  handles its driving chunk declares (`ui:gizmo:*`, see `docs/gizmo-host-contract.md`) as
  native Blender gizmos -- arrows, dials and box-arrows -- each writing through
  `chunk_gizmo.apply_bindings` per tick, so the prim moves because the chunk's params
  moved. A prim no chunk drives gets a Transform chunk rather than a direct write.
- The Blender frontend follows a hosted network: a Reference/Sublayer/Payload pointed at
  a saved chunk network wears the group colour and dives with Tab, a param overriding the
  file's value is drawn in alert red with a revert arrow beside it, and the sidebar gains
  Publish and Localise.

- A Reference, Sublayer or Payload chunk pointed at a saved chunk network becomes that
  network's node (a Payload hosts it as a payload arc, so it unloads with the rest). The file's chunkgroup composes in under the chunk's own prim, so the node is the
  group: dive in and the network is there, as if it had been expanded in place. It cooks
  whether or not you dive. Edits inside are overrides in the current file (see below);
  the network file is never written to. Several network files in one Sublayer stack
  under the node in list order, first strongest. Pointed at scene content, both chunks
  behave as before.
- A host's "Insert to location" is the scene root its network's prim paths resolve
  under, so two hosts of one room network go to /left/... and /right/... instead of
  fighting over the same prims. Empty by default: a sequence hosted in a shot keeps the
  paths the sequence wrote. The stored text and the network file are untouched -- the
  prefix applies when a prim-path param (a `primpath_location`, or one flagged
  PRIM_SELECTION) is read.
- A param overriding a composed-in value shows it (amber label, "Overrides seq.usda" on
  hover) and offers "Revert to seq.usda" on right-click, which drops the shot's opinion
  so the sequence's shows through again.
- "Publish network…" on a chunkgroup writes it to its own file and makes the group a
  host of that file; "Localise network" on a host (or a published group) takes the
  network back in as a plain chunkgroup of this file, overrides folded in.
- Installable from a wheel: `pip install usd-chunks` provides the library and the
  `usdchunks` CLI, with `usd-core` as a dependency and no USD build required.
- `usdchunks plugin-path`, which prints the installed plugin directory so
  `PXR_PLUGINPATH_NAME` can be set without knowing where pip put the package.
- Licensed under Apache 2.0, matching OpenUSD.
- Continuous integration on Linux (Python 3.10, 3.11, 3.13) and Windows (3.13), including
  a job that installs the built wheel into a clean virtualenv.
- Documentation covering params, groups, and how the runtime works, plus
  `build_docs.bat --share` for publishing the built site to a fileshare or web root.
- A reserved `commit(node)` chunk hook, for chunks whose real work is writing to disk
  rather than authoring into the stage. It runs once per chunk that defines it, in
  topological order, after the DAG solve has settled — where `execute(node)` is the cook
  and is re-run throughout a solve. Disabled chunks never commit, and a module without
  the hook is unaffected. Export USD now implements it, and its Export button calls the
  same function, so the interactive and headless paths cannot drift.

- Scatter Points: Grow Near. A layer weights where it lands by how near it is to what an
  earlier layer placed -- understory under the trees, ferns around the bushes, grass out of
  the shade -- read straight from that layer's instancer (or any points). Inside, Outside,
  Radius, Clear Radius (keep off the trunk) and Scale With Source; multiplied into the
  Density Field. Distances are exact and across the ground, so a one-quad ground works.
- Proximity Field: the same weight painted as a primvar on a mesh, for when the field should
  be seen, painted over or multiplied with a Noise Field (Multiply With).
- Scatter Brush: Spray. A third Output mode that sprinkles points over the surface under the
  brush, Spacing apart, at any mesh resolution; Strength is how much one dab fills, Fill
  sprays the whole surface. Wire it into Painted Points for an instance each, or into Grow
  Near to paint a region.
- Curves to Mesh: a Ribbon profile -- a flat strip the curve's width wide, lying on the
  ground (a road, a river, a path).
- `examples/scripts/biome.py`: a nested forest biome in four Scatter Points layers, each
  growing near (or away from) the ones before it, on stand-in shapes.
- `scene.create` takes a list row's param as `list.row.param`
  (`**{"prototypes.0.proto_path": "/assets/rock"}`), set before the chunk's first cook.

### Changed

- Houdini: Tab > usdchunks > **Import Network...** is now **Chunk Import...**.
- RBD Solver simulates every prim its Target Prim selects (a viewport selection, a list or
  a glob), not just the first. The selected rigid bodies share one solve, so they land on
  and knock into each other; each keeps its own authored mass, friction and collider
  shape. A PointInstancer or an articulated asset among them is still solved on its own.
- Houdini: a chunk node's chunk is named after the node, and renamed with it. Log lines,
  `USD_CHUNKS_TIMINGS` and error messages say "Grass" rather than "ScatterPoints1".
- Scatter Points' Tiles sampling builds its tile 5x to 27x faster, the same tile: a birch
  forest's 0.8-1.6 scales from 3.7 s to 0.3 s, 0.5-2.5 from 59 s to 2.2 s. Candidates are
  tested against the points already kept instead of against each other.
- Blender: opening a network is about 4.7x faster (a 14-chunk house: 6.8 s to 1.45 s).
  Node classes are built per chunk type when a node of it is first made, instead of
  loading the whole library on open, so a chunk's missing packages are asked for when it
  is used. Drawing the node editor is about a third faster: what it asks of the stage per
  param is kept until the stage changes.
- **Breaking:** URDF Import gives a welded link with no collision geometry (a camera mount,
  a tool tip) no rigid body and no fixed joint: it is nested under its parent, which is the
  weld. As a body it was simulated apart from its parent and fell away. A script that read
  that link's `joint_<name>` fixed-joint prim should read the nesting instead.
- Setting a param a chunk doesn't have from a script raises with the list of params it does
  have, including those a chunk makes as it cooks (Pose Articulation's joint sliders, which
  `usdchunks show` can't list). Pose Articulation's description says how its sliders are
  named and set, URDF Import's points to it, the build-network skill has a row for importing
  and posing a robot, and the write-chunk skill starts by checking that no chunk does the job.
- Dragging a gizmo stays on the cursor when the chunk cooks slowly. During a drag a chunk
  cooks at most 30 times a second, with the newest handle value, so mouse moves that arrive
  during a cook no longer queue up behind it. Once a cook takes longer than 50 ms, the drag
  stops cooking while the handle moves, instead of freezing the viewport on every cook, and
  cooks where the handle is held still for a tenth of a second and where it is let go.
  Hosts still call `apply_bindings` every tick. In Blender, the pivot dot now follows the
  mouse instead of the last cook.
- **Breaking:** a recook changes only what changed in the chunk's layer (diff cook). The cook
  writes into a scratch layer, on a stage of only the layers upstream of the chunk, and its
  result is reconciled into the chunk's layer: an unchanged prim sends no notice and a
  changed value is set in place, so the viewport updates it instead of rebuilding it (an
  instance's prototype too). Dragging the house example's box face: the frame after each
  tick 0.30 → 0.19 s; posing a SimReady fridge's door: 0 resyncs where it was ~30, the frame
  ~100 → 37 ms. The composed result is the same as before. A chunk that changes the layer
  stack or what is muted (Edit Target, Layer, a gate), sublayers its own layer, or writes
  onto chunk prims (Override Chunk Prim) is still cleared and rewritten.
  `USD_CHUNKS_DIFF_COOK=0` turns it off. What to change in a chunk module of your own:
  inside `execute()`, read and write through `node.get_stage()` and
  `node.get_edit_context()`, not the scene's stage (`node.get_scene_stage()`,
  `scene.get_stage()`), which no longer holds the layer the cook writes into; keep
  `get_scene_stage()` for the scene's bookkeeping (wiring chunk prims, layer menus). A cache
  kept between cooks is keyed on `node.get_layer_identifier()`, not the edit layer's
  identifier, which changes.
- Pose Articulation writes its op on every link a joint can move, the identity while the
  joint is at rest, so its layer holds the links whatever the pose.
- **Breaking:** a new script Scene (`Scene()`, `Scene.new()`) is in metres: its stage authors
  `metersPerUnit` 1, where it said nothing and USD read centimetres. What a script exports is
  stamped in metres, and chunks that read the units (RBD gravity, unit warnings) follow. To
  keep centimetres, add `scene.create.stage_settings(meters_per_unit=0.01)`. Saved networks,
  stages passed in and usdview, Blender and Houdini scenes keep their own units.
- Export USD writes the files each exported file uses relative to where it writes it (its
  new **Relative Paths**, on by default): a shot's sublayer of its set is
  `../inputs/set.usda`, not where the set sat on the machine that exported it.
- Saving a network writes its input file paths relative to its folder where they sit under
  it, and keeps relative paths naming the same file when saved to another folder.
  Reopened from anywhere, such a network finds them, as USD would.
- **Breaking:** a Merge built from a script lets the last input win, as one built in the
  graph does. `scene.create.merge(a, b)` puts `b` in slot 0, the strongest, so `b` wins
  where both branches author the same prim; it used to put `a` there. A script that relied
  on the first input winning needs its inputs swapped. Saved networks keep their slots.
- **Breaking:** a new Mesh Grid has no checker material. Grid Checker, on by default, binds
  it; a Grid made from the menu or a script sets it off. A script that wanted the checker
  passes `grid_checker=True`. Saved networks keep theirs.
- Export USD never writes over the network. A target that is a file holding a chunk
  network, such as the network's own file when Output Directory is its folder, is skipped
  with a message saying what to change.
- The Particle Solver imports Taichi when it first simulates, not when it loads. Blender
  loads every chunk to make its node types, so New Chunk Network is about a second faster.
- Chunks talk to each other only through wires: an exec input or an `@Node.param@`
  expression. A change no longer sends notices to the chunks wired below it; they are
  marked dirty and cooked. A callback can't listen to another chunk's param, and
  `listen_globally` is only for the stage and the host. Both raise a `ValueError`
  otherwise. A param `add_dependency` across two chunks used to warn and now raises; use
  `connect_value`. The RBD Solver now goes stale through its own cook instead of a global
  listener.
- Menus of what is on the stage fill as they open. A module's new `menu_items(node,
  param_name)` hook gives a Menu its items when the Qt, Flet, ImGui or Blender frontend
  shows it. Skel Pose, Set Variant and Set Camera use it, and no longer listen to the stage;
  Skel Pose walked the whole stage on every stage change to keep its Character menu current.
- Camera's Lock to Free Camera sets the camera's translate and rotate params instead of
  writing its transform straight onto the prim. The cook authors it, so the chunks wired
  below see each move, and the params always match the camera.
- Layer and Export USD wait for their saved values to load before refreshing from the stage,
  and Layer writes its After Layer list only when it changed.
- Opening a network no longer re-cooks what several exec roots share. Each root used to
  solve everything below it, so a Merge of six References and the Scatter below it cooked
  once per root; a root that an earlier root's solve already cooked is now skipped.
  interior_set_v3 opens in 1.1 s instead of 2.5 s, with the same result.
- `chunk.Checkbox` is defined in `chunk_core` and re-exported from `chunk`, unchanged, so
  the framework can add one itself.
- The framework clears a procedural chunk's layer before every `execute()`, so a chunk
  module no longer does. A cook always starts from nothing and authors its whole result:
  a module that forgot to clear can no longer pile up prims or walk its own unique path up
  by one on every cook. Only a layer the chunk owns (anonymous) is cleared; a chunk handed
  its context's file layer, and an `interactive=True` chunk, are left alone. Callbacks are
  not affected -- they still author on top of the cooked result. A chunk module that
  cleared its layer at the top of `execute()` can drop the line.
- View-driven recooks (`recook_for_view`, on every view switch, wire and delete) only
  execute chunks that are stale -- ones a change reached while they could not cook, or
  whose layer is new. The rest are revealed with the result they already hold. A clean
  CAD, URDF or poly-reduce import upstream no longer redoes its work each time.
- What a param drives (`connect_usd_attr`) is re-authored by the framework after each
  cook, as the param's state rather than the cook's output.
- A Light keeps its attribute params across a cook when its prim has the same attributes,
  instead of deleting and rebuilding every one -- and its widget -- on each slider tick.
- Emptying the path of a Reference, Payload, UV Texture or Curves to Mesh now removes its
  output, as emptying Bind Material's already did, rather than leaving the last one.
- Scatter Brush holds its paint on the chunk and authors it on every cook; the Camera
  holds the placement the freecam gave it while locked. Neither keeps state in its layer
  any more.
- `chunk_utils.get_unique_path` is a pure lookup. It no longer clears the asking chunk's
  layer, and takes `own_layer` so a prim only that layer defines is not a collision.

- **Breaking:** the Create Layer and Add Mesh chunks are now Layer (`chunks/usd/layer.py`)
  and Mesh (`chunks/modelling/mesh.py`). A saved network records a chunk's module name, so
  one using either will not load them, and Edit Target's follow entry is now
  "(Follow Upstream Layer)".
- `usd_chunks/plugins/` is split by what each file is. Toolkit frontends moved to
  `usd_chunks.frontends.{qt,flet,imgui,blender}` (`chunk_qt` -> `frontends.qt.factory`,
  `chunk_qt_nodegraph` -> `frontends.qt.nodegraph`, and so on), host entry points to
  `usd_chunks.hosts.{usdview,kraken,houdini}`, and the CLI to `usd_chunks.cli`. The core's
  graph, gizmo and store modules are subpackages now: `chunk_graph` -> `graph.engine`,
  `chunk_graph_layout` -> `graph.layout`, `chunk_gizmo` -> `gizmo.runtime`,
  `chunk_gizmo_types` -> `gizmo.types`, `pin` -> `store.pin`, `stores` ->
  `store.providers` (the `usd_chunks.stores` entry-point group keeps its name). Every old
  module name still imports, as an alias of the same module (see `usd_chunks._moved`). **Host directories moved with no alias**: point
  `PXR_PLUGINPATH_NAME` at `usd_chunks/hosts/usdview` (or `kraken`) and `HOUDINI_PATH` at
  `usd_chunks/hosts/houdini`; `usdchunks plugin-path --host <host>` prints the new path.
  The standalone graphs run as `python -m usd_chunks.frontends.flet.nodegraph` and
  `python -m usd_chunks.frontends.imgui.nodegraph`.

- The example chunk library moved from `scripts/` to `chunks/`. Point `USD_CHUNK_DIRS` at
  `<repo>/chunks`; the test suite adds it itself.

- A network brought in by composition is tweaked, never rewritten. Sublayer a sequence's
  network into a shot, or reference it under a chunkgroup, and editing a param in the shot
  authors a sparse `over` in the stage's edit target (the shot file itself, unless the
  host targets another layer); the sequence file is read-only to the chunk system. Saving keeps the arc (the root layer's foreign sublayers are carried onto
  the file, references stay on their prim) and writes only the shot's overrides, so the
  sequence stays live underneath. Before, opening such a shot moved the sequence's chunk
  prims out of the sequence file, editing wrote back into it, and saving inlined every
  chunk as a full `def` with the arc dropped -- or failed outright for a referenced one.
- `usdchunks run` now writes the outputs a network declares on disk: a network containing
  an Export USD chunk exports its configured files, which it previously did only when the
  Export button was pressed in the UI. Running a network that declares an export exports.
- The host integrations moved from a top-level `plugins` package to `usd_chunks.plugins`.
  Anything importing `plugins.chunk_usd` must now import `usd_chunks.plugins.chunk_usd`.
  A top-level package named `plugins` collided with any other distribution shipping one.
- Callback arity is decided by the callback's own declared signature. Both
  `(notice, sender)` and `(owner, notice, sender)` work for plain functions and bound
  methods alike; previously a plain function declaring `(notice, sender)` never ran.
- Minimum Python is 3.10, which is what the code has actually required.

- Scatter Points cooks faster: Grow Near with Outside 0 samples only the triangles a source
  can reach; Grow Near and the Density Field look up points per grid cell instead of
  rescanning; upright, spun instances are placed as arrays (identical results). A 30-chunk
  forest network builds in 37 s, down from 196 s.

### Fixed

- A network saved before a chunk changed its viewport handles (a `gizmos(node)` hook whose
  handle moved to another anchor, or became a flat box) opened with the old handles: the
  records it was saved with were only brought up to date when an anchor param changed or a
  list was resized. Now each such chunk's handle records are brought in line with what it
  declares after its first cook.

- A network with a chain of about a thousand chunks can be built and opened. Ordering
  its chunks recursed once per chunk and stopped with a RecursionError.
- MaterialX Shader keeps a name you give it (`name="Bark"` in a script, or a rename),
  and copies are numbered `constant_color3_1`, `_2` instead of starting at `constant_color3_`.
- A reopened MaterialX network cooks each shader at most twice. The Surface at the
  bottom of a shader tree cooked once per node above it: 50 times in a 100-node network.
- Big MaterialX networks open faster. Each shader asked which layer to write to once per
  input, and during a cook every ask walked the whole graph above it; now a cook asks once.
  Opening a 100-node shader network: 40% less time.
- Editing a long chain of Transforms on one prim is faster. Each Transform worked out how
  far down the chain every other one sits, on every cook; now those depths are kept until a
  wire in the chain changes. A root edit of a 300-Transform chain: 14.2 s → 9.7 s.
- A cook in a long chain sets up its stage faster. Working out which chunk prims it may
  read walked every ancestor of every chunk wired to it; now it asks once per parent. A
  root edit of a 300-Transform chain: 14.2 s → 12.6 s.
- Recooking a big network walks the session layer once per edit, not once per cook. The
  cooks of one edit share a copy of it, and that copy was compared with the session layer
  before each cook and after it, spec by spec, though between two cooks it almost never
  changes. Building a 300-node MaterialX network: 29.9 s → 25.2 s.
- Each cook in a big network spends less time setting up the stage it cooks on. Reading
  the time offsets of the chunk layers took about 20 µs per layer at 300 chunks and 60 µs
  at 1000, once per cook; now it reads them all at once. A root edit of a 300-Transform
  chain: 14.4 s → 13.4 s.
- Big MaterialX networks build and open faster. To find the Material it belongs under, each
  shader read the inputs of every chunk in the network, once per node between it and the
  Material, on every cook. Now it looks the wire up in an index kept in step with the stage.
  A 300-node shader network: opening 34 s → 15 s, building 33 s → 25 s.
- The first edit after opening a long network is no slower than the next one. Working out
  which chunks are above each chunk walked every param above it, once per chunk; now each
  chunk's answer is made from the answers of the chunks one step above it. A 300-Transform
  chain in usdview: ready 16.7 s → 11.5 s, first edit at the top 16.7 s → 7.6 s. Building it
  from a script: 31.7 s → 15.3 s.
- Many Transforms chained on one prim no longer slow down as the chain grows. Each cook
  walked the chain once per Transform above it; now it walks it once. One cook at the end of
  a 100-Transform chain: 0.29 s → 0.03 s.
- Scatter Points with Max Slope over 90 now covers faces that point down, such as the
  underside of a sphere. New scatters sample with Tiles, which only drops points from
  above, so they stayed on the top half. Over 90, Darts is used instead.
- A Camera made with a prim selected put that prim in Aim At, so it kept turning toward it
  after Aim At Point was unchecked. Aim At no longer fills from the selection.
- You can type into a node's fields again while it has the "made" or "changed" ring.
  The ring took every click on the node, so the fields never got the keys.
- Undoing a chunk's delete left it blocked ("isn't wired above") though its wire was drawn,
  and the chunk below it too. Deleting a chunk in the middle of a chain did the same to
  the chunk below it. Both keep their wires now.
- The first edit of a param writes its attribute and value in one stage change. It made
  the attribute, then set it, so anything listening to the stage first saw an attribute
  holding nothing, and in usdview the set once raised "Accessed invalid attribute ... on
  expired 'Chunk' prim".
- Undo after a gizmo drag left the prim moved: the auto-made Transform chunk left the
  graph, but stayed in `scene.get_chunks()` with its layer still in the stack. The same
  happened to any chunk whose creation was undone, or whose delete was redone. Now the
  chunk goes too.
- The rings on the nodes that made or changed the selected prim come back when the prim does.
  Switching the view away hid the prim and took the rings off; switching back left them off
  until the selection changed.
- A script building inside `chunk.change_block()` no longer gets "no prim at ..." warnings for
  prims that exist by the end of the block (a material binding copies a Duplicate Prim makes).
  The warning now comes from the block's closing cook, only for a path still missing then.
- The ring and "made" / number tag on a node that made or changed the selected prim follow
  the node when it collapses, expands or is resized. The ring kept the size the node had when
  the prim was selected.
- Scatter Points: an Instancer Path under a moved, turned or scaled prim placed the instances
  off the surface, that prim's transform applied twice (flowers on an urn at x = -10 landed at
  x = -20). The instances are now written in the parent's space.
- Duplicate Prim: a copy's relationships and connections into its own subtree now point at the
  copy, not the source. Copies of a prim with a scatter under it kept their instancer aimed at
  the source's prototypes, so pruning the source emptied them; a copied material also lost the
  wiring between its shaders.
- A text field holding megabytes (an Inline USD chunk with a whole terrain pasted in) froze
  the params panel for seconds at every scroll or repaint. Past 256 KB, or a line longer than
  20 000 characters, it now shows a short read-only preview and keeps the text as it was.
  Keep text that big in a file and bring it in with a Reference chunk.
- Override Chunk Prim showed none of its target's params in Houdini: the target is set
  between cooks, when there is no stage to read them from, and the cook then took them as
  built. The cook builds them now.
- Houdini: an imported chunkgroup's own nodes (`space_in`, `space_out` and its output)
  sit by its chunks, a row above and below them, instead of far away where Houdini puts a
  new node. A network drawn so it doesn't read top to bottom (an Output chunk beside the
  chain's head, its wire running back up) is laid out by Houdini as one chain instead.
- Houdini: a pip install of usd_chunks now includes the viewport handles'
  `viewer_states` folder.
- Houdini: a box handle shrank to a point at the origin when the chunkgroup had an input,
  such as a Sublayer. Reading the input's stage swapped out the node's stage before the
  handle was placed on it.
- Houdini: changing a parm upstream in a building network (a Blockout Box face) made the
  nodes below it fail with "xformOp:translate already exists". A chunk that cooked before
  the prim it reads existed was cooked again inside a later node's cook, on that node's
  stage; Houdini now recooks it itself.
- `scene.set()` with several params cooks the chunk once, with all of them. It cooked once
  per param, the first times with only part of the edit: three for `set(move, tx=1, ty=2,
  tz=3)`.
- Blender: quitting ran every chunk module the session never used, and one that could not
  import (PySide6, usdview) stopped Blender disabling the add-ons after it, with a
  traceback. Unused chunks are left alone on quit.
- Blender: Ctrl+click on part of a `component` (a car's wheel) picks the component again
  when its parents carry no `group` or `assembly` kind, which is most real files.
- A relative `USD_CHUNK_DIRS` folder (`chunks`, as CI sets it) is resolved once, when the
  chunks are found. A chunk first used after the working directory changed (a script's
  `os.chdir`) could not be loaded, and making it failed with "not enough values to
  unpack". The same folder was also found twice, under its relative and absolute paths.
- Blender: B (brush) did nothing on a brush chunk just selected in the node editor. The
  viewport tools read the editor's selection as it is now.
- Blender: a Y-up network (usdview's default) lay on its side in the 3D viewport, below the
  ground. The live view now stands it up, as Blender's USD importer does, and scales it by
  `metersPerUnit`. Picking, the pivot, G/R/S, the brush and the camera mirror go through
  the same turn. X, Y and Z after G, R or S name Blender's axes, so R Z turns a prim about
  the up axis on any stage.
- Blender: a chunk param named like one of a node's own properties (`color`, `name`,
  `location`, `width`, ...) was overwritten by the node. Exterior Walls' `color` took the
  node's header grey, so its walls cooked grey in Blender only.
- Blender: a network whose chunks are not on `USD_CHUNK_DIRS` opened as an empty graph
  with only its Output node; the missing chunks were dropped without a word. Each one now
  shows as a red node that names its chunk type, with its wires kept. Open Chunk Network
  warns, and the USDChunks sidebar lists the missing types until they are found.
- Blender: an opened network is framed in the node editor. Its saved positions could be far
  from where the editor starts, so the graph looked empty until Home was pressed.
- Export USD's relative Output Directory or Output File is from the network's folder, like
  every other file path in a param. It was from the working directory, so `output_dir="."`
  wrote a shot wherever a script or `usdchunks run` was started.
- Export USD writes over the files it wrote itself. An unbaked session layer carries the
  network's bookkeeping, so its next export took its own earlier file for a network and
  skipped it. Each file it writes is now stamped as its output; a saved network is not.
- Scatter Points built from a script no longer says "surface prim not found" or "prototype
  path(s) not found" for prims that are above it once it is wired. Its cook before the wire
  now waits instead; a prim still missing once wired is reported as before.
- Closing a script's Scene cooks nothing. Unwiring the chunks recooked what was below them,
  and a referenced group then found the Sublayer above it gone and said it "is blocked" as
  the script ended.
- URDF Import finds a relative Mesh Root from the network's folder, as it does the .urdf.
  It was read from the working directory, so the robot came in without its meshes when the
  network ran from anywhere else.
- URDF Import puts `MeshCollisionAPI` and the Collider approximation only on mesh
  colliders. A box, sphere or cylinder collider collides as itself and carried an
  approximation that meant nothing.
- Dragging a slider on a chunk with Cache Result on no longer writes a cache entry to disk on
  every tick. The entry is written once the chunk stops cooking for half a second, so only
  where the drag lets go is kept. Headless runs still write at once.
- Transform's Aim At no longer fills itself from the selection. In usdview a Transform made with
  a prim selected turned that prim toward itself; Prim Path still takes the selection.
- A network built in a `chunk.change_block()` saves every chunk it made. With department layers
  side by side, the second Layer and its Edit Target were missing from the saved file, and
  the network opened again without what they led to. Edit Target now resolves its layer on
  the scene's stage, not on a cook's throwaway one.
- `usdchunks list` leaves out private modules (a name starting with `_`), which
  `scene.create` refuses to make, so every name it lists can be made from a script.
- An export leaves out the prims a Prune Prim pruned: Export USD (layers and flattened),
  `scene.export` and `usdchunks run -o` kept them as inactive `def`s. A pruned prim inside a
  referenced asset keeps its inactive override, so it stays hidden.
- On Python 3.13 (Blender 5.2 among others) every cook ran on the whole stage. Nothing was
  skipped, and a chunk saw what the chunks below it had done: a Duplicate Prim with a Prune
  Prim below it made inactive copies. Python 3.11 was not affected.
- Export USD never writes over a network file on disk, open on the stage or not. A script
  built with `Scene.new(path=...)` names its root layer after the network file, so
  `scene.commit()` right after `scene.save()` wrote that layer's stripped result over it.
- Scatter Points keeps the rotation of a prototype's source. A cone laid on its side by a
  Transform now scatters on its side; before, only the scale carried over.
- A script building a correctly wired chain no longer gets "X is blocked: ... isn't wired
  above X" or "X reads prims that Y edits, but isn't wired above it" warnings. `scene.create`
  cooks a chunk once before wiring it, and that cook found nothing above it; the warnings
  now wait until the chunk is wired, and one that is not wired still gets them.
- Export USD keeps a relative asset path working when it writes into another folder than the
  network's. A Reference to `inputs/set.usda` exported into `shot/` was written unchanged, and
  USD looked for `shot/inputs/set.usda`. It now names the file it named in the network:
  `../inputs/set.usda` with Relative Paths on, an absolute path with it off.
- Scatter Points follows every Scatter Brush stroke in usdview. With Painted Points wired, only
  the first Points or Spray stroke placed instances; later strokes were skipped. The same
  fix applies to Keep Away From.
- A relative file path in a param resolves from the network file, as in USD, not from the
  working directory: a search path (`inputs/set.usda`) is found in the network's folder, and
  `./` or `../` is relative to the network file. A chunk authors into an anonymous layer, so
  a network only worked when run from the folder its paths were written for. Cooks, the
  stages a chunk reads through, saving, and a file param's existence check all use the
  network's resolver context now; CAD Import, URDF Import and Script Runner find their file
  the same way.
- An exported layer keeps a default prim that one of its sublayers defines. A shot that
  only sublayers its set lost the set's `/World` as default prim, so a Reference to the
  exported shot brought in nothing.
- Duplicate Prim keeps a destination given together with its source. Built in a
  `change_block`, the source's suggested destination (`name_copy`) replaced it.
- A Mesh Cube with 1 for dimx, dimy or dimz wrote no prim at all, and said nothing. They
  count points along an edge, so they now start at 2, a plain box.
- Inline USD warns when its text does not parse; it imported nothing and said nothing, and
  whatever relied on its prims quietly fell back (a Scatter Points to its default cube).
- A Camera made in a `change_block` keeps the focal length and apertures a script gives
  it. The preset menus put the default body's 50 mm back over them when the block ended;
  now only choosing another body or format sets the lens.
- A chunk made by `scene.create` with float params cooked once more per float: USD stores
  them as 32-bit, the read-back (0.16 -> 0.1599999964) counted as an edit. Compared within
  float precision now; a 45k-instance Scatter Points cooks once, not ten times.
- Scatter Points' Keep Away From with Spacing 0 and distance 0 sampled a curve every half
  micrometre -- out of memory on a road. The curve's width sets the step.
- A chunk that sets its own params while it cooks (Light, Wedge) cooked everything below it
  twice -- once in the middle of its own cook, against a half-written layer -- and was left
  dirty, so the next edit of any chunk below it cooked it again. Now what is below it cooks
  once, after it has finished, and a chunk that has just cooked is clean. On an interior set
  with a 5000-instance Scatter, the first edit of a Transform after opening takes 280 ms
  instead of 586 ms, and a Transform edit no longer cooks the Light above it.
- Apply Schema and MDL to MaterialX never cleared their layers, so repeated cooks left
  stale output behind.
- A chunk with no layer of its own, or one in a context's file layer, bumped its claimed
  prim path on every cook (`cam1`, `cam2`, ...) -- its own prim from the last cook read as
  a collision.

- Callbacks whose owner had been garbage collected were invoked with the wrong number of
  arguments, raising `missing 1 required positional argument` during teardown. Such
  connections no longer dispatch at all.
- The node graph's application-level key-event filter is now removed when its view goes
  away. It previously kept the entire view alive and stayed installed for the rest of the
  session.
- Bundled icons and `plugInfo.json` files are included in the wheel; icon lookup resolved
  outside the package and broke on an installed copy.
