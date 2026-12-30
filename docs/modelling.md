# Modelling chunks

Chunks for a person to model with: pick parts of a mesh, then cut, extrude and push them
around. Each step is a chunk in the network, so it stays editable, saves in the `.usda`
and works with undo and redo. They are in [`chunks/modelling/`](https://github.com/HuginStudios/usd_chunks/tree/main/chunks/modelling).

## Groups

A pick is a **group** of faces, points or edges. Face and point groups are `UsdGeom.Subset`s
under the mesh. Edge groups are int arrays on the mesh, `modelling:edges:<name>`, as point
pairs: usdview's renderer warns about edge GeomSubsets on every redraw.
Select writes one, and so do the chunks that make new faces (Extrude writes `extruded`).
The chunks after them take a group by name.

Every box that takes a group also takes **selection text**:

| Text | Means |
| --- | --- |
| `top` | the group called `top` |
| `top sides` | both groups |
| `faces 0-11 14` | faces 0 to 11, and 14 |
| `points 3 4` | points 3 and 4 |
| `edges 3/7 7/8` | the edge from point 3 to 7, and from 7 to 8 |
| `*` | everything |
| `* ^top` | everything except `top` (`^` takes a word away) |

A group may be called `face`, `points` or `all`: on its own the word is the group, and with
numbers after it (`faces 3`) it is the word.

Picked numbers only fit the mesh they were picked on. Select notes the face and point
counts when you pick, and warns when the mesh above it changes. Groups follow the edits
below them, so prefer a group name over numbers where you can. This holds in a script
too: face numbers worked out once go stale after the first chunk that adds faces, so pick
by Box, Sphere or Facing (measured at rest) or by group.

A chunk that finds nothing to work on (a group that matched nothing, a name the mesh
doesn't have) leaves the mesh as it was, says so in its readout and logs a warning.

## Shared code

Three files in `chunks/modelling/` are not chunks (they have no `main()`):

- `mesh_edit.py` holds the code every modelling chunk shares: reading and writing the mesh,
  the topology tables (faces, corners, edges, twins), the maps that carry UVs, primvars,
  groups and holes through an edit, and the selection text above.
- `shapes.py` is the outline language Profile Solid, Revolve, Sweep and Loft read
  (`rect(0.4, 0.3, r=0.02) - circle(0.05)`).
- `solid_field.py` is the signed distance fields and surface rebuild Rock and Melt share.

Each chunk loads them by path, because only the top `chunks` folder is on `sys.path`.

## Packages they need

Most of them need only numpy, and some scipy. Boolean, and the outline language's shapes
(`rect(...)`, `circle(...)`, joined with `+`, `-` and `&`) in Profile Solid, Sweep and Loft,
need [manifold3d](https://pypi.org/project/manifold3d/); a plain corner list does not. Rock
and Melt need [scikit-image](https://pypi.org/project/scikit-image/). Each chunk lists what it
needs in its `requirements`, and usdview asks before installing it (see
[Chunk requirements](chunk-requirements.md)).

## The chunks

| Chunk | What it does | Writes |
| --- | --- | --- |
| Profile Solid | A closed solid from a 2D outline pushed Depth thick (a prism): a boom's bent side, a bucket's side, a cab's side view; concave outlines are fine | `front`, `back`, `sides` |
| Revolve | A 2D profile turned about the Y axis, like a lathe: a spindle, a bowl, a knob; Flats cut flat faces round it (a hex nut) | `outside`, `flats`, `start`, `end` |
| Sweep | A section (circle, rectangle or an outline of your own) swept along a path into a solid: a handle, a bent pipe, a frame's moulding, a spring; the path is points, an arc, a helix or the curves of a BasisCurves prim | `sides`, `start`, `end` |
| Loft | A solid through cross-sections along a spine: a knife blade, a guitar neck, a boat hull; Match Points or Corners keeps the sections in step | `sides`, `start`, `end` |
| Rounded Box | A box with evenly rounded edges and corners, each face bulged out or in by Pillow: a phone, a remote, a cushion | `top`, `bottom`, `front`, `back`, `left`, `right` |
| Superellipsoid | One mesh, shaped by two exponents, that is a sphere, a cube, a cylinder, a pillow, an octahedron or a star (presets name them); poles on Y, smooth normals | `st` (UVs) |
| Boxes | Many boxes in one chunk, a row each (two corners, a name, a Repeat, a Mirror twin): a cabinet's boards, a shelf unit, a staircase's treads | a group per box, or a prim per box |
| Select | Picks faces, points or edges by click, numbers, box, sphere, facing or field | the group you name |
| Group Edit | Adds, subtracts, intersects, inverts, grows or shrinks groups | the group you name |
| Delete | Removes a group of faces, keeps only it, or hides it as holes | |
| Move Points | Moves, rotates, scales or pushes a group along its normals, about a pivot you pick, with a soft falloff measured to its points, its surface or along one axis; one handle | |
| Nudge | Sculpt brush: push, pull, smooth; strokes kept by position | |
| Edit Mesh | Box modelling as in Blender's edit mode (move, extrude, delete, loop cut) on the latest mesh, which the node keeps, with Blender's E, S, G, R, X keys in the viewport, 1, 2, 3 for points, edges, faces, and L for a loop cut. Each step picks points, edges or faces; Extrude goes along the normals or X, Y, Z with a scale (E, E Z, then S), or freely with a transform handle, and edges extrude as a strip of quads. Scripts and agents write the steps as rows: see [Edit Mesh](#edit-mesh) | `extruded`, `extrude_sides`, `loop_cut` |
| SDF Sculpt | Fuses meshes (cubes, spheres, any closed mesh, placed with Transform) into one: each a signed distance field, joined in a list that fills itself from the meshes under Shapes, each row Add, Subtract or Intersect with a Blend that rounds the join; meshed once, at a preview resolution or finer with Detail on Final. Remove Shapes (on) deactivates the meshes fused | the fused mesh |
| Extrude | Pushes faces out along their normals, with inset, end scale (an even taper) and divisions, spaced evenly or at the rows of the mesh round them (a lining inside planking) | `extruded`, `extrude_sides` |
| Inset | Shrinks faces inward with a border ring | `inset`, `inset_border` |
| Knife Cut | Slices the faces under a line drawn in the viewport | `cut_edges` |
| Loop Cut | Edge loops round a ring of quads from a clicked edge, by share or by distance, from one end or both | `loop_edges` |
| Boolean | Union, difference or intersect with another mesh, or several at once (a list, a pattern, a group) as their union (manifold3d); faces it didn't cut keep their shape | `cut_faces` |
| Bevel | Rounds or chamfers edges, with width and segments | `bevel_faces` |
| Deform | Bends, twists or tapers along an axis, within a range, from either end or from the middle; a taper can narrow one way only (a V) | |
| Displace | Pushes points by noise or a wave, along their normals or an axis: a boulder's lumps, bark, fabric creases (the mesh needs points across its faces) | |
| UV Project | Box, planar, cylinder or sphere UVs on a group, projected at rest (so a bend below keeps them straight) or on the current shape | `st` |
| Subdivide | Method Renderer (new chunks): marks the mesh catmullClark (bilinear without Smooth) and leaves the cage, so the renderer subdivides it with OpenSubdiv as it draws, at its complexity. Method Bake (saved networks, and any Group): splits faces into quads at their centres and edge middles; keeps the shape, or Smooth rounds it, keeping creased edges sharp | |
| Mirror | Cuts the mesh at a plane, keeps one side and mirrors it across, welded down the middle | `mirrored` |
| Bridge | Joins two patches of faces with a tube of quads, straight or curved: a handle, a strut, a tunnel; ends with different numbers of edges are lofted (a square to a circle) | `bridge` |
| Solidify | Gives a surface thickness: a sheet becomes a closed plate, a closed mesh a hollow shell | `solidify_back`, `solidify_rim` |
| Separate | Splits a group of faces off into its own mesh prim, or each connected piece into one (36 planks off one hull) | the new prims |
| Normals | Writes normals, smooth across soft edges and split at hard ones (by angle or an edge group), area-weighted; put it last | `normals` |
| Copy to Points | Copies a prim onto every face or point of a group, turned along the normal (shields along a strake); a PointInstancer that follows the mesh | the instancer |
| Snap to Surface | Moves points onto another mesh, to the nearest point or along a ray; each point (a plank laid on a deck) or the group as one (a rudder against a hull) | |
| Rest On | Moves prims up or down until their bounds' bottom rests on another prim's top (on 0 with no Onto): a prop on a table | its own transform op on each prim |
| Rest On Surface | Sets prims down on the surface under them, not on its bounding box: a book on a rumpled sofa seat | its own transform op on each prim |
| Rope | Hangs ropes between points on other prims as curves that sag like a chain (shrouds from a masthead to the sheer); one end to many, or pairs; follows its ends live. Curves to Mesh sweeps them into tubes | the curves (Ropes) |
| Cable | Runs an electrical cable between two parts, through clips, at a fixed length: hangs and bows as a real one does and follows the parts frame by frame (a camera's USB lead down a robot arm). Round, Flat (servo lead) or Twisted wires, USB-C, Servo or Round plugs, MaterialX looks; bit-for-bit repeatable | the cable's Xform (Cable) |
| Lattice Cage | A box of control points (inside ones too) fitted round a mesh or group along its own axes; its sides are point groups, so Move Points, Nudge or Deform can shape it | the cage, `min_x` ... `max_z` |
| Lattice | Deforms a mesh as its cage moved: Smooth (free-form, every control point blended) or Linear (each cell); live as the mesh or the cage's moves change | |
| Rock | Rocks, boulders, sea stacks and arches: pushes a closed mesh's surface by a 0..1 field, as a solid, so bulges merge and nothing folds through itself | |
| Melt | Melts scattered rocks into each other and into the ground with soft fillets; Keep Parts leaves the parts (trees) as they are and raises the ground round them; Draft melts at half the Resolution while you lay a scene out | a mesh per group of touching parts, with blend weights (`melt`) |

Subdivide is for what needs points across a face: a per-point field (Edge Field, Noise
Field) or a Scatter Points density read from one. On a model made of a few big faces every
point is on an edge, so an Edge Field marks everything. Smooth rounds the mesh off
(Catmull-Clark) as real points, so a scatter or a field below sees the smooth surface;
setting the mesh's `subdivisionScheme` to `catmullClark` only smooths it when USD draws
it, and the chunks below still see the coarse mesh.

**Creases** make a hard edge without support loops. Edit Mesh's Crease step writes them as the
mesh's `creaseIndices`, `creaseLengths` and `creaseSharpnesses`; the mesh chunks carry them
through their edits (a loop cut across a creased edge leaves both halves creased), and Smooth
Subdivide keeps them sharp by OpenSubdiv's semi-sharp rules, writing out what is left of each
sharpness. The renderer reads the same attributes on a `catmullClark` mesh.

## Edit Mesh

Edit Mesh is box modelling: start from a Cube (or any mesh), pick faces, extrude them, scale
them, move them, cut loops across them. It is the chunk for a shape no other chunk makes and
no file has: a stool, a bottle, a banana.

**The node holds the latest mesh.** **Steps** has the edit in work, whose values you can still
change. The next edit puts it into the mesh, which saves with the scene, and Ctrl+Z takes edits
back one at a time. For a way back further than undo, save versions of the scene. So one Edit Mesh
holds a whole model: a hand made of 130 edits opens in 0.3 s, where a node or a row for each took
10 s.

- **Apply** puts the steps into the mesh now. **Remove Last** drops the last step.
- **Start Over** drops every edit and begins again from the mesh above. A change to that mesh
  after the first edit does not come through; the readout says when there is one. What does not
  hang off the points and faces (the transform, the material) still comes from above.
- **Keep Steps** (off) keeps every edit as a row, done again in order on each cook. Use it when the
  first mesh or an early step will change, and pick by group name: points, edges and faces picked
  by number are other ones once a step above changes the mesh.
- A scene saved before this opens as it was, with all its steps. The next edit puts them into the
  mesh.
- An animated mesh keeps its steps.

**In usdview**, select the chunk and its mesh shows by the step's Mode: a dot on each point,
or the edges or faces themselves, lit under the mouse and white when picked. Click one to pick
it, Shift adds, Ctrl toggles, C brushes, a click on nothing lets go.

**Points, edges or faces:** press 1, 2 or 3 over the mesh, as Blender's select modes. What is
picked comes along as the new kind: faces picked, then 2, picks their edges (points to edges
or faces keeps only those whose points are all picked). The step's Mode column does the same
by hand. Then, over the mesh:

| Key | Does |
| --- | --- |
| E | Extrude the pick; the mouse sets how far |
| S | Scale the pick (after E: the extrude's end scale) |
| G | Move the pick |
| R | Rotate the pick |
| X | Delete the pick: faces, or the faces a picked edge or point is on |
| V | Rip the pick: tear the mesh open along picked edges (or the edges between picked points); picked faces tear off along their border |
| F | Fill the pick: picked open edges, or the open edges between picked points, get faces (two edges a quad, a hole quads across it, the borders of two separate pieces a ring joining them) |
| M | Merge the pick into one point; the step's Merge menu has Collapse (each run of picked edges to a point) and By Distance (points nearer than Distance) |
| 1, 2, 3 | Pick points, edges or faces from now on |
| L | Loop Cut: hover an edge to see the loop, click to cut, move the mouse to slide it along the edges, click to settle (Esc: back to the middle); its new edges stay picked, so S scales them |
| X, Y, Z | Lock a running E, S, G or R to an axis |
| click, Enter / Esc | Keep / drop |

Each key adds a step. After the last step its dots show its result, with an extrude's new top
still picked, so E, S, E runs as in Blender. Picking alone never changes the mesh. The `+
Extrude`, `+ Delete` (and the other) buttons add a step on the current pick; a Loop Cut shows
the loop under the mouse before the click. The dots and edges hide behind the step's own mesh,
not a smoothed one further down, unless the viewport is in wireframe.

**From a script or an agent**, write the rows. Each row is a dict by column name:

| Column | For |
| --- | --- |
| `op` | `Move`, `Extrude`, `Delete`, `Loop Cut`, `Rip`, `Rip Fill` (Blender's Alt+V: the picked edges open by `distance` and the gap is filled round a new line, the points `rip_line`; new edges right there with no loop cut through the rest), `Fill` (Blender's F: faces over the picked open edges, the group `filled`), `Merge` (Blender's M, by `merge`: `At Center`, `Collapse`, or `By Distance` with `distance`; the group `merged`), `Circle` (the picked points round onto a circle in their plane, as LoopTools' Circle: a 3 x 3 patch becomes round), `Crease` (Blender's Shift+E: the picked edges, or picked faces' border, stay sharp when subdivided) |
| `pick` | What it works on: a group name (`top`, `extruded`), `faces 0-3 8`, `points 3 7`, `edges 3/7`; `*` is all, `^name` takes away. Bare numbers are faces |
| `mode` | `Auto` (faces for Extrude and Delete, points for the rest), `Points`, `Edges`, `Faces` |
| `tx` `ty` `tz`, `rx` `ry` `rz`, `sx` `sy` `sz`, `soft` | Move: by how much, about the pick's middle; Soft Radius pulls the points round it along |
| `direction`, `distance`, `inset`, `end_scale` | Extrude: `Normal`, `X`, `Y`, `Z` or `Free` (placed by tx..sz), how far, the top's inset, the top's scale |
| `cuts`, `position` | Loop Cut: how many loops across the picked edge, where one goes |
| `sharpness` | Crease: 0 (takes a crease off) to 10 (a hard edge); each level of subdivision uses up 1 |

A Rip on a closed loop parts the mesh in two pieces whose borders lie on each other: a parting
line for a two-shell product. Name the loop's points on the cage with Select (Points, a thin
Box), shape on (extrudes and the mirror carry the group to the copies), Rip by that name, then
Separate with Group `*` and Each Piece makes each shell its own prim to subdivide and solidify.

Name faces with Select first and pick them by name: picking by number breaks when the mesh
before it changes, a group follows it. Each Extrude names what it made `extruded` (the new
top) and `extrude_sides`, so the next step picks `extruded` to keep going:

```python
from usd_chunks import Scene, chunk

with Scene.new() as scene:
    c = scene.create
    with chunk.change_block():
        box = c.cube(prim_path="/World/stool")
        top = c.select_elements(box, prim_path="/World/stool", group="top",
                                method="Facing", dx=0.0, dy=1.0, dz=0.0)   # the faces facing +Y
        stool = c.edit_mesh(top, prim_path="/World/stool", steps=[
            {"op": "Extrude", "pick": "top", "distance": 0.3, "end_scale": 0.6},   # a neck
            {"op": "Extrude", "pick": "extruded", "distance": 0.5, "end_scale": 1.6},  # the seat
            {"op": "Move", "pick": "extruded", "ty": 0.1},
        ])
        smooth = c.subdivide(stool, prim_path="/World/stool", levels=2, smooth=True)
    scene.set_output(smooth)
```

Through MCP the same rows go to `set_params(chunk="EditMesh", params={"steps": [...]})`. The
list replaces the rows there, so a batch that came out wrong is sent again, corrected. When it is
right, `press_button("EditMesh", "apply")` puts it into the mesh, and the next batch goes to the
same node. In Python: `node.get_param("apply").click()`, then `scene.set(node, steps=[...])`, outside a
`change_block`. A model whose steps you want to change later keeps them: don't press Apply. Then read the chunk's `readout`: it counts the
steps and names any that were skipped (`2 Move: skipped: there is no group called 'tpo'`) or
picked nothing, and `inspect_prims` or a viewport image shows the shape. Build in a few steps
at a time and look, as you would by hand.

## Melt

Melt joins rocks to each other and to the ground the way a signed distance field does: each
part (a mesh, or one instance of a scatter) becomes a distance field, parts closer than Blend
are joined by a smooth minimum, and the result is joined to the Ground over Ground Blend. The
rocks keep their detail; only where two things meet does the shape change, and the seam gets
a fillet.

- **Parts** is the rock instancer (or meshes), **Ground** the terrain. Give the rocks an
  instancer of their own, so plants stay out of it.
- Each group of touching rocks becomes one mesh under **Output**, with the ground's material
  bound to it. Its parts leave the scene: an instance is dropped from its PointInstancer, a
  mesh is hidden. The ground itself is not changed; the new mesh's edge sinks just under it.
- **Blend Primvar** (`melt`) is 1 on the rock and 0 on the ground, for a material to mix rock
  into ground by. Melted meshes have no UVs: shade them by position (triplanar).
- **Keep Parts** is for trees and scanned rocks: they stay as they are, with their own
  materials, and only the ground rises round the foot of each. Set them down on the ground
  first.
- **Draft** melts at half the Resolution, much faster, while the layout changes. Turn it off
  for the final meshes.
- Moving one rock melts again only the part of its clump it reaches.

## Examples

Two example scripts build small networks to open in usdview:

- `examples/scripts/mug_door_table.py`: a mug, a door with a window and a table (Select,
  Inset, Extrude, Bevel, Boolean, Loop Cut, Group Edit).
- `examples/scripts/jar_bowl_panel.py`: a two-handled jar, a bowl and a panel (Bridge,
  Mirror, Solidify, Loop Cut by distance, Subdivide with Smooth).

```
USD_CHUNK_DIRS=chunks python examples/scripts/mug_door_table.py
usdview examples/scripts/out/showcase.usda
```

Each writes its networks to `examples/scripts/out/`, or to a folder you give as the first
argument, and prints whether each mesh came out closed.

## In the viewport

The viewport tools (picking in Select and Loop Cut, the Knife Cut line, the Nudge brush) use
the brush handle, which comes with the usdview handles (see
[Gizmos](install.md#gizmos-viewport-handles)). Press B in usdview with the chunk's mesh
selected. A click, drag or stroke changes one param when you let go, so it is one undo step.

## Known gaps

Found by modelling a mug, a door with a window and a table with only these chunks
(`examples/scripts/mug_door_table.py`), by modelling a clinker-built ship, and by using the
tools in usdview:

- **Bridge and Loft work inside one mesh.** Two parts in separate prims (a stem and a hull) are
  joined by first making them one mesh (Boolean, Union).
- **Boolean leaves some triangles round a round hole.** Faces it didn't touch keep their
  shape, and so does a cut face that is still one convex piece, so Loop Cut still walks the
  rings of quads the cut didn't reach. A face with a hole through it is split into convex
  pieces from the Boolean's own triangles: a square hole leaves four quads, a round one
  quads and triangles mixed (a 16-sided hole through a cube: 52 faces, 24 of them triangles).
- **Loop Cut is slow on dense meshes when Along cuts many rings.** On a sphere of 51,000 faces,
  Along Y with 2 cuts (11,776 new edges) took about 7 s; one picked ring took about 1.3 s.
- **Which end Loop Cut measures from** is the picked edge's lower-numbered point, which a
  click doesn't show; Flip turns it round. (Offset places loops by distance, and Mirrored
  puts the same loops in from the far end, so a support loop near both ends is one chunk.)
- **A second Loop Cut along the same axis cuts every stretch.** On a box with two loops across
  Y, Offset 0.05 put a loop in each of the three stretches, not one; the box bot's body grew to
  40,000 faces that way. At puts a loop at each coordinate given ('0.292 0.305', in the mesh's own
  units) whatever loops are there. The readout gives the faces before and after; Edit Mesh calls
  out a step that made four times the faces, and names a picked group that is empty.
- **Picking four corner faces by params** took two Box selects and two Group Edits. In the
  viewport it is four clicks.
- **Several brush chunks on one mesh:** B uses the one nearest the view unless you select the
  chunk in the graph first.
- **A Transform on a parent Mesh made** does nothing: the parents Mesh adds have no type.
  Move the mesh itself.
- **Lattice has no handle on each cage point.** Move cage points with a Move Points on one of
  the cage's side groups (`max_y` is the top), or pick them with Select first. Each set of
  points moved is its own Move Points.
- **Mirror with a large Weld can double edges** where the mesh runs along the mirror plane: a
  tube cut lengthwise with Weld 0.05 keeps faces from both sides there. Keep Weld small.
- **Bevel can fold where it ends at a point with four faces**, when the two edges it slides
  along are nearly opposite (a torus 6 x 12 at angle 55 shows it): the end is a sliver
  triangle turned over.
- **A Bridge between two patches facing odd ways can twist through itself.** Patches that face
  each other bridge cleanly.
- **A Select Box edge exactly on a face** can pick that face or not after the file is reopened
  (sliders save as 32-bit floats). Keep box edges a little off the faces.
- **Melt after a reopen:** when a network opens from the cook cache, the first edit melts every
  group once. What Melt keeps between cooks is not saved; the edits after that melt only what
  they reach.
- **Melt can't melt a tree made of loose pieces** (needle or leaf cards): it has no inside.
  Melt leaves such a part as it is and names it in its readout. Its trunk alone melts, or use
  Keep Parts.
