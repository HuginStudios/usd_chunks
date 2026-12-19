# Chunks by task

Every chunk, grouped by the job it does, with when to pick it over its neighbours. Use it to
choose; `common-chunks.md` has the key params of the ones most networks use, and
`usdchunks show <name>` has every param. A chunk that builds the object you need beats
modelling it from boxes: look here before you model anything. When nothing here or in the asset libraries builds it, model it: `edit_mesh` box-models from a cube, `sdf_sculpt` fuses soft shapes, and the modelling chunks below extrude, bevel, loft and sweep.
The same goes for changing what chunks made: a material's colour, a label, an attribute. Use a chunk for it
(`colorcorrect`, `semantics`, `property_editor`), not USD written by hand or edits to the exported file, which
the network can't show, change or rebuild.
`tests/test_skill_chunks_by_task.py` checks that every chunk is listed and every name exists.

## Make objects

- `shape`: USD's own Cube, Sphere, Cylinder, Cone, Capsule, Plane prims, centred on the prim. Pick it for simple stand-ins and colliders.
- `mesh`: polygon meshes with UVs (cube, sphere, torus, cone, tube, grid, ground). Pick it when the object needs a textured material, a scatter surface or a deformer; the ground and grid entries make terrain bases.
- `fence`: a whole fence (posts, rails, pickets) along a line or a curve, following the terrain, from new-built to derelict (`picket_fence`, `ranch_fence`, `board_fence`, `derelict_fence` presets). Use it rather than posts made of boxes. A straight one runs `length` along +X from its origin.
- `house`: a cottage with real window openings, floors, a chimney and a tiled roof; width re-tiles the bays. Its footprint runs from its origin to `width` (+X) and `depth` (+Z). Use it for any house or cottage before you model one.
- `prim`: an empty prim of any type (Xform, Scope ...), for grouping or a typed prim no other chunk makes.
- `inline_usd`: any USD you can type as `.usda`: an `over`, a typed prim, time samples (keyframes). The fallback when no chunk makes it.
- `cad_import`: a STEP or IGES CAD assembly, keeping its hierarchy, instancing and colours.
- `urdf_import`: a URDF robot as UsdPhysics links, joints and colliders.

## Bring in files

- `reference`: a file at a prim path you choose; local edits stay overrides. The usual way to bring in an asset, or a ready-made chunk group (`examples/groups/*.usda`, its lofted params set by name).
- `payload`: like `reference`, but the user can unload it: heavy sets and crowds.
- `sublayer`: whole files under the scene (a set, another department's layer); no prim path of their own.
- `value_clips`: per-frame or per-range files on a prim (sim caches, cycles).

## Place, copy and arrange

- `transform`: move, turn, scale prims about a pivot; aim a light or camera at a prim or point.
- `reset_transform`: clear a prim's transform ops.
- `duplicate_prim`: N copies in a row, ring or spiral (stairs, columns, a fence of objects), full copies or instances.
- `scatter_points`: many instances of one or more prototypes over a mesh as a PointInstancer: rocks, trees, grass, clutter. Spacing or density, slope cut-off (`max_slope`), `avoid_prims` to keep clear of other prims (their points, curves, and the ground under a mesh, so a house's floor stays empty), exact counts. Rules Per Row gives each prototype row its own fields, slope band, spacing, and rows to keep away from or stay near (trees on gentle ground clear of rocks, bushes round the trees) in one chunk.
- `noise_field`: a 0..1 noise field. Patches: a density for `scatter_points`, so instances clump instead of an even spread. Fractal (with presets): the noise land and rock are made from, for a shaper chunk to move points by.
- `proximity_field`: a density from nearness to other points: grass around rocks, undergrowth under trees.
- `height_field`: a density from height: trees below a tree line, nothing on the peaks. Its `subset` gives the band its own material (a sandy shore, rocky tops).
- `edge_field`: a density from sharp edges (`find` Outer Edges) or inner corners (Inner Corners): chips and rubble along a building's edges, dirt in its corners, worn paint read in a material. Needs a mesh with divisions.
- `scatter_brush`: paint where `scatter_points` (or `vine`) may place, by hand.
- `edit_instances`: fix single instances of a scatter by hand: move, turn, size or remove one (B and a click in the viewport, or rows of `at_x/y/z` from a script). Put it after `scatter_points`. An edit finds its instance by place, so a new seed never moves it to another one.
- `merge_instancers`: join PointInstancers that share assets, so a renderer builds each asset once.
- `points_to_instancer`: animated Points (dust, sparks, a particle bake) as instanced meshes, for renderers that draw no Points.

## Grow and draw curves

- `vine`: climbing vines over the painted part of a mesh, with points for leaves.
- `add_curves`: hair or fur strands on a mesh's faces.
- `groom_guides`: the start of a groom: guide strands over a mesh for fur or hair, styled by key guides you drag. Pick the groom chunks over `add_curves` for a coat you clump, curl and colour.
- `groom_hair`: dense fur or hair from `groom_guides`' guides, in layers (undercoat, main coat, guard hairs), with a preview share and camera level of detail.
- `groom_clump`: gather `groom_hair`'s strands into clumps (locks), pulled in toward the tip.
- `groom_bend`: bend whole clumps sideways, in arcs or J hooks.
- `groom_curl`: curl or wave each lock as one ringlet.
- `groom_frizz`: frizz the strands toward the tip, with a share of loose strays.
- `groom_look`: colour the hair with a hair material: melanin or any colour, shades, stripes or patches. Put it last.
- `trails`: a curve through every position a point has had over time (motion paths, streaks).
- `curves_to_mesh`: curves (vines, hair, trails) as tube meshes with UVs, so they take a real material.

## Model a mesh step by step

Most of these read and write named groups of faces, points or edges (`top`, `faces 0-11`, `* ^top`),
so a later step finds what an earlier one made; see `docs/modelling.md`. Model with them before you
stack boxes.

- `rounded_box`: a box with rounded edges and corners (a phone, a cushion); Pillow bulges its faces. Groups `top`, `front` ...
- `superellipsoid`: one mesh that becomes a sphere, a cube, a cylinder, a pillow, an octahedron or a star.
- `boxes`: many boxes in one chunk, a row each, from corners: cabinet boards, shelf units, stair treads.
- `profile_solid`: a closed solid from a 2D outline pushed Depth thick: a side view (a bracket, a boom's side); concave is fine.
- `revolve`: a 2D profile turned about Y, like a lathe: a vase, a jar, a bowl, a wheel.
- `sweep`: a section swept along a path into a solid: a handle, a bent pipe, a spring, a moulding.
- `loft`: a solid through cross-sections: a knife blade, a guitar neck, a boat hull.
- `rock`: shapes a closed mesh into a rock, boulder, sea stack or arch by a 0..1 field (`noise_field` Fractal); bulges merge, nothing folds through itself.
- `melt`: melts scattered rocks into each other and into the ground with soft fillets; each touching group becomes one mesh. Keep Parts leaves trees as they are and raises the ground round each foot.
- `select_elements`: a named group of faces, points or edges, by click, numbers, box, sphere, facing or field. The first step of most edits.
- `group_edit`: a group from other groups: add, subtract, intersect, invert, grow or shrink.
- `extrude`: pushes a group of faces out along their normals, as one region or each face; names the top and side faces.
- `inset`: shrinks faces inward with a border ring: the start of a window, a panel or a recess.
- `bevel`: rounds or chamfers edges with a width and segments; Along keeps the edges along one axis.
- `loop_cut`: edge loops round a ring of quads, at a set position; Along cuts every ring one way (support loops before `subdivide`).
- `knife_cut`: new edges along a line drawn in the viewport.
- `subdivide`: splits faces into smaller quads, keeping the shape or smoothing it (Catmull-Clark), so a field or a scatter has points across each face.
- `boolean`: union, difference (a hole) or intersect with one cutter or several, as one closed solid.
- `sdf_sculpt`: fuses shapes (cubes, spheres, capsules, any closed mesh) into one smooth mesh, each added, subtracted or intersected with a Blend that rounds the join: organic forms, a character blockout, a soft boolean. Pick it over `boolean` when the joins should be rounded.
- `bridge`: a tube of quads between two patches of faces: a handle, a strut, a tunnel.
- `mirror`: model one half and the other follows, welded down the middle.
- `solidify`: gives a surface thickness: a sheet becomes a plate, a closed mesh a hollow shell.
- `delete_elements`: deletes a group of faces, keeps only that group, or hides it as holes.
- `separate`: splits a group of faces, or each loose piece, into a mesh prim of its own.
- `normals`: smooth normals across soft edges, split at hard ones, by angle or group.
- `uv_project`: box, planar, cylinder or sphere UVs on a group of faces.
- `deform`: bends, twists or tapers a mesh along an axis, within a range of its height.
- `displace`: pushes points by noise or a wave: boulder lumps, bark, fabric creases, folds.
- `move_points`: moves, turns, scales or pushes a group of points along their normals, with a soft falloff.
- `nudge`: a sculpting brush: push, pull and smooth points.
- `edit_mesh`: box modelling, as in Blender's edit mode: model a shape no chunk makes (a stool, a bottle, a banana) from a cube by steps (extrude, move/scale/rotate, delete, loop cut, knife). You can model with it: write the steps as rows, picking faces by a `select_elements` group and then `extruded`; SKILL.md, "Box model a shape", has the recipe. Also for hand edits no group describes.
- `lattice_cage` / `lattice`: a cage of control points round a mesh, then the mesh deformed smoothly as the cage's points move.
- `snap_to_surface`: snaps a mesh's points onto another mesh, nearest point or along a ray.
- `copy_to_points`: copies a prim onto every face or point of a group, turned to face out (bolts, studs, handles).
- `rest_on`: moves prims up or down until their bounds sit on another prim's top.
- `rest_on_surface`: sets each prim down on the actual surface under it (a book on a rumpled sofa), not on its bounds.
- `rope` / `cable`: a sagging rope between points on other prims, as curves; a cable between two parts that follows them as they move.

## Modelling tools

- `poly_reduce`: fewer triangles on a heavy mesh, keeping its silhouette, UV seams and materials.
- `remesh_proxy`: one closed proxy mesh for what decimation can't reduce (leaf cards, CAD assemblies).
- `uv_unwrap`: automatic UVs (xatlas), e.g. on a proxy before baking.
- `bake_textures`: bake a detailed asset's colour, roughness, metal and normals onto a low-poly mesh.

## Materials and colour

- `preview_surface`: a simple UsdPreviewSurface (colour, roughness, metal, opacity) bound to prims. The default for a plain material.
- `set_display_color`: a flat viewport colour, no material.
- `mtlx_shader`: a MaterialX shader (Standard Surface and others), every input from its definition.
- MaterialX nodes, each its own entry (an `mtlx_shader` preset): `colorcorrect` to tint, grade, brighten or darken a colour (a texture's, or a library material's), `hsvadjust` to shift hue and saturation, `noise3d` and `fractal3d` for procedural patterns (grain, mottling, a two-tone weave), `image` for a texture file. Wire one node's output port into another's input in the graph, or from a script with an expression naming it: `base_color=f"@{cc.name}.out@"`. `usdchunks list tint` and the like find them by task.
- `AMDMaterialXLibrary`: download a ready-made MaterialX material from AMD's GPUOpen library and bind it.
- `mdl_to_mtlx`: give MDL (Omniverse) materials a MaterialX surface so other renderers shade them.
- `bind_material`: bind a material that already exists to more prims.
- `uv_texture`: an image texture in a material; wire its outputs to the surface inputs.
- `uv_transform`: offset, scale, rotate UVs before a texture (tiling).
- `primvar_reader`: read a primvar (UVs, vertex colour) into a material input.
- `uv_checker`: a UV checker material, to inspect UV layout.

## Lights, cameras, rendering

- `light`: any UsdLux light; the `distant_light`, `dome_light`, `rect_light`, `sphere_light`, `disk_light`, `cylinder_light` entries preset the type.
- `camera`: a camera with real lens and sensor presets, aimed at a prim or point.
- `set_camera`: pick which of the stage's cameras to look through.
- `render_settings`: one render's resolution, camera, products and renderer settings.
- `render_product`: one output file: its camera and AOVs.
- `render_var`: one AOV (colour, depth, a primvar) for a render product.
- `render_pass`: a pass that uses a render settings prim, and the passes before it.
- `render`: render images through Hydra, by hand or on every `usdchunks run` (in `commit()`).
- `finish_frame`: finish a rendered image: sky behind it, distance haze, sun shafts, bloom, a grade.
- `frames_to_movie`: an mp4 or mov from rendered frames.
- `frustum_prune`: drop what a camera can't see, so the renderer never loads it.

## Simulation and effects

- `rbd_solver`: rigid bodies falling and colliding (MuJoCo), baked as animation: crates, rocks, debris; with Breakable on it shatters fractured models.
- `fracture`: pre-break a model, or make procedural rocks, for `rbd_solver` to shatter.
- `physics_drive`: make a prim a collider, a spinning part or a conveyor belt for `rbd_solver`.
- `emit`: turn a PointInstancer into a stream over time (when each instance appears, its velocity), for `rbd_solver`.
- `particle_solver`: water, sand, snow or jelly (MPM, Taichi), baked as points over time.
- `surface_flow`: points crawling over a surface under gravity: water runs, rain on glass. `trails` turns the paths into streaks.
- Not covered: cloth, soft bodies, smoke, fire and volumes (fog). Bring in a cache made elsewhere (`reference`, `sublayer`, `value_clips`), author a `UsdVol` prim with `inline_usd`, or use the renderer's own fog; `finish_frame` adds distance haze to a rendered image.

## Rigs and characters

- `pose_articulation`: pose a robot or any jointed asset (drawers, doors), one slider per joint.
- `skel_pose`: hold a few joints of an animated UsdSkel character in a pose, over its animation.

## Change what's already there

- `property_editor`: set attributes on existing prims (`name = value` per line). The general way to change a value no chunk has a param for.
- `apply_schema`: apply a USD API schema (UsdPhysics, UsdLux ...) to prims.
- `set_metadata` / `get_metadata`: write or read prim metadata (kind, custom data ...).
- `get_property`: read an attribute's value as an output to wire on.
- `semantics`: label prims with semantic classes (UsdSemantics: what each thing is, its style or state), for layout, lookups and datasets; optionally rendered as masks.
- `collection`: a named set of prims (`%Name`) that other chunks target in a prim field.
- `mute_prim`: deactivate prims, reversibly (a bypass).
- `prune_prim`: remove prims from the result for good; exports leave them out. Use it to drop a source after copying it.
- `inherit` / `specialize`: make prims share a base prim's opinions; inherit overrides every instance, specialize gives fallbacks each can override.
- `variant` / `set_variant`: add variant sets and variants to prims / pick the active variant.
- `override_chunk_prim`: change another network's chunk params from a chunk of your own (department overrides).

## Layers, departments, stage

- `stage_settings`: units, up axis, frame range, frame rate, default prim.
- `layer`: a new layer for a department (layout, lighting, anim).
- `edit_target`: send the chunks below it into a layer.
- `mute_layer`: mute layers on the stage.
- `stage_expression`: stage variables (USD expression variables) for asset paths and variants.
- `stage_expression_switch`: take one of two branches by a stage variable (only on some shots).

## Network structure

- `merge`: join branches; where they overlap the last input wins.
- `switch`: pass one branch by slot and mute the rest (try alternatives).
- `dot`: a passthrough to fan wires out tidily.
- `view`: cook everything above it while you build (the V key).
- `output`: mark what the network delivers.
- `chunkgroup`: a sub-network you dive into, save as a file and reference elsewhere.
- `wedge`: one network as N seeded variants (`usdchunks sweep` cooks them all): datasets, look development.
- `random_value`: a seeded random number to wire into params.
- `math_ops` / `vector_math_ops`: arithmetic on numbers or vectors between params (`add`, `multiply` ... presets on `math_ops`).
- `script_runner`: run Python with the stage in scope. Only when the user agrees and no chunk does the job: it runs code stored in the file.

## Write files

- `export_usd`: write each layer to its own file, or flatten into one; with `bake_all` plain USD, no network.
- `export_chunkgroup`: the network as one self-contained USD file that rebuilds itself on load.
- `kitti_writer`: rendered frames as a KITTI (and YOLO) training dataset: boxes, masks, depth.

## Ready-made groups (`reference` them)

- `examples/groups/scatter_on_terrain.usda`: instances on a terrain by density and slope (`Scatter_*` params).
- `examples/groups/spiral_stairs.usda`: spiral or straight stairs (`Stairs_*`, `Place_*` params).
