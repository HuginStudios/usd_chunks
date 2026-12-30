# Box model a shape

Part of the `usd-chunks-build-network` skill.

You can model. When no chunk, file or store chunk makes the object (a stool, a bottle, a
banana), box-model it with `edit_mesh`: a cube, then steps as in Blender's edit mode, one
row each. Name faces with `select_elements` first and pick them by name; every Extrude
names its new top `extruded`, so the next step picks that and keeps going.

```python
box = scene.create.cube(prim_path="/World/stool")
top = scene.create.select_elements(box, prim_path="/World/stool", group="top",
                                   method="Facing", dx=0.0, dy=1.0, dz=0.0)
stool = scene.create.edit_mesh(top, prim_path="/World/stool", steps=[
    {"op": "Extrude", "pick": "top", "distance": 0.3, "end_scale": 0.6},       # E, then S
    {"op": "Extrude", "pick": "extruded", "distance": 0.5, "end_scale": 1.6},
    {"op": "Move", "pick": "extruded", "ty": 0.1, "sx": 1.2},                 # G / S / R
    {"op": "Loop Cut", "pick": "edges 0/1", "cuts": 2},
])
smooth = scene.create.subdivide(stool, prim_path="/World/stool", levels=2, smooth=True)
```

- **Ops:** `Move` (`tx`..`tz`, `rx`..`rz`, `sx`..`sz`, `soft`), `Extrude` (`direction`
  Normal/X/Y/Z/Free, `distance`, `inset`, `end_scale`), `Delete`, `Loop Cut` (`cuts`,
  `position`), `Knife` (`line`: `x y z; x y z`). `pick` takes a group name, `faces 0-3`,
  `points 3 7`, `edges 3/7`, `*`, or `^name` to take away.
- **Through MCP:** `set_params(chunk="EditMesh", params={"steps": [...]})` replaces every
  row; `{"steps.2.distance": 0.8}` changes one.
- **A long model is one node, not a chain of them:** when a batch looks right,
  `press_button("EditMesh", "apply")` puts it into the mesh the node holds; then `set_params` the
  next batch on the same node. Numbers read from the mesh now (`points 3 7`) are then safe: nothing
  above them runs again. The mesh above is frozen from the first Apply, so size it first.
- **A short recipe whose size may change** (the stool) keeps its steps: don't press Apply, and
  pick by group name.
- **Check each few steps:** the chunk's `readout` names any step skipped (a group that isn't
  there) or that picked nothing; then look at the shape (`get_viewport_image`, `inspect_prims`).
- `sdf_sculpt` is the other way in: soft forms fused from spheres, capsules and boxes.
  `docs/modelling.md` has both in full, and the other modelling chunks (`loft`, `sweep`,
  `revolve`, `profile_solid`).
