# Edit Instances: fix single instances of a scatter by hand

A scatter puts its instances where its seed says. Edit Instances lets you fix a few of
them by hand: move a rock off a path, turn one, make one bigger, or take one out. The rest
of the scatter stays as it is.

Put it after the scatter and before what uses it, such as a Melt or a render:

```
Scatter Brush ──► Scatter Points ──► Edit Instances ──► Melt, render
```

Set **Scatter** (`prim_path`) to the scatter's PointInstancer, or a prim above it.

## In the viewport

With the chunk selected, press **B** over the viewport and click an instance. It gets a row
in **Edits** and a move handle: drag the handle to move it. Press **B** again to pick
another one. Each picked instance keeps a small cube, and a click on the cube brings its
handle back.

- A click picks the instance under it, also through what a chunk below made of it, such as
  a Melt's mesh.
- A click on bare ground picks nothing, and a second click on a picked instance adds no row.
- **Click On** (`click_on`) only counts clicks on that prim. Usually leave it empty: a big
  mesh named there makes the brush slow.

In usdview the brush and handles are drawn by usd_gizmos (see
[Gizmos](install.md#gizmos-viewport-handles)). Without them the rows still work: type the
values in.

## In its row

| Param | What it does |
| --- | --- |
| Move X, Y, Z | How far the instance is moved, in world units. A drag sets these. |
| Turn | Degrees about the stage's up axis. |
| Size | Times the size the scatter gave it. |
| Remove | Takes the instance out (it goes into `invisibleIds`). |
| At X, Y, Z | Where the scatter put it. This is how the edit finds it again. |

## An edit is kept by place

An edit finds its instance by where it stands, seen from above, within **Find Within**
(`within`). It does not use the instance's number. With a new seed the scatter puts other
instances there, so an edit whose place is now empty does nothing, and the readout says how
many are waiting. Set the seed back and the edit is back. By number, the edit would have
jumped to some other instance.

## What it writes

An `over` on the scatter's PointInstancer: its `positions`, and its `orientations`,
`scales` and `invisibleIds` when a row turns, sizes or removes an instance. It also writes
one Xform per row under `<scatter>_edits/`, for that row's handle to hang off. Two Edit
Instances on one scatter each keep their own rows and handles.

## From a script

Each row is a dict. `at_x`, `at_y` and `at_z` name the instance by where the scatter put
it:

```python
ground = scene.create.grid(prim_path="/World/ground", width1=10.0, height2=10.0)
ball = scene.create.sphere(ground, prim_path="/protos/ball", radius1=0.3)
rocks = scene.create.scatter_points(ball, surface_prim="/World/ground", inst_path="/World/rocks",
                                    prototypes=[{"proto_path": "/protos/ball"}])
edit = scene.create.edit_instances(rocks, prim_path="/World/rocks", edits=[
    {"at_x": -2.65, "at_y": 0.0, "at_z": 0.01, "move_y": 0.5},
    {"at_x": 1.20, "at_y": 0.0, "at_z": -3.40, "remove": True},
])
```
