"""A chunk above a solver reacting to it frame by frame (key_bake.stepper, reacts_to_solver).

The controller reads the joint's simulated angle at the frame before the one it cooks. It
asks for 30 degrees, and once it reads that the arm is past 25, for 70. Closed loop, the arm
ends near 70; open loop, the controller never cooks at a frame, and the arm stays at rest.

With no frame (the sliders' cook a solver measures its drive targets from) the controller
authors nothing: the rest is Pose Articulation's, whose targets go with its links' pose.
"""
from __future__ import annotations

import importlib.util

import attrs
import pytest
from pxr import Usd, UsdGeom

from usd_chunks import Scene, chunk, chunk_utils, cook_cache, key_bake

from chunk_stubs import register_stub_module

#: The solve these tests check (the arm reaching its targets) is MuJoCo's.
needs_mujoco = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="mujoco not installed")

URDF = """<robot name="arm">
  <link name="base"><inertial><mass value="2"/></inertial>
    <collision><geometry><box size="0.2 0.2 0.1"/></geometry></collision></link>
  <link name="upper"><inertial><mass value="1"/></inertial>
    <collision><origin xyz="0 0 0.2"/><geometry><box size="0.05 0.05 0.4"/></geometry></collision></link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><origin xyz="0 0 0.15"/>
    <axis xyz="0 1 0"/><limit lower="-1.6" upper="1.6" effort="50" velocity="5"/>
  </joint>
</robot>
"""
JOINT = "/World/robot/upper/joint_shoulder"
FIRST, COUNT = 1, 60
GO, PAST, THEN = 30.0, 25.0, 70.0


def _turned(stage, frame) -> float:
    """The upper link's turn about the joint's axis, relative to the base: the base is free,
    so the whole arm moves too."""
    def world(path):
        return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode(frame))
    m = world("/World/robot/upper") * world("/World/robot/base").GetInverse()
    return m.ExtractRotation().Decompose((1, 0, 0), (0, 1, 0), (0, 0, 1))[1]


def _network(tmp_path, reacts: bool, by_hook: bool = False, stepped: list | None = None,
             watch=None, drive: bool = True, above=None, **solver_params):
    """URDF Import -> Pose Articulation -> controller -> RBD Solver; the controller's reads.
    by_hook: the controller says it reacts with a reacts_to_solver(node) hook, not its config.
    stepped: gets chunk.stepped(node) at each of its frames.
    watch: called with (node, frame) at each of its frames.
    drive: False, the controller authors no target: the keys above drive the arm.
    above: (scene, pose) -> the chunk the controller is wired below, for chunks between it and
    Pose Articulation. solver_params: more of the RBD Solver's params."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(URDF, encoding="utf-8")
    seen: list[tuple[float, float | None]] = []
    switched = []

    def execute(node):
        stage = node.get_stage()
        frame = chunk.cooking_frame(node)
        if not drive:
            # Reads the target the keys above set: a frame that changes it cooks this chunk.
            stage.GetPrimAtPath(JOINT).GetAttribute("drive:angular:physics:targetPosition").Get()
        if frame is None:
            seen.append((None, None))
            return
        if stepped is not None:
            stepped.append(chunk.stepped(node))
        if watch is not None:
            watch(node, frame)
        if not drive:
            seen.append((frame, None))
            return
        joint = stage.GetPrimAtPath(JOINT)
        state = chunk.solver_stage(node).GetPrimAtPath(JOINT).GetAttribute("state:angular:physics:position")
        was = state.Get(Usd.TimeCode(frame - 1)) if state and frame > FIRST else None
        seen.append((frame, was))
        if was is not None and was > PAST and not switched:
            switched.append(frame)
        with Usd.EditContext(stage, chunk_utils.edit_target(stage, node.get_edit_context())):
            joint.GetAttribute("drive:angular:physics:targetPosition").Set(THEN if switched else GO)

    scene = Scene.new()
    # URDF is Z-up; Y-up, gravity runs along the shoulder's axis and nothing needs a motor.
    UsdGeom.SetStageUpAxis(scene.get_stage(), UsdGeom.Tokens.z)
    robot = scene.create.urdf_import(primpath_location="/World/robot", file_path=str(urdf))
    pose = scene.create.pose_articulation(robot, prim_path="/World/robot", max_force=50.0)
    control = scene.create.inline_usd(above(scene, pose) if above else pose, name="Control", code="#usda 1.0\n")
    if by_hook:
        stub = register_stub_module(execute=execute, reacts_to_solver=lambda node: reacts)
    else:
        stub = register_stub_module(execute=execute)
    # A config of its own: a module's config is shared by every chunk of it.
    control._config = attrs.evolve(control.get_config(), module=stub.module_name,
                                   reacts_to_solver=reacts and not by_hook)
    solver = scene.create.rbd_solver(control, prim_path="/World/robot", frame_count=COUNT, start_frame=FIRST,
                                     **solver_params)
    return scene, solver, seen


@needs_mujoco
def test_a_reacting_chunk_drives_the_next_step(tmp_path) -> None:
    scene, solver, seen = _network(tmp_path, reacts=True)
    with scene:
        scene.set_output(solver)
        stage = scene.get_stage()

        stepped = [(f, was) for f, was in seen if f is not None and FIRST < f <= FIRST + COUNT - 1]
        assert [f for f, _ in stepped] == [float(f) for f in range(FIRST + 1, FIRST + COUNT)], \
            "cooked once a frame, in order, after its first"
        # What it read is the solver's own result at the frame before: the bake, as written.
        for f, was in stepped:
            assert was is not None, f"frame {f}: no simulated angle to read"
            assert was == pytest.approx(_turned(stage, f - 1), abs=0.5), f"frame {f}"
        assert _turned(stage, FIRST + COUNT - 1) == pytest.approx(THEN, abs=10.0), \
            "it went on to the second target once it read the first was reached"


def test_without_reacting_it_plays_blind(tmp_path) -> None:
    scene, solver, seen = _network(tmp_path, reacts=False)
    with scene:
        scene.set_output(solver)
        assert all(f is None for f, _ in seen), "never cooked at a frame"
        assert _turned(scene.get_stage(), FIRST + COUNT - 1) == pytest.approx(0.0, abs=1.0)


@needs_mujoco
def test_a_hook_can_say_a_chunk_reacts(tmp_path) -> None:
    """reacts_to_solver(node) in the module, for a chunk that reacts only with some params set."""
    stepped: list[bool] = []
    scene, solver, seen = _network(tmp_path, reacts=True, by_hook=True, stepped=stepped)
    with scene:
        scene.set_output(solver)
        assert _turned(scene.get_stage(), FIRST + COUNT - 1) == pytest.approx(THEN, abs=10.0)
        assert stepped and all(stepped), "chunk.stepped is true at each frame a solver steps"


def test_sampled_for_an_export_it_is_not_stepped(tmp_path) -> None:
    """A range sampled with no solver stepping: cooking_frame is the frame, but stepped is False, so a
    reacting chunk knows there is no simulation to read."""
    stepped: list[bool] = []
    scene, solver, seen = _network(tmp_path, reacts=False, stepped=stepped)
    with scene:
        pose = next(c for c in scene.get_chunks() if c.get_param("max_force") is not None)
        # Keyed to change: an export cooks what a frame's keys change (and nothing for a key that holds).
        chunk.set_key(pose.get_param("max_force"), FIRST, 50.0)
        chunk.set_key(pose.get_param("max_force"), FIRST + COUNT - 1, 80.0)
        scene.get_stage().SetStartTimeCode(FIRST)
        scene.get_stage().SetEndTimeCode(FIRST + 4)
        scene.set_output(solver)
        stepped.clear()
        scene.export(str(tmp_path / "out.usda"))
        assert stepped, "the export cooked it at each frame"
        assert not any(stepped)


@needs_mujoco
def test_a_stepping_solve_is_not_read_back_from_the_cook_cache(tmp_path, monkeypatch) -> None:
    """Its result is the loop's, not its inputs' alone: a bake cached from the same inputs (solved open loop,
    in an earlier session) must not stand in for it, so a stepping solver never asks the cook cache. (Its
    first cook, made before it is wired below the controller, does not step and may ask.)"""
    asked = []
    lookup = cook_cache.lookup

    def watched(c):
        if c.name == "RBDSolver" and key_bake.steps(c):
            asked.append(c.name)
        return lookup(c)

    monkeypatch.setattr(cook_cache, "lookup", watched)
    scene, solver, seen = _network(tmp_path, reacts=True)
    with scene:
        scene.set_output(solver)
        assert key_bake.steps(solver)
        assert not asked, "asked the cook cache for a bake that steps"
        assert _turned(scene.get_stage(), FIRST + COUNT - 1) == pytest.approx(THEN, abs=10.0)


@needs_mujoco
def test_it_reads_each_frame_in_a_scene_made_after_another(tmp_path) -> None:
    """The solver's layer is the weakest chunk layer until its bake lands (sim_bake.promote), and
    Pose Articulation authors the joint state's default over it: while stepping, the frames it
    writes must already win. A scene made after another had shown only the default."""
    blind, solver, _ = _network(tmp_path / "blind", reacts=False)
    with blind:
        blind.set_output(solver)
    scene, solver, seen = _network(tmp_path / "loop", reacts=True)
    with scene:
        scene.set_output(solver)
        assert _turned(scene.get_stage(), FIRST + COUNT - 1) == pytest.approx(THEN, abs=10.0)


@needs_mujoco
def test_a_keyed_chunk_above_is_divided_out_at_each_frame(tmp_path) -> None:
    """Stepped, a keyed chunk above holds one frame's value at a time, and after the solve the
    frame the host is on. The bake divides out what was above each body as each frame was stepped,
    so at the current frame the arm shows what was simulated, not the keyed pose a second time
    (a keyed jaw drawn away from its hand). It had divided out the last stepped frame's pose."""
    mid = FIRST + COUNT // 2
    scene, solver, seen = _network(tmp_path, reacts=True)
    with scene:
        scene.get_current_frame = lambda: mid
        pose = next(c for c in scene.get_chunks() if c.get_param("max_force") is not None)
        chunk.set_key(pose.get_param("upper"), FIRST, 0.0)
        chunk.set_key(pose.get_param("upper"), FIRST + COUNT - 1, 40.0)
        scene.set_output(solver)
        # What the controller read while stepping: the simulated angle at the frame before.
        read = {f - 1: was for f, was in seen if f is not None and was is not None}
        assert _turned(scene.get_stage(), mid) == pytest.approx(read[mid], abs=0.5)


@needs_mujoco
def test_the_timeline_keeps_its_range_while_stepping(tmp_path) -> None:
    """Each frame written as it is stepped is not a bake of one frame: the stage's range is the
    solve's throughout, not that one frame (the timeline jumped from frame to frame)."""
    ranges = set()

    def watch(node, frame):
        stage = node.get_scene_stage()
        ranges.add((stage.GetStartTimeCode(), stage.GetEndTimeCode()))

    scene, solver, seen = _network(tmp_path, reacts=True, watch=watch)
    with scene:
        scene.set_output(solver)
        assert ranges == {(FIRST, FIRST + COUNT - 1)}


@needs_mujoco
def test_the_joint_state_is_kept_after_the_solve(tmp_path) -> None:
    """The joint's simulated angle stays beside the bodies' transforms once the solve ends, at
    every frame; it was in the solver's layer only for the frame being stepped."""
    scene, solver, seen = _network(tmp_path, reacts=True)
    with scene:
        scene.set_output(solver)
        stage = scene.get_stage()
        state = stage.GetPrimAtPath(JOINT).GetAttribute("state:angular:physics:position")
        for frame in (FIRST, FIRST + COUNT // 2, FIRST + COUNT - 1):
            assert state.Get(Usd.TimeCode(frame)) == pytest.approx(_turned(stage, frame), abs=0.5), f"frame {frame}"


@needs_mujoco
def test_settling_samples_the_range_first(tmp_path) -> None:
    """Settle To Rest does not step: the chunks above, the reacting one too, are sampled over the
    range before the solve, so the arm settles where the keys leave it. It settled at the
    sliders' pose: nothing was sampled until the solve was over."""
    stepped: list[bool] = []
    scene, solver, seen = _network(tmp_path, reacts=True, drive=False, stepped=stepped, settle_to_rest=True)
    with scene:
        pose = next(c for c in scene.get_chunks() if c.get_param("max_force") is not None)
        stepped.clear()
        chunk.set_key(pose.get_param("upper"), FIRST, 0.0)
        chunk.set_key(pose.get_param("upper"), FIRST + COUNT - 1, 40.0)
        scene.set_output(solver)
        assert _turned(scene.get_stage(), FIRST + COUNT - 1) == pytest.approx(40.0, abs=5.0)
        assert stepped and not any(stepped), "sampled, not stepped"
        assert not key_bake.steps(solver)


PLATFORM = """#usda 1.0
over "World" {
    def Cube "platform" {
        double size = 0.4
        double3 xformOp:translate = (0.8, 0, -0.25)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Cube "box" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]) {
        double size = 0.1
        double3 xformOp:translate = (0.8, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""


@needs_mujoco
def test_a_collider_keyed_above_moves_while_stepping(tmp_path) -> None:
    """A box on a platform the arm can't reach, raised by keys on a Transform above the
    controller: the solve reads where the platform is at each frame before it steps, so the box
    rides up on it. Its keys were not sampled yet when the solve read the colliders, and the
    platform stood still."""
    def platform(scene, pose):
        made = scene.create.inline_usd(pose, name="Platform", code=PLATFORM)
        lift = scene.create.transform(made, primpath_location="/World/platform")
        chunk.set_key(lift.get_param("tz"), FIRST, 0.0)
        chunk.set_key(lift.get_param("tz"), FIRST + COUNT - 1, 0.5)
        return lift

    scene, solver, seen = _network(tmp_path, reacts=True, above=platform, collision_path="/World/platform")
    with scene:
        seen.clear()
        solver.get_param("prim_path").value = "/World/robot /World/box"
        scene.set_output(solver)
        stage = scene.get_stage()
        assert key_bake.steps(solver)
        assert [f for f, _ in seen if f is not None and f > FIRST] == [float(f) for f in range(FIRST + 1, FIRST + COUNT)], \
            "the controller cooked once a frame: not while the platform's keys were sampled"
        box = UsdGeom.Xformable(stage.GetPrimAtPath("/World/box"))
        z = box.ComputeLocalToWorldTransform(Usd.TimeCode(FIRST + COUNT - 1)).ExtractTranslation()[2]
        assert z > 0.3, f"the box ended at z {z:.3f}: the platform did not rise"
