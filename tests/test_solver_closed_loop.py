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


def _network(tmp_path, reacts: bool, by_hook: bool = False, stepped: list | None = None):
    """URDF Import -> Pose Articulation -> controller -> RBD Solver; the controller's reads.
    by_hook: the controller says it reacts with a reacts_to_solver(node) hook, not its config.
    stepped: gets chunk.stepped(node) at each of its frames."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(URDF, encoding="utf-8")
    seen: list[tuple[float, float | None]] = []
    switched = []

    def execute(node):
        stage = node.get_stage()
        frame = chunk.cooking_frame(node)
        if frame is None:
            seen.append((None, None))
            return
        if stepped is not None:
            stepped.append(chunk.stepped(node))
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
    control = scene.create.inline_usd(pose, name="Control", code="#usda 1.0\n")
    if by_hook:
        stub = register_stub_module(execute=execute, reacts_to_solver=lambda node: reacts)
    else:
        stub = register_stub_module(execute=execute)
    # A config of its own: a module's config is shared by every chunk of it.
    control._config = attrs.evolve(control.get_config(), module=stub.module_name,
                                   reacts_to_solver=reacts and not by_hook)
    solver = scene.create.rbd_solver(control, prim_path="/World/robot", frame_count=COUNT, start_frame=FIRST)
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
