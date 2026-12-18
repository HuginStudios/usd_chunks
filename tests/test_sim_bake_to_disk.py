"""Write To Disk: a solver's bake kept in a file beside the scene, played where it cannot simulate.

A bake lived only in memory, so a saved scene reopened unsimulated, and where the solver could
not run (no MuJoCo: the browser editor, another machine) it never had its animation at all.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from pxr import Sdf

from usd_chunks import Scene, chunk, sim_bake

import chunks.dynamics.rbd_solver as rbd_mod_file

pytestmark = pytest.mark.skipif(not rbd_mod_file._HAS_MUJOCO, reason="needs mujoco")

_REPO = Path(__file__).resolve().parent.parent


def _drop(scene, *, write_to_disk=True, auto_sim=True):
    ground = scene.create.cube(prim_path="/ground", width=10.0, height=0.2, depth=10.0, name="ground_mesh")
    box = scene.create.cube(ground, prim_path="/box", name="box_mesh")
    lifted = scene.create.transform(box, primpath_location="/box", ty=3.0, name="lift")
    return scene.create.rbd_solver(lifted, prim_path="/box", collision_path="/ground", frame_count=6,
                                   write_to_disk=write_to_disk, auto_sim=auto_sim)


def _animated(scene) -> bool:
    box = scene.get_stage().GetPrimAtPath("/box")
    return any(a.GetNumTimeSamples() > 1 for a in box.GetAttributes())


def _saved(tmp_path, **kwargs) -> tuple[str, str]:
    """A dropped box, simulated and saved: the network's path and its bake file's."""
    network = str(tmp_path / "drop.usda")
    with Scene() as scene:
        rbd = _drop(scene, **kwargs)
        assert _animated(scene)
        scene.save(network)
        bake = sim_bake.disk_file(rbd, str(tmp_path))
    return network, bake


@pytest.fixture
def no_solving(monkeypatch):
    """Call it, and simulating raises from then on: what plays must come from the file."""

    def run(*args, **kwargs):
        raise AssertionError("simulated, but the bake file should have played")

    return lambda: monkeypatch.setattr(sim_bake, "run", run)


def test_saving_writes_the_bake_beside_the_scene(tmp_path) -> None:
    _, bake = _saved(tmp_path)

    assert Path(bake) == tmp_path / sim_bake.DISK_FOLDER / "RBDSolver.usdc"
    layer = Sdf.Layer.OpenAsAnonymous(bake)
    assert layer.customLayerData.get(sim_bake.DISK_KEY), "the key of its inputs is in the file"
    assert len(layer.ListAllTimeSamples()) == 6, "every frame of the bake"
    assert (layer.startTimeCode, layer.endTimeCode) == (1.0, 6.0)


def test_off_writes_nothing(tmp_path) -> None:
    _, bake = _saved(tmp_path, write_to_disk=False)

    assert not os.path.exists(bake)
    assert not (tmp_path / sim_bake.DISK_FOLDER).exists()


def test_run_writes_the_file_at_once(tmp_path) -> None:
    """Pressing Run in a scene with a file writes it when the bake lands, before any save."""
    with Scene.new(path=str(tmp_path / "drop.usda")) as scene:
        rbd = _drop(scene)
        bake = sim_bake.disk_file(rbd)
        assert bake and not os.path.exists(bake), "a bake made inside a cook waits for the save"

        rbd.get_chunk_module().module._run(rbd, None, None)  # the Run button

        assert os.path.isfile(bake)
        assert "written to bakes/" in rbd.get_param("readout").value


def test_a_reopened_scene_plays_the_file_without_simulating(tmp_path, no_solving) -> None:
    network, _ = _saved(tmp_path)
    no_solving()

    with Scene.open(network) as scene:
        rbd = scene.get_chunk("RBDSolver")
        assert _animated(scene), "the bake came back from the file"
        assert rbd.get_param("readout").value.startswith("playing the bake in bakes/")
        assert not rbd.has_state(chunk.ChunkFlags.State.STALE)


def test_changed_inputs_say_the_file_is_out_of_date_and_still_play(tmp_path, no_solving) -> None:
    network, _ = _saved(tmp_path, auto_sim=False)
    no_solving()

    with Scene.open(network) as scene:
        scene.set(scene.get_chunk("lift"), ty=5.0)  # the box starts higher now
        rbd = scene.get_chunk("RBDSolver")
        scene.cook(rbd)

        assert _animated(scene), "the old bake still plays"
        assert "inputs changed" in rbd.get_param("readout").value
        assert rbd.has_state(chunk.ChunkFlags.State.STALE)


def test_a_param_change_is_an_input_change(tmp_path, no_solving) -> None:
    network, _ = _saved(tmp_path, auto_sim=False)
    no_solving()

    with Scene.open(network) as scene:
        rbd = scene.get_chunk("RBDSolver")
        scene.set(rbd, friction=0.9)
        scene.cook(rbd)

        assert "inputs changed" in rbd.get_param("readout").value


def test_without_mujoco_the_file_plays_and_no_file_says_why(tmp_path) -> None:
    """Where mujoco cannot be imported (the browser editor), the chunk still loads: with a bake
    file it plays it, with none it says what to do, rather than failing."""
    for name in ("with", "without"):
        (tmp_path / name).mkdir()
    with_file, _ = _saved(tmp_path / "with")
    without, _ = _saved(tmp_path / "without", write_to_disk=False)

    script = textwrap.dedent("""
        import json, sys
        sys.modules["mujoco"] = None  # import mujoco raises ImportError, as where it has no build
        from usd_chunks import Scene
        out = {}
        for name, path in (("with", sys.argv[1]), ("without", sys.argv[2])):
            with Scene.open(path) as scene:
                box = scene.get_stage().GetPrimAtPath("/box")
                rbd = scene.get_chunk("RBDSolver")
                out[name] = dict(
                    animated=any(a.GetNumTimeSamples() > 1 for a in box.GetAttributes()),
                    readout=rbd.get_param("readout").value if rbd is not None else None,
                )
        print("@@" + json.dumps(out))
    """)
    env = dict(os.environ, USD_CHUNK_DIRS=str(_REPO / "chunks"), USD_CHUNK_AUTO_INSTALL="0",
               PYTHONPATH=os.pathsep.join([str(_REPO), os.environ.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, "-c", script, with_file, without], capture_output=True, text=True,
                          env=env, cwd=str(tmp_path), timeout=300)
    lines = [line for line in done.stdout.splitlines() if line.startswith("@@")]
    assert lines, done.stderr[-3000:]
    out = json.loads(lines[-1][2:])

    assert out["with"]["animated"], out
    assert "playing the bake" in out["with"]["readout"]
    assert "MuJoCo is not installed here" in out["with"]["readout"]
    assert not out["without"]["animated"]
    assert "MuJoCo is not installed here, so this chunk cannot simulate" in out["without"]["readout"]


@pytest.mark.skipif(importlib.util.find_spec("taichi") is None, reason="needs taichi")
def test_the_particle_solver_plays_its_file_too(tmp_path, no_solving) -> None:
    network = str(tmp_path / "pour.usda")
    with Scene() as scene:
        floor = scene.create.cube(prim_path="/floor", width=10.0, height=0.2, depth=10.0, name="floor_mesh")
        tank = scene.create.cube(floor, prim_path="/tank", name="tank_mesh")
        lifted = scene.create.transform(tank, primpath_location="/tank", ty=3.0, name="lift")
        scene.create.particle_solver(lifted, source_prim="/tank", collision_path="/floor", grid_res=24,
                                     frame_count=6, write_to_disk=True)
        scene.save(network)
    no_solving()

    with Scene.open(network) as scene:
        solver = scene.get_chunk("ParticleSolver")
        points = scene.get_stage().GetPrimAtPath("/ParticleSim/Particles").GetAttribute("points")
        assert points.GetNumTimeSamples() == 6, "the bake came back from the file"
        assert solver.get_param("particles_out").value == "/ParticleSim/Particles"
        assert solver.get_param("readout").value.startswith("playing the bake in bakes/")
