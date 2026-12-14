"""`usdchunks run/batch/sweep` overrides: one list row by index, and no silent misses.

`Label.labels.label_values=x` aimed at a param in a list row of a Semantic Labels chunk.
It found the list's template param, which no row reads, set it, and said nothing: the run
went on with the saved labels. A misspelt name printed "Param not found" and cooked anyway.
Either way a pipeline wrote wrong output and exited 0.

A row is now named as Scene.set and `usdchunks show` name it, `Chunk.list.<row>.param`, and
an override that sets nothing stops the run with exit code 1 before anything is written.
`batch` and `sweep` hand their overrides to the same code, so they stop the same way.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdSemantics

from usd_chunks import chunk_batch, cli
from usd_chunks.chunk_script import Scene

REPO = Path(__file__).resolve().parents[1]
LABELS = [{"taxonomy": "class", "label_values": "box"}, {"taxonomy": "style", "label_values": "plain"}]


def _labelled_box(scene, prim="/cube"):
    box = scene.add("mesh", name="Box", mesh_type="cube", prim_path=prim)
    return scene.add("semantics", box, name="Label", primpath_location=prim, labels=LABELS)


@pytest.fixture
def network(tmp_path):
    """A cube with a Semantic Labels chunk on it: two rows, class=box and style=plain."""
    path = tmp_path / "net.usda"
    scene = Scene.new(path=str(path))
    _labelled_box(scene)
    scene.save()
    scene.close()
    return path


def _run(monkeypatch, network, *overrides):
    """`usdchunks run` in this process; the exported stage, or None if nothing was written.

    Each run gets its own copy of the network: in one process the file's layer stays open
    between runs, holding what the last run set (a run is its own process otherwise).
    """
    n = len(list(network.parent.glob("run*.usda")))
    copy, out = network.with_name(f"run{n}.usda"), network.with_name(f"out{n}.usda")
    shutil.copyfile(network, copy)
    monkeypatch.setattr(sys, "argv", ["usdchunks", "run", str(copy), *overrides, "-o", str(out)])
    cli.main()
    return Usd.Stage.Open(str(out)) if out.exists() else None


def _labels(stage, taxonomy, prim="/cube"):
    attr = UsdSemantics.LabelsAPI(stage.GetPrimAtPath(prim), taxonomy).GetLabelsAttr()
    return list(attr.Get() or []) if attr else []


def _fails(monkeypatch, capsys, network, *overrides):
    """Run with overrides that must stop it: what it printed, having checked it wrote nothing."""
    with pytest.raises(SystemExit) as exit_info:
        _run(monkeypatch, network, *overrides)
    assert exit_info.value.code == 1
    assert not list(network.parent.glob("out*.usda")), "a run with an override that set nothing must not write"
    captured = capsys.readouterr()
    return captured.out + captured.err


# ---------------------------------------------------------------------------
# what worked already, and must keep working
# ---------------------------------------------------------------------------


def test_a_plain_param_is_set(monkeypatch, network):
    stage = _run(monkeypatch, network, "Box.prim_path=/moved", "Label.primpath_location=/moved")
    assert stage.GetPrimAtPath("/moved").IsA(UsdGeom.Mesh)
    assert _labels(stage, "class", "/moved") == ["box"]


@pytest.mark.parametrize("spelling", ["Box.cube.width", "Box.width"])
def test_a_param_in_a_group_is_set_by_its_path_or_its_name(monkeypatch, network, spelling):
    stage = _run(monkeypatch, network, f"{spelling}=4")
    xs = [p[0] for p in UsdGeom.Mesh(stage.GetPrimAtPath("/cube")).GetPointsAttr().Get()]
    assert max(xs) - min(xs) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# one row of a list
# ---------------------------------------------------------------------------


def test_one_row_of_a_list_is_set_by_its_index(monkeypatch, network):
    stage = _run(monkeypatch, network, "Label.labels.0.label_values=sphere,ball")
    assert _labels(stage, "class") == ["sphere", "ball"]
    assert _labels(stage, "style") == ["plain"], "the other row keeps its value"

    stage = _run(monkeypatch, network, "Label.labels.1.label_values=fancy")
    assert _labels(stage, "class") == ["box"] and _labels(stage, "style") == ["fancy"]


def test_a_row_past_the_end_grows_the_list_as_scene_set_does(monkeypatch, network):
    stage = _run(monkeypatch, network, "Label.labels.2.taxonomy=state", "Label.labels.2.label_values=new")
    assert _labels(stage, "state") == ["new"]
    assert _labels(stage, "class") == ["box"] and _labels(stage, "style") == ["plain"]


@pytest.mark.parametrize("override", [
    "Label.labels.label_values=sphere",   # the list's path, no row: the reported bug
    "Label.label_values=sphere",          # the template by its own name
    "label_values=sphere",                # and with no chunk
])
def test_a_list_param_without_a_row_stops_the_run_and_says_how_to_name_one(monkeypatch, capsys, network, override):
    printed = _fails(monkeypatch, capsys, network, override)
    assert "Label.labels.0.label_values" in printed, printed


@pytest.fixture
def scatter_network(tmp_path):
    """Scatter Points over a grid, its one prototype row on a cube; a sphere beside it."""
    path = tmp_path / "scatter.usda"
    scene = Scene.new(path=str(path))
    last = scene.add("mesh", name="Ground", mesh_type="grid", prim_path="/ground")
    last = scene.add("mesh", last, name="Rock", mesh_type="cube", prim_path="/protos/rock")
    last = scene.add("mesh", last, name="Bush", mesh_type="sphere", prim_path="/protos/bush")
    scene.add("scatter_points", last, name="Scatter", surface_prim="/ground", inst_path="/scatter",
              prototypes=[{"proto_path": "/protos/rock"}])
    scene.save()
    scene.close()
    return path


def _prototype_points(stage):
    """How many points each of the instancer's prototypes has: a cube's 8, a sphere's more."""
    targets = UsdGeom.PointInstancer(stage.GetPrimAtPath("/scatter")).GetPrototypesRel().GetTargets()
    return [len(UsdGeom.Mesh(stage.GetPrimAtPath(t)).GetPointsAttr().Get()) for t in targets]


def test_scatter_points_prototype_rows(monkeypatch, scatter_network):
    (rock,) = _prototype_points(_run(monkeypatch, scatter_network))
    (bush,) = _prototype_points(_run(monkeypatch, scatter_network, "Scatter.prototypes.0.proto_path=/protos/bush"))
    assert bush > rock, "row 0 now instances the sphere"

    both = _prototype_points(_run(monkeypatch, scatter_network, "Scatter.prototypes.1.proto_path=/protos/bush"))
    assert both == [rock, bush], "a second row, beside the saved one"


def test_scatter_points_prototype_list_without_a_row_stops_the_run(monkeypatch, capsys, scatter_network):
    printed = _fails(monkeypatch, capsys, scatter_network, "Scatter.prototypes.proto_path=/protos/bush")
    assert "Scatter.prototypes.0.proto_path" in printed, printed


# ---------------------------------------------------------------------------
# an override that sets nothing stops the run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("override, named", [
    ("Label.label_valuez=x", ["'label_valuez'", "'Label'"]),
    ("Label.labels.0.label_valuez=x", ["'labels.0.label_valuez'", "'Label'"]),
    ("Labl.labels.0.label_values=x", ["'Labl'"]),
    ("no_such_param=1", ["'no_such_param'"]),
    ("Box.cube.width=wide", ["'Box.cube.width'", "'wide'"]),
])
def test_an_override_that_sets_nothing_stops_the_run(monkeypatch, capsys, network, override, named):
    printed = _fails(monkeypatch, capsys, network, override)
    for word in named:
        assert word in printed, printed


def test_every_bad_override_is_reported_not_just_the_first(monkeypatch, capsys, network):
    printed = _fails(monkeypatch, capsys, network, "Label.nope=1", "Box.width=4", "Box.nope2=1")
    assert "'nope'" in printed and "'nope2'" in printed, printed


# ---------------------------------------------------------------------------
# batch and sweep stop the same way
# ---------------------------------------------------------------------------


def _cli(*args, cwd=REPO):
    return subprocess.run([sys.executable, "-m", "usd_chunks.cli", *args], capture_output=True, text=True, cwd=str(cwd))


@pytest.fixture
def batch_network(tmp_path):
    """A Reference whose file path is a glob over two assets, labelled by Semantic Labels."""
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in ("a", "b"):
        asset = Usd.Stage.CreateNew(str(assets / f"{name}.usda"))
        asset.SetDefaultPrim(UsdGeom.Cube.Define(asset, "/root").GetPrim())
        asset.GetRootLayer().Save()

    path = tmp_path / "net.usda"
    scene = Scene.new(path=str(path))
    ref = scene.add("reference", name="Reference", primpath_location="/Asset")
    scene.add("semantics", ref, name="Label", primpath_location="/Asset", labels=LABELS)
    scene.save()
    scene.close()
    # The glob goes straight into the file: the param only takes a path that exists.
    saved = Usd.Stage.Open(str(path))
    prim = next(p for p in saved.Traverse() if p.GetName() == "Reference")
    prim.CreateAttribute("inputs:file_path", Sdf.ValueTypeNames.String).Set("./assets/*.usda")
    saved.GetRootLayer().Save()
    return path


def test_batch_sets_a_list_row_in_every_run(batch_network, tmp_path):
    result = _cli("batch", str(batch_network), "Label.labels.0.label_values=sphere", "-o", "out/*.usda")
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("a", "b"):
        assert _labels(Usd.Stage.Open(str(tmp_path / "out" / f"{name}.usda")), "class", "/Asset") == ["sphere"]


@pytest.mark.parametrize("override", ["Label.label_valuez=x", "Label.labels.label_values=sphere"])
def test_batch_stops_on_an_override_that_sets_nothing(batch_network, tmp_path, override):
    result = _cli("batch", str(batch_network), override, "-o", "out/*.usda")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Label" in result.stdout and "label_value" in result.stdout, result.stdout
    assert not list((tmp_path / "out").glob("*.usda")), "no run wrote a result"


@pytest.mark.parametrize("override", ["Label.labels.0.label_values=./assets/*.usda", "Label.label_values=./assets/*.usda"])
def test_batch_refuses_a_glob_for_a_list_param(batch_network, override):
    """A glob is planned off the stage, by attribute; a list keeps a column in one array."""
    stage = Usd.Stage.Open(str(batch_network))
    with pytest.raises(chunk_batch.BatchError, match="inside a list param"):
        chunk_batch.apply_overrides(stage, [override])


@pytest.fixture
def sweep_network(tmp_path):
    """A Wedge beside the labelled cube: what `sweep` needs to run."""
    path = tmp_path / "net.usda"
    scene = Scene.new(path=str(path))
    scene.add("wedge", name="Wedge", seed=1, count=2, ranges="height 1 9")
    _labelled_box(scene)
    scene.save()
    scene.close()
    return path


@pytest.mark.parametrize("mode", [[], ["--per-variant"]])
def test_sweep_sets_a_list_row_in_every_variant(sweep_network, tmp_path, mode):
    out = tmp_path / "data"
    result = _cli("sweep", str(sweep_network), "--out", str(out), "--only", "1", *mode,
                  "Label.labels.0.label_values=sphere")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _labels(Usd.Stage.Open(str(out / "variant_00001" / "variant.usda")), "class") == ["sphere"]


@pytest.mark.parametrize("mode", [[], ["--per-variant"]])
def test_sweep_stops_on_an_override_that_sets_nothing(sweep_network, tmp_path, mode):
    out = tmp_path / "data"
    result = _cli("sweep", str(sweep_network), "--out", str(out), "--only", "1", *mode, "Label.label_valuez=x")
    assert result.returncode == 1, result.stdout + result.stderr
    printed = result.stdout + result.stderr
    assert "'label_valuez'" in printed and "'Label'" in printed, printed
    assert not (out / "variant_00001" / "variant.usda").exists()
