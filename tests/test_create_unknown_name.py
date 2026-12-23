"""scene.create.<name> for a name it doesn't have says why, not "is USD_CHUNK_DIRS set?".

Every chunk was found, yet the error sent the user to check USD_CHUNK_DIRS. A typo now gets
the names close to it; a MaterialX shader asked for in a USD with no MaterialX node
definitions (pip's usd-core) gets that reason: examples/scripts/configurator.py stopped at
`scene.create.standard_surface` with only the USD_CHUNK_DIRS hint.
"""
from __future__ import annotations

import pytest

from usd_chunks import Scene, shader_defs


def test_a_typo_names_the_chunk_it_is_close_to() -> None:
    with Scene.new() as scene, pytest.raises(AttributeError) as err:
        scene.create.subdivde  # noqa: B018 -- the lookup is the test
    assert "Close: subdivide" in str(err.value)
    assert "USD_CHUNK_DIRS" not in str(err.value)


def test_a_materialx_shader_without_materialx_says_so() -> None:
    if next(shader_defs.iter_shader_defs("mtlx"), None) is not None:
        pytest.skip("this USD has MaterialX node definitions, so standard_surface exists")
    with Scene.new() as scene, pytest.raises(AttributeError) as err:
        scene.create.standard_surface  # noqa: B018
    assert "no MaterialX node definitions" in str(err.value)
