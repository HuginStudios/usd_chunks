"""Scatter Points shows Proxy Share while there is a proxy, and hides it when Proxy is Off.

The Proxy menu's callback looked the group up as "Viewport Proxy", its label; the group's
name is "ViewportProxy", so it found nothing and Proxy Share stayed hidden with the proxy
on. A script that set both was told "does not use 'proxy_share'" though it did.
"""
from __future__ import annotations

import logging

import pytest

from usd_chunks import Scene, chunk_scene


@pytest.mark.parametrize("mode", ["Bounds", "Full"])
def test_proxy_share_shows_with_a_proxy(mode, caplog) -> None:
    with Scene.new() as scene, caplog.at_level(logging.WARNING, logger="usd_chunks.chunk_scene"):
        scatter = scene.create.scatter_points(proxy_mode=mode, proxy_share=1.0)
        share = scatter.get_param("proxy_share")
        assert not chunk_scene._is_hidden(share)
        assert "does not use 'proxy_share'" not in caplog.text
        scene.set(scatter, proxy_mode="Off")
        assert chunk_scene._is_hidden(share)
