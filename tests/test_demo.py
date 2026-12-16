"""The trained model keeps a HalfCheetah running while its hind legs grow, and the frozen starting controller does not."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import grow_legs as G  # noqa: E402


def test_rewritten_controller_survives_growing_legs():
    size = G.ramp(60, 140, 1.0, 3.0)
    rewritten, frozen = (G.simulate(size, c, 10.0) for c in (G.written, lambda _: G.written(60)))
    assert rewritten["fell"] is None and rewritten["last_3s"] > 10
    assert frozen["last_3s"] < 1
