import numpy as np
import pytest
from road import draw_roughness, map_roughness, build_kernel, generate_road, compute_max_width
from config import ROAD_SPECS

@pytest.fixture
def rng():
    return np.random.default_rng(0)

def test_draw_roughness_range(rng):
    roughness_vals = []
    for _ in range(100):
        roughness_vals.append(draw_roughness(rng, ROAD_SPECS["default_alpha"], ROAD_SPECS["default_beta"]))
    maximum = max(roughness_vals)
    assert maximum <= 1

    minimum = min(roughness_vals)
    assert minimum >= 0

    average = sum(roughness_vals) / len(roughness_vals)
    assert abs(average - 0.5) < 0.15