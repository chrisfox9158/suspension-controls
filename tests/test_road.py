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

def test_map_roughness_extremes():
    min_width, max_width = 0.1, 20
    assert map_roughness(0, min_width, max_width) == pytest.approx(max_width)
    assert map_roughness(1, min_width, max_width) == pytest.approx(min_width)

@pytest.mark.parametrize("sigma", [0.5, 2, 8])
def test_build_kernel_sum(sigma):
    assert sum(build_kernel(sigma)) == pytest.approx(1)

def test_generate_road_reproducible():
    x1, r1 = generate_road(seed=7, steps=250, roughness=0.5)
    x2, r2 = generate_road(seed=7, steps=250, roughness=0.5)
    assert np.array_equal(x1, x2)
    assert r1 == r2

@pytest.mark.parametrize("steps", [100, 250, 1000, 5000])
def test_generate_road_length(steps):
    x, r = generate_road(seed=0, steps=steps, roughness=0.5)
    assert len(x) == steps