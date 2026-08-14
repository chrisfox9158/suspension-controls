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
    assert len(x) == steps + 1

@pytest.mark.parametrize("steps", [5000, 10000, 25000])
def test_amplitude_across_steps(steps):
    max_width = compute_max_width(steps, ROAD_SPECS["max_radius_fraction"])
    sigma = map_roughness(0.2, ROAD_SPECS["min_width"], max_width)
    radius = round(3 * sigma)

    ratios_f = []
    ratios_l = []
    for seed in range(5):
        x, r = generate_road(seed=seed, steps=steps, roughness=0.2)
        first = x[:radius * 3]
        last = x[-radius * 3:]
        mid = x[len(x) // 2 - radius * 3 // 2 : len(x) // 2 + radius * 3 // 2]
        ratios_f.append(np.std(first) / np.std(mid))
        ratios_l.append(np.std(last) / np.std(mid))

    assert np.mean(ratios_f) == pytest.approx(1, rel=1.0)
    assert np.mean(ratios_l) == pytest.approx(1, rel=1.0)

def test_amplitude_across_roughness():
    x_low, _ = generate_road(seed=0, steps=5000, roughness=0.02)
    x_high, _ = generate_road(seed=0, steps=5000, roughness=0.98)

    std_low = np.std(x_low)
    std_high = np.std(x_high)

    assert std_high / std_low == pytest.approx(1, rel=1.0)