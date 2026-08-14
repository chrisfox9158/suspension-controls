import numpy as np
from config import ROAD_SPECS

def draw_roughness(rng, alpha, beta):
    roughness = rng.beta(alpha, beta)
    return roughness

def map_roughness(roughness, min_width, max_width):
    sigma = (max_width - roughness * (max_width - min_width))
    return sigma

def build_kernel(sigma):
    radius = round(3 * sigma)
    x_vals = range(-radius, radius + 1)

    weights = [np.exp(-(x ** 2) / (2 * (sigma ** 2))) for x in x_vals]
    norm_weights = [w / sum(weights) for w in weights]
    return norm_weights

def gaussian_road(rng, sigma, steps, amplitude_scale):
    noise = rng.normal(size=steps)
    kernel = build_kernel(sigma)
    padded = np.pad(noise, round(3 * sigma), mode="reflect")
    smoothed = np.convolve(padded, kernel, mode="valid")

    sum_sq = sum(i ** 2 for i in kernel)
    smoothed = smoothed / np.sqrt(sum_sq)
    return smoothed * amplitude_scale

def compute_max_width(steps, max_radius_fraction):
    scaled_radius = max_radius_fraction * steps
    max_width = scaled_radius / 3
    return max_width

def generate_road(seed, steps, roughness=None):
    rng = np.random.default_rng(seed)
    if roughness is None:
        roughness = draw_roughness(rng, ROAD_SPECS["default_alpha"], ROAD_SPECS["default_beta"])

    max_width = compute_max_width(steps + 1, ROAD_SPECS["max_radius_fraction"])
    sigma = map_roughness(roughness, ROAD_SPECS["min_width"], max_width)
    x_r = gaussian_road(rng, sigma, steps + 1, ROAD_SPECS["amplitude_scale"])
    return x_r, roughness