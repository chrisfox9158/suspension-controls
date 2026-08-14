import numpy as np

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

