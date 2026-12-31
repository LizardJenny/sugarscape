import numpy as np
from opensimplex import OpenSimplex

def torus_noise(gen, x, y, period, frequency=1.0, offset=0.0):

    radius = frequency * period / (2 * np.pi)
    angle_x = 2 * np.pi * x / period
    angle_y = 2 * np.pi * y / period
    return np.vectorize(gen.noise4)(
        radius * np.cos(angle_x) + offset,
        radius * np.sin(angle_x) + offset,
        radius * np.cos(angle_y) + offset,
        radius * np.sin(angle_y) + offset,
    )

def scale_01(a):
    return (a - a.min()) / (a.max() - a.min())

def generate_base_terrain(size=50, seed=42, octaves=6, max_val = 4):
    gen = OpenSimplex(seed=seed)
    warp_gen = OpenSimplex(seed=seed + 100)

    period = 3.0
    coords = np.linspace(0, period, size, endpoint=False, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(coords, coords)

    wx = grid_x + torus_noise(warp_gen, grid_x, grid_y, period, 0.8) * 0.35
    wy = grid_y + torus_noise(warp_gen, grid_x, grid_y, period, 0.8, offset=5.2) * 0.35

    elevation = np.zeros((size, size), dtype=np.float64)
    amplitude = 1.0
    frequency = 1.0
    weight = 1.0

    for i in range(octaves):

        n = torus_noise(gen, wx, wy, period, frequency, offset=i * 17.3)

        fbm = n * 0.5 + 0.5

        ridge = 1.0 - np.abs(n)
        ridge = (ridge ** 2) * weight
        weight = np.clip(ridge * 1.8, 0.0, 1.0)

        elevation += (0.45 * fbm + 0.55 * ridge) * amplitude

        frequency *= 2.05
        amplitude *= 0.5

    elevation = (elevation - elevation.min()) / (elevation.max() - elevation.min())
    elevation = np.power(elevation, 1.75)

    levels = np.ceil(elevation * ((max_val + 1) / elevation.max())) - 1
    return np.clip(levels, 0, max_val)

def generate_water(sugar, spice, seed, coverage, fertility_pull):
    size = sugar.shape[0]
    period = 3.0
    coords = np.linspace(0, period, size, endpoint = False)
    grid_x, grid_y = np.meshgrid(coords, coords)

    noise = torus_noise(OpenSimplex(seed = seed), grid_x, grid_y, period, 2.5)

    dist_from_zero = np.abs(noise)
    dist_from_zero = scale_01(dist_from_zero)
    rivers = 1 - dist_from_zero

    fertility = sugar + spice
    for _ in range(3):
        fertility = (
            fertility
            + np.roll(fertility, 1, axis = 0) + np.roll(fertility, -1, axis = 0)
            + np.roll(fertility, 1, axis = 1) + np.roll(fertility, -1, axis = 1)
        ) / 5

    fertility = scale_01(fertility)

    score = rivers + fertility_pull * fertility
    cutoff = np.quantile(score, 1 - coverage)

    return (score > cutoff).astype(float)
