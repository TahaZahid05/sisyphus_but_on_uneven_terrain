import numpy as np
from PIL import Image

H, W = 256, 256
heightmap = np.zeros((H, W), dtype=np.float32)

# --- USER TUNABLES ---
path_width = 20
center_y = H // 2

FLAT_FRAC = 0.30        # fraction of width that's perfectly flat (0.3 = first 30%)
num_slices = 40         # how many x-slices we divide the map into
base_bumps_per_slice = 1  # minimum bumps per non-flat slice
extra_bumps_scale = 4.0  # how many more bumps near the end (higher -> denser end)
start_bump = 0.00       # amplitude at start (zero = completely flat)
end_bump = 0.40         # amplitude at the far end (in same units as mujo height)
start_radius = 2
end_radius = 15

# IMPORTANT: must match the "height" scale in your XML hfield asset: size="40 40 3 0.1" -> height_scale = 3.0
height_scale = 3.0

Y, X = np.ogrid[:H, :W]
slice_width = int(np.ceil(W / num_slices))
flat_slices = int(np.floor(FLAT_FRAC * num_slices))

rng = np.random.default_rng()

for s in range(num_slices):
    x0 = s * slice_width
    x1 = min((s + 1) * slice_width, W)

    # progress along the non-flat portion (0..1)
    if s < flat_slices:
        progress = 0.0
        do_bumps = False
    else:
        do_bumps = True
        progress = (s - flat_slices) / max(1, (num_slices - 1 - flat_slices))

    if not do_bumps:
        continue  # leave slice flat (zeros)

    # smooth curve so early non-flat slices remain gentle
    p_smooth = progress ** 1.6

    # interpolated parameters
    bump_amp = start_bump + p_smooth * (end_bump - start_bump)
    bump_rad = int(round(start_radius + p_smooth * (end_radius - start_radius)))

    # determine how many bumps to place in this slice
    # base_bumps_per_slice ensures at least some bumps; extra part scales towards the end
    num_bumps = base_bumps_per_slice + int(progress * extra_bumps_scale * base_bumps_per_slice)
    # small random jitter so density isn't perfectly regular
    num_bumps += rng.integers(0, 3)

    for _ in range(num_bumps):
        if x1 - x0 <= 1:
            continue  # slice too narrow, skip

        cx = rng.integers(x0, x1)

        cy = center_y + rng.integers(-path_width // 2, path_width // 2 + 1)

        # random sign and slight amplitude jitter
        h = bump_amp * (1.0 + rng.uniform(-0.25, 0.25)) * rng.choice([-1.0, 1.0])

        # build bump mask and additive shape (cosine-squared)
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        mask = dist <= bump_rad
        if bump_rad > 0:
            heightmap[mask] += h * np.cos((dist[mask] / (bump_rad + 1e-9)) * (np.pi / 2)) ** 2

# clamp numerical extremes so we never exceed height_scale (safety)
max_allowed = height_scale * 0.9
heightmap = np.clip(heightmap, -max_allowed, max_allowed)

# --- Map height values to image bytes WITHOUT shifting baseline ---
# MuJoCo expects the image grayscale mapped to heights via your hfield "size" third value.
# We will map zero height -> 127 (mid-gray). Full positive height_scale -> ~254, full negative -> ~0.
img = np.empty((H, W), dtype=np.uint8)
img_float = 127.0 + (heightmap / height_scale) * 127.0
img_float = np.clip(img_float, 0.0, 255.0)
img[:] = img_float.astype(np.uint8)

Image.fromarray(img).save("assets/terrain.png")
