"""Same synthetic profile, different nuisance seeds and nuisance levels (3D)."""
import sys
import numpy as np
from PIL import Image
from rich_render import render

z = dict(E=0.4, A=-0.5, ES=0.2, O=0.6, extremity=0.2, acquiescence=0)
rows = []
for nz in (0.1, 0.5, 0.95):
    rows.append(np.hstack([np.pad(render(z, s, "3d", nuisance=nz), ((3, 3), (3, 3), (0, 0)), constant_values=1) for s in range(5)]))
for mapping in ("congruent", "anti"):
    rows.append(np.hstack([np.pad(render(dict(E=0.6, A=0.8, ES=0.7, O=0.3, extremity=0, acquiescence=0), s, m, nuisance=0.4, mapping=mapping), ((3, 3), (3, 3), (0, 0)), constant_values=1)
                           for s, m in zip(range(5), ("3d", "3d", "2.5d", "2.5d", "2d"))]))
g = np.vstack(rows)
Image.fromarray((g * 255).astype(np.uint8)).resize((g.shape[1] * 2, g.shape[0] * 2), Image.LANCZOS).save(sys.argv[1])
