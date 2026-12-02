import numpy as np
from skimage import measure

# --- primitive SDF helpers (units: mm) ---

def ellipsoid(p, c, r):
    d = (p - c) / r
    return (np.sqrt((d * d).sum(-1)) - 1.0) * r.min()

def sphere(p, c, rad):
    return np.linalg.norm(p - c, axis=-1) - rad

def capsule(p, a, b, rad):
    pa = p - a
    ba = b - a
    h = np.clip((pa * ba).sum(-1) / (ba * ba).sum(), 0.0, 1.0)
    return np.linalg.norm(pa - ba * h[..., None], axis=-1) - rad

def union(*sdfs):
    out = sdfs[0]
    for s in sdfs[1:]:
        out = np.minimum(out, s)
    return out

# --- model ---
# z up, y forward (character faces +y), x right. Flat base at z=0.

def sdf(x, y, z):
    p = np.stack([x, y, z], axis=-1)

    body = ellipsoid(p, np.array([0, 0, 58]), np.array([30, 26, 34]))
    belly = ellipsoid(p, np.array([0, 16, 50]), np.array([23, 16, 27]))

    head = sphere(p, np.array([0, 4, 103]), 24)
    snout = ellipsoid(p, np.array([0, 24, 95]), np.array([18, 17, 15]))
    nose = ellipsoid(p, np.array([0, 36, 92]), np.array([11, 8, 8]))
    nostril_l = sphere(p, np.array([-5, 39, 96]), 3.2)
    nostril_r = sphere(p, np.array([5, 39, 96]), 3.2)

    eye_l = ellipsoid(p, np.array([-9, 13, 117]), np.array([5, 6, 10]))
    eye_r = ellipsoid(p, np.array([9, 13, 117]), np.array([5, 6, 10]))

    shell = ellipsoid(p, np.array([0, -20, 62]), np.array([23, 14, 25]))

    crest = union(
        sphere(p, np.array([0, -24, 86]), 5.0),
        sphere(p, np.array([0, -26, 78]), 4.5),
        sphere(p, np.array([0, -27, 70]), 4.0),
        sphere(p, np.array([0, -28, 62]), 3.5),
    )

    tail = union(
        sphere(p, np.array([0, -28, 38]), 10.0),
        sphere(p, np.array([0, -38, 27]), 7.5),
        sphere(p, np.array([0, -46, 18]), 5.5),
    )

    leg_l = capsule(p, np.array([-14, 0, 40]), np.array([-14, 10, 14]), 8.0)
    leg_r = capsule(p, np.array([14, 0, 40]), np.array([14, 10, 14]), 8.0)

    arm_l = capsule(p, np.array([-22, 6, 76]), np.array([-30, 20, 56]), 6.0)
    arm_r = capsule(p, np.array([22, 6, 76]), np.array([30, 20, 56]), 6.0)
    hand_l = sphere(p, np.array([-30, 22, 55]), 7.5)
    hand_r = sphere(p, np.array([30, 22, 55]), 7.5)

    foot_l = ellipsoid(p, np.array([-14, 12, 9]), np.array([12, 20, 11]))
    foot_r = ellipsoid(p, np.array([14, 12, 9]), np.array([12, 20, 11]))

    s = union(body, belly, head, snout, nose, nostril_l, nostril_r,
              eye_l, eye_r, shell, crest, tail, leg_l, leg_r,
              arm_l, arm_r, hand_l, hand_r, foot_l, foot_r)

    return np.maximum(s, -z)  # flat printable base at z=0

# --- grid & marching cubes ---
res = 0.75
x = np.arange(-65, 65 + res, res)
y = np.arange(-65, 65 + res, res)
z = np.arange(-4, 135 + res, res)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

vol = sdf(X, Y, Z)
print("voxels:", vol.size, "min:", vol.min(), "max:", vol.max())

verts, faces, normals, _ = measure.marching_cubes(vol, level=0.0, spacing=(res, res, res))
verts += np.array([x[0], y[0], z[0]])
print("vertices:", len(verts), "triangles:", len(faces))
print("bbox min:", verts.min(0), "bbox max:", verts.max(0))

# watertight check: every edge shared by exactly 2 faces
from collections import defaultdict
edges = defaultdict(int)
f = faces
for a, b in ((f[:, 0], f[:, 1]), (f[:, 1], f[:, 2]), (f[:, 2], f[:, 0])):
    for u, v in zip(a, b):
        edges[(min(u, v), max(u, v))] += 1
bad = sum(1 for c in edges.values() if c != 2)
print("non-manifold edges:", bad)

# --- binary STL export ---
tri = verts[faces]
n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
ln = np.linalg.norm(n, axis=1, keepdims=True)
ln[ln == 0] = 1
n = n / ln

dtype = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
out = np.zeros(len(tri), dtype=dtype)
out['n'] = n.astype('<f4')
out['v'] = tri.astype('<f4')
with open('/workspace/yoshi.stl', 'wb') as fh:
    fh.write(b'Yoshi fan art model' .ljust(80, b'\0'))
    fh.write(np.uint32(len(tri)).tobytes())
    fh.write(out.tobytes())
print("STL written:", len(tri), "triangles")
