"""Build three levels of detail for instanced rendering from Newton's G1 visuals."""
from pathlib import Path
import numpy as np

CACHE = Path(__file__).parent.parent / '.cache' / 'g1-lod4.npz'


def geometry(visuals):
    if not CACHE.exists():
        import fast_simplification
        import trimesh
        from humanoids import _xform
        levels = {}
        for level, budget in enumerate([2300, 530, 72]):
            vertices, indices, offset = [], [], 0
            for i, (shape, b, transform, scale, mesh) in enumerate(visuals):
                points = _xform(np.array(transform, np.float32),
                                np.array(mesh.vertices, np.float32)*np.array(scale, np.float32))
                faces = np.asarray(mesh.indices, np.int32).reshape(-1, 3)
                # Weld the separate triangle corners of the URDF's STL files first.
                model = trimesh.Trimesh(points, faces, process=True)
                if level == 2:
                    model = model.convex_hull
                target = budget * (3 if b == 15 else 1)
                if len(model.faces) > target:
                    v, f = fast_simplification.simplify(
                        model.vertices.copy(), model.faces.astype(np.int32), target_count=target)
                    model = trimesh.Trimesh(v, f, process=False)
                if not len(model.faces):
                    continue
                material = 0 if b in (2, 4, 8, 10, 15, 18, 20, 25, 27) else 1
                if b in (16, 23, 13):
                    material = 2
                if b == 15 and len(faces) < 30000:
                    material = 1
                vertices.append(np.column_stack([model.vertices, model.vertex_normals,
                                                  np.full(len(model.vertices), b),
                                                  np.full(len(model.vertices), material)]))
                indices.append(model.faces + offset)
                offset += len(model.vertices)
            levels[f'v{level}'] = np.vstack(vertices).astype('f4')
            levels[f'i{level}'] = np.vstack(indices).astype('u4')
        CACHE.parent.mkdir(exist_ok=True)
        np.savez(CACHE, **levels)
    with np.load(CACHE) as data:
        return [(data[f'v{i}'], data[f'i{i}']) for i in range(3)]


if __name__ == '__main__':
    from humanoids import g1_builder
    print([len(i) for v, i in geometry(g1_builder()[1])])
