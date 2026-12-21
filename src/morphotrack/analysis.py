import torch
import numpy as np
from tqdm import tqdm


def tracks_to_vectors(points, track_ids, dense=True):
    """
    Per-track local displacement vectors from ordered track points.

    points:    (N, D) array of ordered points, concatenated over tracks
    track_ids: (N,) grouping label per point
    dense:     True -> every segment; False -> first and last segment only

    Returns (positions, vectors), each (M, D).
    """
    positions, vectors = [], []
    for i in np.unique(track_ids):
        p = points[track_ids == i]
        v = np.diff(p, axis=0)
        if dense:
            positions.append(p[1:])
            vectors.append(v)
        else:
            positions.append(p[[0, -2]])
            vectors.append(v[[0, -1]])
    return np.vstack(positions), np.vstack(vectors)


def rk4_step(X, dt, v_field):
    # RK4 Integration
    k1 = v_field(X)
    k2 = v_field(X + 0.5 * dt * k1)
    k3 = v_field(X + 0.5 * dt * k2)
    k4 = v_field(X + dt * k3)
    return X + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def integrate_rk4(X0, v_field, steps=10, dt=0.1):
    X = X0.clone()
    traj = [X]
    for _ in range(steps):
        X = rk4_step(X, dt, v_field)
        traj.append(X)
    traj = torch.stack(traj, dim=0)
    return traj


def rk4_step_batched(X, dt, v_field):
    # X: (N, D)
    # dt: (N,) - step sizes for each point in the batch
    k1 = v_field(X)                         # (N, D)
    k2 = v_field(X + 0.5 * dt.unsqueeze(1) * k1)
    k3 = v_field(X + 0.5 * dt.unsqueeze(1) * k2)
    k4 = v_field(X + dt.unsqueeze(1) * k3)
    return X + (dt.unsqueeze(1) / 6.0) * (k1 + 2*k2 + 2*k3 + k4)



def calculate_intersection(trajectory, mesh):
    # Build segments: start and end of each segment
    segment_starts = trajectory[:-1]
    segment_ends = trajectory[1:]

    # Compute directions and lengths
    directions = segment_ends - segment_starts
    lengths = np.linalg.norm(directions, axis=1)
    valid_mask = lengths > 1e-8  # avoid zero-length segments

    segment_starts = segment_starts[valid_mask]
    segment_ends = segment_ends[valid_mask]
    directions = directions[valid_mask]
    lengths = lengths[valid_mask]
    norm_directions = directions / lengths[:, None]

    # Store the original time index for each segment
    time_indices = np.nonzero(valid_mask)[0]  # This gives t for segment (t, t+1)

    # Use Trimesh ray intersection per segment
    locations, index_ray, index_tri = mesh.ray.intersects_location(
        ray_origins=segment_starts,
        ray_directions=norm_directions,
        multiple_hits=False
    )

    # Find the first valid intersection (within segment bounds)
    first_hit = np.asarray([np.nan]*trajectory.shape[-1],dtype=trajectory.dtype)
    intersection_time = np.nan

    if len(locations) > 0:
        # Measure distance from segment start to intersection point
        hit_distances = np.linalg.norm(locations - segment_starts[index_ray], axis=1)
        within_segment = hit_distances <= lengths[index_ray]

        if np.any(within_segment):
            valid_locs = locations[within_segment]
            valid_indices = index_ray[within_segment]
            valid_dists = hit_distances[within_segment]
            valid_lengths = lengths[valid_indices]
            valid_times = time_indices[valid_indices]

            # Choose the first hit in trajectory order (lowest t)
            sort_order = valid_times.argsort()
            chosen = sort_order[0]

            first_hit = valid_locs[chosen]

            # Interpolate fractional time
            t0 = valid_times[chosen]
            alpha = valid_dists[chosen] / valid_lengths[chosen]  # 0 <= alpha <= 1
            intersection_time = t0 + alpha  # Fractional time step

    return first_hit, intersection_time


def first_mesh_intersection(trajs, mesh, dt=1.0):
    """
    First crossing of each trajectory with a mesh.

    Every trajectory is treated as a polyline through its time steps, and
    each of its segments is tested against the mesh. Of the crossings found
    along one trajectory, the earliest one is kept.

    Parameters:
        trajs: (steps + 1, n, 3) array, n trajectories sampled at each step
        mesh: trimesh.Trimesh to intersect with
        dt: time per step, used to express the crossing time

    Returns:
        xyz: (n, 3) crossing location, NaN if the trajectory never crosses
        s: (n,) path length travelled up to the crossing, NaN if none
        t: (n,) time elapsed up to the crossing, NaN if none
        hit: (n,) bool, whether the trajectory crosses the mesh
        face_id: (n,) index of the mesh face crossed, -1 if none
    """
    trajs = np.asarray(trajs)
    n = trajs.shape[1]

    seg_vecs = np.diff(trajs, axis=0)                       # (steps, n, 3)
    seg_lens = np.linalg.norm(seg_vecs, axis=2)             # (steps, n)
    cum_s = np.concatenate([np.zeros((1, n), dtype=seg_lens.dtype),
                            np.cumsum(seg_lens, axis=0)], axis=0)

    xyz = np.full((n, 3), np.nan, dtype=np.float32)
    s = np.full(n, np.nan, dtype=np.float32)
    t = np.full(n, np.nan, dtype=np.float32)
    face_id = np.full(n, -1, dtype=np.int64)
    hit = np.zeros(n, dtype=bool)

    # One ray per segment, skipping zero-length segments.
    starts = trajs[:-1].reshape(-1, 3)
    dirs = seg_vecs.reshape(-1, 3)
    lens = seg_lens.reshape(-1)
    seg_idx = np.where(lens > 1e-8)[0]
    starts, lens = starts[seg_idx], lens[seg_idx]
    dirs = dirs[seg_idx] / lens[:, None]

    locations, ray_idx, tri_idx = mesh.ray.intersects_location(
        ray_origins=starts, ray_directions=dirs, multiple_hits=False,
    )
    if len(locations) == 0:
        return xyz, s, t, hit, face_id

    # A ray is infinite, so keep only hits that fall within the segment.
    hit_dist = np.linalg.norm(locations - starts[ray_idx], axis=1)
    in_seg = hit_dist <= lens[ray_idx]
    if not in_seg.any():
        return xyz, s, t, hit, face_id

    flat_seg = seg_idx[ray_idx[in_seg]]
    step_idx = flat_seg // n
    traj_idx = flat_seg % n
    alpha = hit_dist[in_seg] / lens[ray_idx[in_seg]]        # position within the segment
    locations = locations[in_seg]
    tri_idx = tri_idx[in_seg]

    # Earliest step per trajectory.
    order = np.lexsort((step_idx, traj_idx))
    first = np.empty(order.size, dtype=bool)
    first[0] = True
    first[1:] = traj_idx[order][1:] != traj_idx[order][:-1]
    chosen = order[first]

    ti, si, ai = traj_idx[chosen], step_idx[chosen], alpha[chosen]
    xyz[ti] = locations[chosen]
    s[ti] = cum_s[si, ti] + ai * seg_lens[si, ti]
    t[ti] = (si + ai) * abs(dt)
    face_id[ti] = tri_idx[chosen]
    hit[ti] = True
    return xyz, s, t, hit, face_id


def integrate_to_mesh(X0, v_field, mesh, dt, steps, chunk=4096, desc=None):
    """
    Integrate points along a vector field and find where each one first
    crosses a mesh.

    Points are processed in chunks, so that neither the trajectories nor the
    rays of all points are held in memory at once.

    Parameters:
        X0: (n, 3) tensor of starting points
        v_field: callable mapping (m, 3) positions to (m, 3) velocities
        mesh: trimesh.Trimesh to intersect with
        dt: signed time step; negative integrates backward along the field
        steps: number of RK4 steps
        chunk: number of points integrated at a time
        desc: label of the progress bar

    Returns:
        xyz, s, t, hit, face_id: see first_mesh_intersection
    """
    n = X0.shape[0]
    xyz = np.full((n, 3), np.nan, dtype=np.float32)
    s = np.full(n, np.nan, dtype=np.float32)
    t = np.full(n, np.nan, dtype=np.float32)
    face_id = np.full(n, -1, dtype=np.int64)
    hit = np.zeros(n, dtype=bool)

    with torch.no_grad():
        for a in tqdm(range(0, n, chunk), desc=desc):
            b = min(a + chunk, n)
            trajs = integrate_rk4(X0[a:b], v_field, steps=steps, dt=dt).cpu().numpy()
            xyz[a:b], s[a:b], t[a:b], hit[a:b], face_id[a:b] = first_mesh_intersection(trajs, mesh, dt)
    return xyz, s, t, hit, face_id
