"""Reconstructed pose-IO glue for the PermaVid (N,7) pose row format.

NOT the original module -- the upstream `permavid_pose_io` lives in a private tree
($SE/code/permavid_src/prismworld) that is not part of the public PermaVid release.
This is a round-trip-verified reimplementation derived from PermaVid's own
`utils.camera_convert.quaternion_to_w2c`, which is the exact inverse of these
functions and pins the convention:

    row = [tx, ty, tz, qx, qy, qz, qw]           # quaternion scalar-LAST (scipy order)
    w2c = [R(q) | t]                             # built directly, NO inversion

so the stored row encodes the *world-to-camera* transform, not cam-to-world.

Verified: quaternion_to_w2c(w2c_to_pose_row(M)) == M for random SE(3) M.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def w2c_to_pose_row(w2c):
    """(3,4) or (4,4) world-to-camera matrix -> (7,) float32 [t | q_xyzw]."""
    w2c = np.asarray(w2c, dtype=np.float64)
    if w2c.shape == (4, 4):
        w2c = w2c[:3]
    if w2c.shape != (3, 4):
        raise ValueError(f"expected (3,4) or (4,4) w2c, got {w2c.shape}")
    q = Rotation.from_matrix(w2c[:, :3]).as_quat()  # scipy returns xyzw
    return np.concatenate([w2c[:, 3], q]).astype(np.float32)


def c2w_to_pose_row(c2w):
    """(4,4) camera-to-world matrix -> (7,) float32 row (inverts to w2c first)."""
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape != (4, 4):
        raise ValueError(f"expected (4,4) c2w, got {c2w.shape}")
    R, t = c2w[:3, :3], c2w[:3, 3]
    Rt = R.T
    return w2c_to_pose_row(np.concatenate([Rt, (-Rt @ t)[:, None]], axis=1))


def c2ws_to_poses_npy(c2ws):
    """Sequence of (4,4) cam-to-world matrices -> (N,7) float32 pose array."""
    return np.stack([c2w_to_pose_row(m) for m in c2ws]).astype(np.float32)


def poses_npy_to_w2cs(poses):
    """(N,7) pose array -> (N,3,4) float32 world-to-camera matrices."""
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 7)
    R = Rotation.from_quat(poses[:, 3:7]).as_matrix()            # xyzw in
    return np.concatenate([R, poses[:, :3, None]], axis=2).astype(np.float32)
