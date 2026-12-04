"""Sample opposing jaw contacts for a shoulder-plane approach."""

import numpy as np

from ml_pipeline.contracts import GraspCandidate, POSITION_TOLERANCE_M


def sample_side_grasps(points_base: np.ndarray, *, elevation_deg=0.0) -> list[GraspCandidate]:
    if len(points_base) < 5:
        return []
    points = points_base
    low_z, high_z = np.quantile(points[:, 2], [0.05, 0.95])
    if not elevation_deg and high_z - low_z < POSITION_TOLERANCE_M:
        return []
    up = np.array([0., 0., 1.])
    centre = np.median(points, axis=0)
    radial = centre.copy()
    radial[2] = 0
    radius = np.linalg.norm(radial)
    if radius < 1e-9:
        return []
    radial /= radius
    lateral = np.cross(up, radial)
    elevation = np.radians(elevation_deg)
    direction = np.cos(elevation) * radial - np.sin(elevation) * up
    roll_up = np.cross(direction, lateral)
    proposals = []
    for roll in (0., np.pi / 4, np.pi / 2, -np.pi / 4):
        # At zero roll the jaws close laterally. Positive roll turns toward +Z.
        jaw = np.cos(roll) * lateral + np.sin(roll) * roll_up
        across = np.cross(direction, jaw)
        along = points @ direction
        strips = points @ across
        for row in np.quantile(strips, np.linspace(0.15, 0.85, 7)):
            near = points[(np.abs(strips - row) <= 0.004)]
            if len(near) < 5:
                continue
            near = near[np.abs(near @ direction - np.median(near @ direction)) <= 0.008]
            if len(near) < 5:
                continue
            order = np.lexsort((near[:, 2], near[:, 1], near[:, 0], near @ jaw))
            low, high = near[order[0]], near[order[-1]]
            width = float(np.linalg.norm(high - low))
            if width <= 0:
                continue
            position = (low + high) / 2
            approach = position.copy()
            approach[2] = 0
            norm = np.linalg.norm(approach)
            if norm < 1e-9:
                continue
            approach = np.cos(elevation) * approach / norm - np.sin(elevation) * up
            if abs(np.dot((high - low) / width, approach)) > (0.05 if elevation_deg else 0.25):
                continue
            actual_lateral = np.cross(up, approach)
            actual_roll = np.arctan2((high - low) @ np.cross(approach, actual_lateral), (high - low) @ actual_lateral)
            if any(np.linalg.norm(g.position_base - position) < 0.003
                   and abs(g.roll_rad - actual_roll) < 0.1 for g in proposals):
                continue
            quality = float(np.clip(1 - np.linalg.norm(position - centre) /
                                    max(np.ptp(along), np.linalg.norm(np.ptp(points, axis=0)), 1e-6),
                                    0, 1))
            proposals.append(GraspCandidate(position, approach, width, float(actual_roll),
                                            g_geometric=quality))
    return proposals
