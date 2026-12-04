"""Fast, conservative tip clearance checks for angles in the billiards GUI."""

from itertools import product
import xml.etree.ElementTree as ET

import numpy as np

from . import settings as cfg
from src.utils.config import SIM
from src.utils.stroke_geometry import brake_lift_fraction, stroke_xy


def aim_setup(base_from_pool, tip_in_tool, cad_origin, impact_z, ball_z, smooth_lift):
    """Read the collision head and cushion geometry used by the active MuJoCo model."""
    assets = SIM / "assets"
    faces = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    raw = (assets / "end_tip_v2" / "head.stl").read_bytes()
    vertices = np.frombuffer(raw, dtype=faces, offset=84)["vertices"].reshape(-1, 3)
    head = np.array([vertices.min(axis=0), vertices.max(axis=0)]) - tip_in_tool

    table = ET.parse(assets / "mini_pool_table.xml").getroot()
    cushions = []
    for geom in table.findall("worldbody/body/geom"):
        if geom.get("name", "").startswith("billiards_table_cushion_"):
            mesh = table.find(f"asset/mesh[@name='{geom.get('mesh')}']")
            points = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
            cushions.append(np.array([points.min(axis=0), points.max(axis=0)]) + cad_origin)
    return dict(rotation=base_from_pool.tolist(), head=head.tolist(),
                cushions=np.asarray(cushions).tolist(), impact_z=impact_z, ball_z=ball_z, smooth_lift=smooth_lift)


class AimingConstraints:
    def __init__(self, rotation, head, cushions, impact_z, ball_z, smooth_lift):
        self.rotation = np.asarray(rotation)
        self.head = np.asarray(head)
        self.head_corners = np.asarray(tuple(product(*self.head.T)))
        self.cushions = np.asarray(cushions).reshape(-1, 2, 3)
        self.impact_z = impact_z
        self.ball_z = ball_z
        self.smooth_lift = smooth_lift

    def reasons(self, cue_xy, headings, approach, brake, others):
        """Return a reason per heading and per mode (cut, smooth). Empty means clear."""
        _, hit, _, xy = stroke_xy(cue_xy, np.atleast_1d(headings), approach, brake, cfg.BALL_RADIUS_M)
        reasons = np.full((len(xy), 2), "", dtype=object)
        direction = np.column_stack((xy, np.zeros(len(xy))))
        hit = np.column_stack((hit, np.full(len(xy), self.impact_z)))
        # The tool's X axis is the Base-horizontal heading, and its Z axis points down.
        x = direction @ self.rotation.T
        x[:, 2] = 0
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = x[:, [1, 0, 2]] * [1, -1, 1]
        z = np.broadcast_to([0, 0, -1], x.shape)
        tool_to_pool = self.rotation.T @ np.stack((x, y, z), axis=2)
        corners = self.head_corners @ tool_to_pool.swapaxes(1, 2)
        ball_positions = np.asarray([(x, y, self.ball_z) for x, y, _ in others]).reshape(-1, 3)
        balls = (ball_positions - hit[:, None]) @ tool_to_pool
        names = np.asarray([name for _, _, name in others], dtype=object)

        # Sample only where the head's bounding box can reach scene geometry.
        ball_extent = np.linalg.norm(ball_positions[:, :2] - cue_xy, axis=1).max(initial=0) + cfg.BALL_RADIUS_M
        cushion_offsets = np.abs(self.cushions[:, :, :2] - cue_xy).max(axis=1)
        cushion_extent = np.linalg.norm(cushion_offsets, axis=1).max(initial=0)
        head_extent = np.sqrt(2) * np.linalg.norm(self.head_corners, axis=1).max()
        reach = max(ball_extent, cushion_extent) + cfg.BALL_RADIUS_M + head_extent
        before = self._sweep(hit, direction, tool_to_pool, corners, balls, names, -approach, 0, 0, reach)
        clear = before == ""
        for mode, lift in enumerate((0, self.smooth_lift)):
            result = before.copy()
            if np.any(clear):
                result[clear] = self._sweep(hit[clear], direction[clear], tool_to_pool[clear], corners[clear],
                                            balls[clear], names, 0, brake, lift, reach)
            for mask, phase in ((~clear, "가속"), (clear & (result != ""), "감속")):
                result[mask] = [f"{phase} 구간 팁이 {name}에 닿음" for name in result[mask]]
            reasons[:, mode] = result
        return reasons

    def _swept_head(self, along, up):
        low = np.minimum(along[:, :-1], along[:, 1:]) + np.minimum(up[:, :-1], up[:, 1:]) + self.head[0]
        high = np.maximum(along[:, :-1], along[:, 1:]) + np.maximum(up[:, :-1], up[:, 1:]) + self.head[1]
        return low, high

    @staticmethod
    def _ball_overlap(centers, low, high):
        distance = np.maximum(low - centers, centers - high)
        np.maximum(distance, 0, out=distance)
        return np.einsum("...i,...i->...", distance, distance) <= cfg.BALL_RADIUS_M**2

    def _ball_contacts(self, balls, along, up_axis, progress, lift):
        up = (lift * brake_lift_fraction(progress))[None, :, None] * up_axis[:, None]
        low, high = self._swept_head(along, up)
        possible = self._ball_overlap(balls[:, None], low[:, :, None], high[:, :, None])
        if lift == 0:
            return possible.any(axis=1)

        # A coarse interval can combine the forward position at its end with
        # the lower height at its start. Subdivide only possible contacts.
        heading, step, ball = np.nonzero(possible)
        fraction = np.linspace(0, 1, 17)
        u = progress[step, None] + np.diff(progress)[step, None] * fraction
        start = along[heading, step]
        delta = along[heading, step + 1] - start
        fine_along = start[:, None] + delta[:, None] * fraction[None, :, None]
        fine_up = (lift * brake_lift_fraction(u))[:, :, None] * up_axis[heading, None]
        low, high = self._swept_head(fine_along, fine_up)
        blocked = self._ball_overlap(balls[heading, ball, None], low, high).any(axis=1)
        contacts = np.zeros(balls.shape[:2], dtype=bool)
        contacts[heading[blocked], ball[blocked]] = True
        return contacts

    def _sweep(self, hit, direction, tool_to_pool, corners, balls, names, begin, end, lift, reach):
        # Bound the motion between adjacent samples as well as at the samples.
        # The lift still follows the progress of the full braking distance.
        length = end - begin
        first, last = 0, 1
        if length:
            first = (max(begin, -reach) - begin) / length
            last = (min(end, reach) - begin) / length
        steps = max(1, int(np.ceil(max(length, 2.1875 * lift) * (last - first) / .004)))
        u = np.linspace(first, last, steps + 1)
        travel = direction[:, None] * (begin + length * u)[None, :, None]
        height = lift * brake_lift_fraction(u)
        result = np.full(len(hit), "", dtype=object)
        if len(names):
            touches = self._ball_contacts(balls, travel @ tool_to_pool, tool_to_pool[:, 2], u, lift)
            found = touches.any(axis=1)
            result[found] = names[touches[found].argmax(axis=1)]
        if len(self.cushions):
            travel[:, :, 2] = height
            places = hit[:, None] + travel
            low = np.minimum(places[:, :-1], places[:, 1:]) + corners.min(axis=1)[:, None]
            high = np.maximum(places[:, :-1], places[:, 1:]) + corners.max(axis=1)[:, None]
            overlaps = (high[:, :, None] > self.cushions[:, 0]) & (low[:, :, None] < self.cushions[:, 1])
            found = overlaps.all(axis=-1).any(axis=(1, 2)) & (result == "")
            result[found] = "쿠션"
        return result
