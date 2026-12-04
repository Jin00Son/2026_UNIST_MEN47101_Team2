"""Measurements referenced to the crossing of the table-frame strike plane."""

import numpy as np


def centerline_metrics(time_s, x_m, vx_m_s, strike_x_m):
    crossings = np.flatnonzero((x_m[:-1] < strike_x_m) & (x_m[1:] >= strike_x_m))
    if not len(crossings):
        return dict(crossing_time_s=None, speed_at_crossing_m_s=None,
                    follow_through_mm=None, time_to_rest_ms=None)

    i = crossings[0]
    fraction = (strike_x_m - x_m[i]) / (x_m[i + 1] - x_m[i])
    at_crossing = time_s[i] + fraction * (time_s[i + 1] - time_s[i])
    speed = vx_m_s[i] + fraction * (vx_m_s[i + 1] - vx_m_s[i])
    after = slice(i + 1, None)
    # Require the estimate to stay below 10 mm/s for at least 40 ms.
    remaining_speed = np.maximum.accumulate(np.abs(vx_m_s[after])[::-1])[::-1]
    settled = np.flatnonzero((remaining_speed <= 0.01) & (time_s[after] <= time_s[-1] - 0.04))
    rest_time = None if not len(settled) else float((time_s[i + 1 + settled[0]] - at_crossing) * 1000)
    return dict(crossing_time_s=float(at_crossing), speed_at_crossing_m_s=float(speed),
                follow_through_mm=float((max(x_m[after]) - strike_x_m) * 1000),
                time_to_rest_ms=rest_time)
