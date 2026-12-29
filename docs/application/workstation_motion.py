from dataclasses import dataclass


FPS = 24
END = 18 * FPS
TRAVEL_MM = 73
PROBE_VIEW = 3.25
CONTACT_START = 7.03
FIELD_VIEW = 7.625
LIFT_START = 15.25
RESTART = 17.58
SCREEN_TIMES = (9.625, 10.20, 10.75, 11.30, 11.85, 12.40)


def ramp(value, start, end):
    t = min(1.0, max(0.0, (value - start) / (end - start)))
    return t * t * (3 - 2 * t)


@dataclass(frozen=True)
class State:
    travel: float
    panel: int

    @property
    def gap_mm(self):
        return TRAVEL_MM * (1 - self.travel)


def state_at(t):
    down = ramp(t, 2.65, CONTACT_START)
    up = ramp(t, LIFT_START, 17.56)
    panel = sum(t >= moment for moment in SCREEN_TIMES) if t < RESTART else 0
    return State(down - up, panel)


def chapter_position(t):
    # Each of the four tabs has equal width, but the shots have different durations.
    loop = END / FPS
    t = t % loop
    if t >= RESTART:
        t -= loop
    cuts = (RESTART - loop, PROBE_VIEW, SCREEN_TIMES[0], SCREEN_TIMES[-1], RESTART)
    index = sum(t >= edge for edge in cuts[1:-1])
    fraction = (t - cuts[index]) / (cuts[index + 1] - cuts[index])
    return index + 1, (index + fraction) / 4
