from dataclasses import dataclass

@dataclass
class Scenario:
    name: str
    segments: tuple[tuple[float, float, float], ...] # start time, end time, lead acceleration
    initial_lead_speed: float | None = None
    desired_vel: float | None = None

    cut_in_time: float | None = None
    cut_in_speed: float | None = None
    cut_in_gap: float | None = None
    
    @property
    def duration(self):
        return self.segments[-1][1]

    def lead_acceleration(self, t):
        for start, end, acceleration in self.segments:
            if start <= t < end:
                return acceleration
        if t == self.duration:
            return self.segments[-1][2]
        raise ValueError("outside of defined scenario time")