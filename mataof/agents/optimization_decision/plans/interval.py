"""Immutable integer-timestamp intervals and non-overlapping window grids.

Bounds retain their SQL inclusivity. No ``upper + 1`` conversion is needed,
including at the int64 limit. Precision is the timestamp tick, not a sampled
data interval; a declared 5000 ms sampling grid is never a semantic bound.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction

MIN_TIMESTAMP = -(2**63)
MAX_TIMESTAMP = 2**63 - 1
PRECISIONS = ("ms", "us", "ns")


@dataclass(frozen=True)
class TimeInterval:
    lower: int
    upper: int
    lower_inclusive: bool = True
    upper_inclusive: bool = False
    precision: str = "ms"

    def __post_init__(self):
        if any(type(x) is not int or not MIN_TIMESTAMP <= x <= MAX_TIMESTAMP
               for x in (self.lower, self.upper)):
            raise ValueError("Time bounds must be int64 timestamps")
        if type(self.lower_inclusive) is not bool or type(self.upper_inclusive) is not bool:
            raise ValueError("Time inclusivity must be boolean")
        if self.precision not in PRECISIONS:
            raise ValueError("Unsupported timestamp precision")

    @property
    def empty(self) -> bool:
        return self.lower + (not self.lower_inclusive) > self.upper - (not self.upper_inclusive)

    def contains(self, value: int) -> bool:
        return ((value > self.lower or (self.lower_inclusive and value == self.lower))
                and (value < self.upper or (self.upper_inclusive and value == self.upper)))

    def intersection(self, other: TimeInterval) -> TimeInterval:
        if self.precision != other.precision:
            raise ValueError("Cannot intersect different timestamp precisions")
        lower, upper = max(self.lower, other.lower), min(self.upper, other.upper)
        lower_inc = ((self.lower_inclusive if lower == self.lower else True)
                     and (other.lower_inclusive if lower == other.lower else True))
        upper_inc = ((self.upper_inclusive if upper == self.upper else True)
                     and (other.upper_inclusive if upper == other.upper else True))
        return TimeInterval(lower, upper, lower_inc, upper_inc, self.precision)

    def split(self, parts: int) -> tuple[TimeInterval, ...]:
        if type(parts) is not int or parts < 2 or self.empty or self.upper <= self.lower:
            return ()
        span = self.upper - self.lower
        if span < parts:
            return ()
        bounds = [self.lower + span * i // parts for i in range(parts)] + [self.upper]
        result = tuple(TimeInterval(a, b,
                       self.lower_inclusive if i == 0 else True,
                       self.upper_inclusive if i == parts - 1 else False,
                       self.precision)
                       for i, (a, b) in enumerate(zip(bounds, bounds[1:])))
        return () if any(piece.empty for piece in result) else result

    def predicate(self, column: str = "time") -> str:
        return (f"{column} {'>=' if self.lower_inclusive else '>'} {self.lower} AND "
                f"{column} {'<=' if self.upper_inclusive else '<'} {self.upper}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class WindowSpec:
    """GROUP output grid; a WHERE intersection must never replace this origin."""
    origin: int
    end: int
    interval: int
    precision: str = "ms"

    def __post_init__(self):
        TimeInterval(self.origin, self.end, precision=self.precision)
        if type(self.interval) is not int or self.interval <= 0 or self.end <= self.origin:
            raise ValueError("Invalid non-overlapping window grid")

    @property
    def output_range(self) -> TimeInterval:
        return TimeInterval(self.origin, self.end, precision=self.precision)

    @property
    def partial_last_window(self) -> bool:
        return (self.end - self.origin) % self.interval != 0

    def split(self, parts: int) -> tuple[TimeInterval, ...]:
        if type(parts) is not int or parts < 2:
            return ()
        # Preserve the established round-to-nearest window allocation, using
        # rational arithmetic so large int64 spans cannot lose boundaries.
        span = self.end - self.origin
        candidates = [self.origin + round(Fraction(i * span, parts * self.interval))
                      * self.interval for i in range(parts)]
        bounds = [self.origin]
        for bound in candidates[1:]:
            if bounds[-1] < bound < self.end:
                bounds.append(bound)
        bounds.append(self.end)
        if len(bounds) < 3:
            return ()
        return tuple(TimeInterval(a, b, precision=self.precision)
                     for a, b in zip(bounds, bounds[1:]))

    def to_dict(self) -> dict:
        return {"origin": self.origin, "end": self.end, "interval": self.interval,
                "precision": self.precision, "partial_last_window": self.partial_last_window}
