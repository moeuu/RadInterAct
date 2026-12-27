"""Release, containment and bookkeeping are separate decisions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import radcounter

extension = str(
    Path(__file__).resolve().parents[2] / "source/extensions/radcounter.isaac/radcounter"
)
if extension not in radcounter.__path__:
    radcounter.__path__.append(extension)

from radcounter.isaac.robot.decontamination import ContactDrivenDecontaminator  # noqa: E402
from radcounter.isaac.robot.pad_exchange import (  # noqa: E402
    FLOOR,
    RIM,
    SEAT_STEPS,
    STROKE,
    ExchangeStation,
    aligned,
    inside,
    seating_run,
)

DOWN = np.diag([-1.0, 1.0, -1.0])
CENTER = np.array([2.35, 0.94])


def test_entire_cartridge_must_clear_rim_and_rest_on_floor():
    assert inside([*CENTER, FLOOR], DOWN, CENTER)
    # A centered point does not prove seating. Neither does a footprint above the rim.
    assert not inside([*CENTER, 0.96], DOWN, CENTER)
    assert not inside([*CENTER, RIM - 0.04], DOWN, CENTER)
    assert not inside([*CENTER, FLOOR - 0.03], DOWN, CENTER)
    assert not inside([CENTER[0] + 0.05, CENTER[1], FLOOR], DOWN, CENTER)
    assert not inside([*CENTER, FLOOR], np.eye(3), CENTER)
    assert not inside([*CENTER, np.nan], DOWN, CENTER)


@pytest.mark.parametrize(
    "key,value",
    [
        ("support", False),
        ("contained", False),
        ("released", False),
        ("open_lid", False),
        ("translation", 0.001),
        ("angle", 0.02),
        ("angle", np.nan),
    ],
)
def test_each_fault_resets_the_settling_window(key, value):
    sample = dict(
        support=True, contained=True, released=True, open_lid=True, translation=0, angle=0
    )
    assert seating_run(SEAT_STEPS - 1, **sample) == SEAT_STEPS
    sample[key] = value
    assert seating_run(SEAT_STEPS - 1, **sample) == 0


def test_full_receiver_does_not_start_another_transfer():
    station = ExchangeStation((*CENTER, .1))
    station.index = len(station.pads)
    with pytest.raises(ValueError, match="both bays are occupied"):
        station.store()


def test_spare_requires_keyed_alignment():
    goal = np.r_[CENTER, RIM]
    assert aligned(goal, DOWN, goal)
    assert not aligned(goal + [0, 0.01, 0], DOWN, goal)
    assert not aligned(goal, np.diag([1.0, -1.0, -1.0]), goal)


def test_no_inventory_change_before_seating_or_on_duplicate_credit():
    class Attribute:
        def __init__(self, initial):
            self.value = initial

        def Get(self):
            return self.value

        def Set(self, value):
            self.value = value

    def source(bq):
        values = {
            "rad:source:isotopeId": Attribute("Cs-137"),
            "rad:source:activityBq": Attribute(bq),
        }
        return SimpleNamespace(GetAttribute=values.get)

    station = ExchangeStation((*CENTER, 0.1))
    path = station.pads[0]
    tool = ContactDrivenDecontaminator.__new__(ContactDrivenDecontaminator)
    tool.config = SimpleNamespace(transfer_mode="carry_to_waste")
    tool.tool_path = path
    a, b = source(17_000_000.0), source(0.0)
    stage = {tool.pad_source_path: a, path + "/StoredActivity": b}
    tool.exchange = station
    station.stage = tool.stage = SimpleNamespace(GetPrimAtPath=stage.get)
    station.attached = lambda: False
    station.lid = lambda: STROKE
    station.pose = lambda _: (np.r_[CENTER, FLOOR], DOWN)

    def read():
        return [p.GetAttribute("rad:source:activityBq").Get() for p in (a, b)]

    station.seated_ticks = SEAT_STEPS
    with pytest.raises(ValueError):
        tool.deposit_pad()
    station.latched = False
    station.seated_ticks = SEAT_STEPS - 1
    with pytest.raises(ValueError):
        tool.deposit_pad()
    assert read() == [17_000_000.0, 0.0]
    station.seated_ticks = SEAT_STEPS
    assert tool.deposit_pad() == 17_000_000.0
    with pytest.raises(ValueError):
        tool.deposit_pad()
    assert read() == [0.0, 17_000_000.0]
