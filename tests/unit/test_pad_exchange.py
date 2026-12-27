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
    station = ExchangeStation((*CENTER, 0.1))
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


def test_same_bay_geometry_drives_mass_and_transport():
    from radcounter.isaac.robot.pad_exchange import COVER
    from radcounter.isaac.robot.payloads import mass_properties

    station = ExchangeStation((2.35, 0.94, 0.10))
    parts = dict((p.name, p) for p, _ in station.fixed_parts())
    assert len(parts) == 18
    for bay, pos in enumerate(station.slots):
        floor = parts[f"Floor{bay}"]
        assert floor.center[2] + floor.size[2] / 2 == pytest.approx(FLOOR)
        np.testing.assert_allclose(floor.center[:2], pos)
    mass, center, inertia = mass_properties((COVER,))
    assert mass == pytest.approx(0.32 * 0.605 * 0.018 * 7850)
    assert (np.linalg.eigvalsh(inertia) > 0).all()
    assert station.closed[2] - COVER.size[2] / 2 > RIM


def test_latch_requires_both_loaded_jaws_and_fits_key():
    from radcounter.isaac.robot.handling import engagement

    samples = [[12.0, 12.0]] * 6
    assert engagement(0.028, 0.030, 0.002, samples)
    assert not engagement(0.070, 0.030, 0.002, samples)
    assert not engagement(0.028, 0.030, 0.002, [[7.0, 0.0]] * 6)
    assert not engagement(0.028, 0.030, 0.002, [[0.0, 0.0]] * 6)
    assert not engagement(0.028, 0.030, 0.002, samples[:-1] + [[np.nan, 5.0]])
    assert not engagement(0.028, 0.030, 0.002, samples[:2])
    assert not engagement(0.028, 0.030, 0.050, samples)


def test_landing_needs_support_stability_and_orientation():
    from radcounter.isaac.robot.handling import quiet_and_upright

    p = np.zeros((13, 3))
    q = np.tile([1.0, 0.0, 0.0, 0.0], (13, 1))
    touching = [True] * 13
    assert quiet_and_upright(p, q, touching)
    assert not quiet_and_upright(p, q, [False] * 13)
    assert not quiet_and_upright(p, q, touching[:-1] + [False])
    assert not quiet_and_upright(p, np.roll(q, 1, axis=1), touching)
    p[-1, 2] = 0.003
    assert not quiet_and_upright(p, q, touching)


def test_disposal_rejects_floating_or_overhanging_source():
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom
    from radcounter.isaac.robot.disposal import contains_released_payload

    stage = Usd.Stage.CreateInMemory()
    deck = UsdGeom.Cube.Define(stage, "/Deck")
    deck.CreateSizeAttr(0.5)
    deck.AddTranslateOp().Set((0.0, 0.0, -0.25))
    sample = UsdGeom.Cube.Define(stage, "/Sample")
    sample.CreateSizeAttr(0.1)
    position = sample.AddTranslateOp()

    def contained(x, gap, held=False):
        position.Set((x, 0.0, 0.05 + gap))
        return contains_released_payload(stage, sample.GetPrim(), deck.GetPrim(), held=held)

    assert contained(0.0, 0.0)
    assert not contained(0.0, 0.15)
    assert not contained(0.0, -0.05)
    assert not contained(0.23, 0.0)
    assert not contained(0.0, 0.0, True)


@pytest.mark.parametrize("failure", ["none", "removed", "disabled", "other"])
def test_loaded_guard_checks_live_joint(failure):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdPhysics
    from radcounter.isaac.robot.real_robots import RidgebackFrankaController

    stage = Usd.Stage.CreateInMemory()
    latch = UsdPhysics.FixedJoint.Define(stage, "/Latch")
    latch.CreateBody1Rel().SetTargets(["/Other" if failure == "other" else "/Plate"])
    if failure == "removed":
        stage.RemovePrim("/Latch")
    if failure == "disabled":
        latch.CreateJointEnabledAttr(False)
    arm = SimpleNamespace(stage=stage, _grasp_joint_path="/Latch", _grasped_object_path="/Plate")
    assert RidgebackFrankaController._grasp_intact(arm, "/Plate") == (failure == "none")
    assert arm._grasped_object_path == ("/Plate" if failure == "none" else None)


@pytest.mark.parametrize("repeat_stall", [False, True])
def test_exchange_redocks_only_once_at_original_tolerance(repeat_stall):
    calls, events = [], []
    bay = ExchangeStation(CENTER, events.append)
    target = np.r_[CENTER - [0.74, 0.0], 0.0]

    def drive(point, yaw, **kwargs):
        calls.append((point, yaw, kwargs))
        return SimpleNamespace(
            success=len(calls) > 1 and not repeat_stall, message="wheels stalled"
        )

    bay.rover = SimpleNamespace(
        navigate_to=drive,
        base_pose=lambda: target + [0.0, 0.024, 0.030],
        stow_arm=lambda: SimpleNamespace(success=True),
    )
    if repeat_stall:
        with pytest.raises(RuntimeError, match="stalled"):
            bay.visit()
        assert len(calls) == 2
    else:
        bay.visit()
        assert len(calls) == 3
        np.testing.assert_allclose(calls[-1][0], target[:2])
    np.testing.assert_allclose(calls[1][0], target[:2] - [0.18, 0.0])
    assert events == ["redock"]
    assert all(kwargs["tolerance_m"] == 0.025 for _, _, kwargs in calls)


def test_service_approach_turns_clear_of_drum():
    bay = ExchangeStation(CENTER)
    visits = []

    def drive(point, yaw, **kwargs):
        visits.append((point, yaw))
        return SimpleNamespace(success=True)

    bay.rover = SimpleNamespace(
        navigate_to=drive,
        base_pose=lambda: np.array([12.0, 0.8, 0.0]),
        stow_arm=lambda: SimpleNamespace(success=True),
    )
    bay.visit()
    turn, dock = visits[-2:]
    np.testing.assert_allclose(dock[0], CENTER - [0.74, 0.0])
    assert turn[1] == dock[1] == 0.0
    assert turn[0][1] == dock[0][1] and turn[0][0] < dock[0][0] - 1.0
    assert np.linalg.norm(np.asarray(turn[0]) - [2.4, 0.0]) > 1.5


def test_recording_keeps_secondary_emitter_order_and_colors(tmp_path):
    pytest.importorskip("pxr.Usd")
    from pxr import Gf, Sdf, Usd, UsdGeom

    from examples.pad_exchange.visuals import export

    stage = Usd.Stage.CreateNew(str(tmp_path / "world.usda"))
    UsdGeom.Xform.Define(stage, "/World")
    mesh = UsdGeom.Mesh.Define(stage, "/World/Other0")
    mesh.CreatePointsAttr([(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 2, 1, 3])
    colors = [Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 0, 1)]
    mesh.CreateDisplayColorAttr(colors)
    for key, value in (("activityMapUri", "other0.npz"), ("isotopeId", "Cs-137")):
        mesh.GetPrim().CreateAttribute("rad:source:" + key, Sdf.ValueTypeNames.String).Set(value)
    np.savez(tmp_path / "other0.npz", triangle_indices=[1, 0], activity_bq=[15.0, 20.0])
    export(stage, [], "/World/Target", tmp_path / "scene.npz")
    with np.load(tmp_path / "scene.npz") as replay:
        np.testing.assert_array_equal(replay["0bq"], [20.0, 15.0])
        np.testing.assert_array_equal(replay["0rgb"], colors)
        np.testing.assert_array_equal(replay["0i"], [0, 1, 2, 2, 1, 3])
