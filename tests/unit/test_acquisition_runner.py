import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_gui_validation import _arguments, _GuiStepper, main


@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize("cad", [False, True])
def test_default_gui_preserves_kit_arguments(monkeypatch, headless, cad):
    class AppRequested(Exception):
        pass

    def capture(options):
        if headless and cad:
            assert options["extra_args"] == ["--/app/audio/enabled=false"]
            assert options["limit_cpu_threads"] == 4
        else:
            assert "extra_args" not in options
            assert "limit_cpu_threads" not in options
        raise AppRequested

    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=capture))
    args = ["--headless", "--no-keep-open"] if headless else []
    if cad:
        args.append("--decontamination-smoke-test")
    with pytest.raises(AppRequested):
        main(args)


def test_acquisition_samples_completed_tick_before_next_physics_step() -> None:
    events = []
    world = SimpleNamespace(step=lambda **kwargs: events.append("physics"))
    stepper = _GuiStepper(None, 0.0, world)
    stepper.before_step = lambda: events.append("completed_state")
    stepper.step(render=False)
    events.append("contact_update")
    stepper.step(render=True)
    assert events == ["completed_state", "physics", "contact_update", "completed_state", "physics"]


def test_headless_controller_updates_poses_on_every_physics_tick_without_rendering():
    events = []
    stepper = _GuiStepper(None, 0.0, SimpleNamespace(step=lambda **kwargs: events.append(kwargs)))
    stepper.physics_only = True
    stepper.before_step = lambda: events.append("sample")
    for request in (True, False):
        stepper.step(render=request)
    assert events == ["sample", {"render": False, "update_fabric": True}] * 2


def test_acquisition_requires_bounded_positive_windows() -> None:
    args = _arguments(["--record-acquisition", "--headless", "--no-keep-open"])
    assert args.record_acquisition
    with pytest.raises(SystemExit):
        _arguments(["--record-acquisition", "--interactive"])
    with pytest.raises(SystemExit):
        _arguments(["--integration-window-s", "nan"])


def test_cad_headless_accepts_local_robot_assets_without_changing_the_gui_default():
    args = _arguments(
        [
            "--headless",
            "--no-keep-open",
            "--decontamination-smoke-test",
            "--robot-assets-root",
            "installed",
        ]
    )
    assert args.robot_assets_root == Path("installed")
    assert _arguments([]).robot_assets_root is None


def test_optical_recording_keeps_the_viewport_and_runs_silently(monkeypatch):
    class Requested(Exception):
        pass

    def capture(options):
        assert not options["headless"] and not options["disable_viewport_updates"]
        assert options["extra_args"] == ["--/app/audio/enabled=false"]
        assert options["limit_cpu_threads"] == 4
        raise Requested

    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=capture))
    with pytest.raises(Requested):
        main(["--decontamination-smoke-test", "--record-scene", "recording"])
