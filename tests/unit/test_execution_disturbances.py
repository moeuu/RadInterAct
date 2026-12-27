import numpy as np

from radcounter.core.experiments.disturbances import ShieldExecutionOffset
from radcounter.core.models.actions import ActionType, CountermeasureAction


def test_private_offset_preserves_nominal_action_and_actual_physical_executor_contract() -> None:
    nominal = CountermeasureAction(
        "shield",
        ActionType.PLACE_SHIELD,
        "robot",
        target_pose_world=np.eye(4),
        parameters={"placement_base_position_m": [1, 2, 0]},
    )
    disturbance = ShieldExecutionOffset((0, 0.12, 0), (0, 0.02, 0), seed=11)
    realized, truth = disturbance.realize(nominal, operation_index=0)
    np.testing.assert_array_equal(nominal.target_pose_world, np.eye(4))
    assert realized.action_id == nominal.action_id
    assert realized.parameters == nominal.parameters
    assert realized.target_pose_world[1, 3] != 0
    repeated, repeated_truth = disturbance.realize(nominal, operation_index=0)
    np.testing.assert_array_equal(realized.target_pose_world, repeated.target_pose_world)
    assert truth == repeated_truth
    measured = CountermeasureAction("measure", ActionType.MEASURE, "robot")
    assert disturbance.realize(measured, operation_index=1) == (measured, None)


def test_live_execution_exposes_nominal_plan_and_keeps_realized_bias_private() -> None:
    import asyncio
    import importlib
    from pathlib import Path
    from types import SimpleNamespace

    import radcounter
    from radcounter.core.models.state import RevisionState

    namespace = str(
        Path(__file__).resolve().parents[2] / "source/extensions/radcounter.isaac/radcounter"
    )
    if namespace not in radcounter.__path__:
        radcounter.__path__.append(namespace)
    module = importlib.import_module("radcounter.isaac.workflow.services")
    service = module.IsaacWorkflowServices.__new__(module.IsaacWorkflowServices)
    service.revision = RevisionState()
    service.simulation_time_s = lambda: 1.0
    service.charge_actual_execution_time = False
    service.simulation = SimpleNamespace(synchronize=lambda: ())
    service._consume = lambda *args: None
    service._bump_revision = lambda action: service.revision.bump_geometry()
    service._update_shield_deployment_metadata = lambda action: {}
    disturbance = ShieldExecutionOffset((0, 0.12, 0), (0, 0, 0), seed=11)
    service.execution_perturbation = lambda action: disturbance.realize(action, operation_index=0)
    executed = []

    def execute(action):
        executed.append(action)
        return module._ExecutionReport(
            True,
            "completed",
            {
                "plan_audit": {"target_root_position_m": action.target_pose_world[:3, 3].tolist()},
            },
        )

    service._physical_execute = execute
    nominal = CountermeasureAction(
        "shield", ActionType.PLACE_SHIELD, "robot", target_pose_world=np.eye(4)
    )
    result = asyncio.run(service.execute(nominal))
    assert executed[0].target_pose_world[1, 3] == 0.12
    assert result.public_details["plan_audit"]["target_root_position_m"] == [0, 0, 0]
    assert result.truth_details["offset_m"] == [0, 0.12, 0]
    assert result.public_view().truth_details is None
