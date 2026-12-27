# Isaac workflow integration

`radcounter.isaac.workflow.IsaacWorkflowServices` is the live-stage adapter for
`radcounter.core.workflow.ClosedLoopCoordinator`. It executes the following path:

1. Integrate detectors in the live USD/Embree scene.
2. Strip `expected_rate_cps` and every other Truth-only field.
3. Invoke an injected estimator with `tuple[PublicMeasurement, ...]`.
4. Generate candidates from the live USD scene and the returned `BeliefState`.
5. Preview the selected action from belief strengths and public geometry only.
6. Execute manufacturer-asset workflows through `RidgebackFrankaController`
   and `NovaCarterController`; the generic rigid-body controller remains
   available only for portable/custom-robot integrations.
7. Synchronize the actual USD pose/activity state into Embree.
8. Re-measure, calculate a public residual, and invoke an injected belief updater.

The simulator deliberately does not instantiate or choose a source-estimation
algorithm. Applications inject the estimator, residual diagnosis, and belief updater.
This keeps simulator Truth inaccessible to estimator and planner APIs.

Interactive operation has no work or cumulative measurement deadline.
A duration still determines each counting window. An unlimited remaining
time appears as `null` in the interface record. Explicit experimental time
budgets still apply to the corresponding comparison runs. The new rolling
robot comparisons retain the four observations without a work deadline.

In the portable scripted workflow a public point candidate follows the
midpoint of two opposite housing panels. Its unknown strength comes solely
from instrument readings. The estimator uses the panels even if the case is
empty. A known case or bay center is a location assumption. The count
comparison with portable equipment uses the stationary bay only. Neither
background candidate can generate events or be selected for treatment.

## Scene-derived candidate generation

`IsaacActionCandidateGenerator` scans live `rad:*` USD metadata and creates:

- mobile measurement station visits;
- contact decontamination actions;
- obstacle-aware shield placements;
- movable-object relocation and disposal actions.

Each candidate includes checks for mobile path clearance, the articulated base
pose, horizontal and vertical manipulator reach, pickup and placement grasp-frame
poses, placement collision, support stability, disposal-class compatibility,
robot availability, and mission resources. Object-root poses and grasp-frame
offsets are tracked separately, including their rotation when the mobile base
changes yaw. Dose terms are computed from `BeliefState.source_strength_bq`, public
source sample positions, and Embree transmission. Runtime source activity is never
read for planner metrics.

## Physics-step lifecycle

`IsaacPhysicsStepLoop` subscribes through
`omni.physx.get_physx_interface().subscribe_physics_step_events`. It is the supported
way to run `IsaacRos2CommandHost.update(dt)`, contact-treatment ticks, and periodic
USD-to-Embree synchronization on the Isaac physics thread. Releasing the subscription
or leaving its context manager stops all callbacks.

## Workflow UI artifact

Pass `artifact_path=artifacts/ui/latest_workflow.json` to
`IsaacWorkflowServices`. The adapter atomically writes public estimate, prediction,
selected action, verification, residual, and revision data. The Operations dashboard
can load this file or receive the same mapping through `set_workflow_view()`.

## Gate

Run the real-host gate with:

```bash
export OMNI_KIT_ACCEPT_EULA=YES RADCOUNTER_HOST_ENV_NO_ROS=1
source scripts/host_env.sh
uv run --project "$RADCOUNTER_ISAAC_ROOT" --locked python tests/isaac/workflow_gate.py
```

The gate requires a physical shield displacement, an actual PhysX callback, initial
and verification detector integrations, a planner decision, and no Truth field in the
injected estimator input.

Run the complete articulated GUI path headlessly with:

```bash
uv run --project "$RADCOUNTER_ISAAC_ROOT" --locked python scripts/run_gui_validation.py \
  --headless --no-keep-open --phase-hold-s 0
```

That gate requires all eight operations and all final invariants to pass without
operation-time pose teleports.

## Fukushima CAD decontamination video

The dedicated recorder composes the catalog-selected Fukushima Daiichi building
CAD with the official Ridgeback+Franka and Nova Carter assets. It moves both
robots on the supported lower cut face, performs a contact-verified raster over
the same irregular planar source used for activity accounting, and records the
H3D H100 response from live per-face Cs-137 fluence contributions:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
source scripts/host_env.sh
uv run --project "$RADCOUNTER_ISAAC_ROOT" --locked python \
  scripts/isaac_fukushima_decon_video.py --headless \
  --output artifacts/fukushima-decontamination-video
```

The 24-second edit opens and closes on the original whole-building overview
camera. In those two bookends the imported CAD environment keeps its authored
pink, dark, and metallic material colors through temporary color-matched
transparent materials;
cyan/orange voxel boxes track the two real robot bounds, so
their positions can be read through the building. Only the robot bounds are
voxelized: the environment is not converted to voxels, and no local wall-voxel
proxy is authored. Because the CAD contains many nested transparent surfaces,
the robot boxes use a screen-preserving, display-only X-ray projection in the
whole-building shots so they cannot be hidden by depth ordering. Their projected
screen position still comes from each robot's real world-space bounds. Between
the bookends the edit uses H100 detail, moving overhead, interior contact, and
post-treatment surface-verification views. The robot boxes are display-only
annotations and never replace CAD collision, transport, the visible irregular
activity mesh, or treatment contact geometry. Blue and orange routes appear only
in moving overhead views. The former lower-right locator inset and the
source-to-H100 line geometry are not composited into the video because they
obscured the close treatment view; transport still integrates every live face.
Camera-mode changes receive six rendered settling steps before capture to avoid
RTX history from the outgoing view. A large `H100 COUNT RATE ... cps` readout is
kept at the upper right and updates every 0.5 s.

The imported CAD remains present in transport and collision. During overhead
bookend shots, the environment's original material bindings and color inputs
remain intact beneath temporary per-material transparent overrides. The
overrides copy each source material's color, metal, and roughness instead of
binding one replacement color across the building. During moving overhead
shots, the outer structure mesh is a faint context shell behind the robot boxes;
interior shots use a stronger translucent render-only shell. An invisible
CAD-aligned support collider bridges one-sided
lower-shell triangles for the free wheeled robot; it does not replace the 995
imported CAD transport geometries. The output `result.json` audits collision
preservation, environment-transparency isolation, robot-box isolation from
physics, the detailed H100
visual, both articulated motions, contact counts, activity balance,
detector-distance preservation, the overhead/interior ratio, and the CC BY 4.0
upstream provenance.

The wall source itself is the same visible, collidable, activity-bearing
irregular mesh used by contact and H100 transport. Two complete passes each
distribute four seconds of physical dwell across the six-lane raster. Each face then fades in
color and opacity from its own residual activity, using the documented nonlinear
display mapping, followed by a dedicated close verification shot. No proxy or
independent cleaning animation is used.
