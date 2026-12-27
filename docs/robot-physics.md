# PhysX countermeasure execution

`IsaacPhysicsRobotController` uses `RigidPrim` velocities for base motion, articulation targets supplied by an IK solver for tool motion, and a USD `FixedJoint` for grasp transport. There is intentionally no transform-teleport fallback in physics mode. Removal succeeds only after a removable object is inside a compatible disposal zone.

`ContactDrivenDecontaminator` accepts treatment only from a live PhysX closest-hit query. It checks collision path, tool-to-surface distance, normal alignment, tool speed, and triangle membership. Accepted exposure updates triangle activity through an uncertain Truth-side efficiency field. Removed activity is either discarded by explicit configuration or transferred to a waste source.

The activity NPZ is atomically replaced and the integer USD `rad:source:activityRevision` is incremented. This invalidates source activity without computing checksums or forcing a geometry retrace. A clean flush does not read or rewrite the file.

## Articulation and IK

The bundled Panda motion-generation URDF and the Ridgeback + Franka
articulation have different joint stops. In Isaac Sim 6.0 the USD lower
bound for joint 4 and upper bound for joint 6 are −3.00 and +3.00 rad.
The stand-alone [Panda specification](https://frankarobotics.github.io/docs/robot_specifications.html)
and Lula URDF permit −3.0718 and +3.7525 rad respectively. Other bounds of
the URDF are tighter. At startup, `RidgebackFrankaController` intersects
the position, velocity and effort limits for each named arm joint with the live
PhysX properties. Lula loads this description from memory. The original
assets, installed solver and simulated stops stay unchanged.

The controller caps drive torques using the tighter of the two limits
(87 N m for the first four joints and 12 N m for the last three in
the test fixture). The planned arm segment follows a quintic with zero
endpoint velocity and acceleration. Its duration bounds the peaks of
the first three derivatives by the speed, acceleration and jerk limits.
These bounds concern the interpolated segment between commanded targets,
while the physical joints also respond to impacts and compliance.
`dof_audit.arm` reports the shared limits, extrema and measured peak rates
on controller steps. During pressure relief a failed retreat stops the
stroke before any new approach. The controller still attempts withdrawal.

The Isaac Sim 6.0 asset can report an approximate small-sphere inertia
for `arm_mount_link` and `endeffector`. The recording runner queries the
effective PhysX link masses and principal moments for those auxiliary
bodies in `body_inertia`. In the eight-operation GUI test the 70 bodies
totaled 203.97 kg. Each of the two auxiliary frames had mass 0.0001 kg
and three moments of 4 × 10⁻⁷ kg m². These are solver placeholders.
Do not infer measured arm inertia or gripping
force from the presence of joint position and effort limits.

`IsaacPhysicsRobotController` accepts an Isaac `Articulation` and an
`InverseKinematicsSolver`. `IsaacLulaIkSolver` is the concrete adapter for Isaac Motion
Generation's Lula and `ArticulationKinematicsSolver`. `move_end_effector()` commands
joint targets through PhysX and terminates only when the USD end-effector frame reaches
the requested pose. `check_reachability()` exposes the same IK solve to scene candidate
generation without moving the robot.

Pick-and-place accepts optional pickup and placement tool poses. When supplied, both
are reached through articulation/IK before the fixed-joint grasp and release. Without
an articulation, the vertical-slice rigid proxy still performs physically stepped base
motion and fixed-joint transport; it never writes the countermeasure object's final
transform directly.

The articulated fixture commands finger closure and checks the hand-to-grasp-frame
distance before creating a fixed joint. Generic service handles are visual geometry
with collision disabled and the prop bodies retain their colliders. The resulting
evidence covers approach, aligned attachment, articulated transport and containment.
Grip-force, slip and payload feasibility require calibrated gripper and load models.

For a high service handle, the controller first checks inverse kinematics for
the point above the handle. If only the higher waypoint is outside reach, it
can move 140 mm inboard for that waypoint and take the last 80 mm vertically.
An unreachable approach or retreat still fails. The measurement vehicle's
counter has a visual bridge, flange and cap attached to the chassis. They
leave the sensor center at 0.72 m and supply no extra inertia or shielding.

## Handling a mobile screen

The four-room comparison retains its original benchmark fixture. Its 50 mm lead
plate attenuates photons, while the rigid assembly has an effective mass of
2.2 kg and a center 0.10 m above the floor. A solid lead plate of those
dimensions would weigh about 175 kg. Two visual supports span the gap to the
base. Neither the supports nor the base contribute to photon attenuation.
The benchmark tests a placement decision under fixed assumptions. It cannot
demonstrate that a Panda can lift this much lead.

Use `--lightweight-screen` with `scripts.run_gui_validation` or
`scripts.run_gui_recording_validation` for a different, mass-consistent
assembly. The 440 × 700 × 0.4 mm lead sheet weighs 1.398 kg. Two feet, two
posts, two cross members and one handle are steel. All eight boxes have the
same dimensions for rendering, collisions, mass and transport. The model uses
11,350 and 7,850 kg/m³ for lead and steel. With the default grasp point this
gives 2.529 kg and a center at (−0.0151, 0, 0.4824) m relative to the root.
PhysX receives the principal axes and moments of the combined inertia tensor.
The sheet is rigid. The fixed-joint grasp omits flexure, grip loss and
fastener strength. Reducing the thickness also reduces attenuation, so the
two screens cannot be compared as if their photon paths were identical.

For the eight-operation handling test, `--portable-cargo` also replaces
the effective-mass drum and block with a hollow sample carrier (2.489 kg)
and a portable three-rail barrier (2.524 kg). Their handles are centered
above the loads. The point emitter is in the void of a steel case with
0.8 mm walls on a four-legged stand. No steel fills the interior. The
benchmark prim paths are retained for targeting. A second stationary case
receives the wiped activity at (−4.60, 3.38, 0.10) m in storage. It clears
the footprint of the delivered carrier. Report this geometry separately
because the original solid drum strongly attenuates the enclosed source.
The fixed joint temporarily disables collisions on the grasped crossbar.
No part of the geometry establishes a real gripping force or payload rating.

## Ridgeback and Franka wall treatment

The articulated decommissioning profile adds a replaceable wiping cartridge to
the Ridgeback and Panda USD assets. The cartridge has a modeled mass of 0.35 kg,
a passive axial slider, and a compliant PhysX contact material. The controller
reads the current pad-to-contamination impulse and divides by the physics step
to obtain normal force. It uses a slow final approach, bounded position
corrections during the raster, and a withdrawal motion. The treatment report
includes peak load, mean load on accepted ticks, slider compression, relief
retreats, load recovery attempts and withdrawal status. A weak target contact
can guide pressure recovery but earns no dwell until the force reaches 3 N.
The visible contamination mesh supplies both contact
and radiation sampling. See the [authoring rules](decontamination-authoring-rules.md).

After a completed withdrawal, the next wipe at the same stationary dock can
reverse the previous raster. Folding the arm for travel at the wall can push
the chassis away from the target. The controller checks the measured base
pose, target and route before skipping that fold. The flags
`continued_at_dock` and `reverse_raster` distinguish that case in each
action record. The controller still approaches the surface, regulates
contact and withdraws on every pass.

## Ridgeback wheel traction

The chassis is a floating PhysX articulation with four motor-driven hubs. Each
hub carries twelve independently rotating, 45-degree barrel rollers with convex
contact geometry and a compliant tread material. The front rocker has a passive
roll joint limited to five degrees in either direction. Body forces and slip
emerge from the roller-to-floor contact pairs. The wheel radius, track and axle
dimensions follow the Clearpath description. Roller geometry, rubber stiffness
and friction and motor effort are simulation parameters.
[Clearpath R100 description](https://github.com/ridgeback/ridgeback/blob/melodic-devel/ridgeback_description/urdf/ridgeback.urdf.xacro).

The roller axles sit on a 64.5 mm pitch radius inside the 75.9 mm wheel radius.
The neighboring axle spacing leaves at least 1.2 mm between the maximum roller
envelopes, including when neighboring rollers spin independently. The combined
hub and rollers use the wheel assembly mass and axle inertia from the Clearpath
description. The inertia distribution within each wheel is an approximation.

The two yellow visual side panels in the imported USD extended about 15 mm
below the simulated undertray. They now end at its lower edge, 20.5 mm above
the chassis origin. The actual gap on the flat floor also depends on tire
deflection and chassis roll. This adjustment is a translation of the two
visuals in the authored scene. It leaves the collision geometry, joint axes,
support forces and source of the original USD asset unchanged. For comparison,
Clearpath lists an [18 mm ground clearance](https://docs.clearpathrobotics.com/docs_robots/indoor_robots/ridgeback/user_manual_ridgeback/).
The four-room recording measures the lowest transformed vertices of each
panel during loaded navigation.

Navigation reads the simulated chassis pose and applies the corresponding hub
velocity targets with finite motor effort. The fixed hub axles and the angled
passive rollers allow lateral motion. For an unladen route leg over 0.22 m, the
chassis turns to face the route and commands forward travel up to 0.40 m/s.
It aligns with the requested working heading near the endpoint. Short
positioning moves and a deliberate retreat can preserve the
starting heading during translation. Those moves use a 0.25 m/s translation
limit and a 0.15 m/s lateral limit. The turn command is limited to 0.50 rad/s.
Wheel-odometry disagreement in translation and yaw reduces the speed and
acceleration limits. At each waypoint, the motors hold their measured hub angles
while the chassis continues to react to external loads. The nominal hub speed
limit corresponds to the 1.1 m/s chassis rating. Record the elapsed steps and
arrival or stall outcome.
Before physics starts, the Ridgeback and the survey robot each receive a
separate spawn pose.
[Ridgeback user manual](https://docs.clearpathrobotics.com/docs_robots/indoor_robots/ridgeback/user_manual_ridgeback/).

For a carried object, the controller reads the body, arm and load bounds from
their live poses after lifting. It checks the route against colliders in the
occupied height band with allowances for pitch, roll, tracking error and load
motion. A PhysX query measures the supporting floor under the raised load's
vehicle. The full yaw envelope must clear obstacles throughout a forward leg
and at its turns. The controller preserves the carrying heading in a narrower
corridor when the translation envelope fits. On both terrain and flat
routes, the controller corrects measured displacement from the checked
pivot during a loaded turn. A crossing of the guarded corridor still stops
the base with the payload held. It keeps the heading over low
floor features and checks the final rotation before driving. When the set-down
point is narrow, the robot can turn in a clear bay and keep the set-down heading
through the checked approach. Loaded travel is
limited to 0.25 m/s and turning to 0.38 rad/s. A tight level corridor can use
the 0.16 m/s envelope with stricter pose tolerances where it clears raised
features. When neither preset can certify the proposed path, the controller
can search for a detour with the actual lifted footprint. Every shortcut and
heading change must still clear the loaded sweep.
If the route does not fit, or the measured pose leaves the checked
envelope, the hub drives brake and the grasp remains attached.

Wheel odometry estimates the twist under a no-slip assumption. A direct slip
measurement uses the contact point velocity from the live roller's linear and
angular velocities, projected onto the floor tangent plane. Floor surface
properties and dwell times belong in a recorded run when comparing traction.

The motion check in `artifacts/gui-validation/ridgeback-wheel-motion` records
body velocity and all four hub rates through a visible L-shaped route, a
heading-preserving lateral correction, a reverse retreat and an articulated
shield placement. The 95th percentile direction error over both forward legs
is 3.8 degrees at measured speeds of at least 0.10 m/s. The short lateral
correction moves 0.145 m and the loaded lateral speed peaks at 0.087 m/s.
These are simulator observations on the declared fixture floor.

### Campus trials

`scripts.build_decommissioning_campus` generates a 288 × 144 m plant site from
the layout seed. It varies each district's density, building footprints and
headings, and equipment sizes. The main road combines a concrete surface with
a low-grip plate for traction comparisons. Permanent curbs, containers and
other equipment constrain the route after the plate. The road enters an
84 × 53 m hall with three rooms. Each internal partition offers two portals
with different approaches around screens, angled skids and cylindrical tanks.
The hall floor joins the road at both ends, and the streamed district geometry
leaves the hall clear. A 12 mm entrance threshold and bevelled cable covers
up to 57 mm high have physical collisions and use wheel contact for traversal.
The raised drain cover, broken concrete slabs and spalled foundations are
obstacles. The drain cover and the 64 mm broken slab author
`rad:navigation:lowObstacle` to block ground routes below the planner's usual
80 mm floor filter. Ground routes use continuous segment intersection against a
body-height band and expanded obstacle bounds. An empty planned route fails
before actuation.

During travel, the controller compares measured chassis progress with the
commanded translation and turning arc. Wheel commands that accumulate 0.75 m
of equivalent travel without progress toward the waypoint lead to braking and
a recorded stall. A moving chassis can keep following the route until arrival.

The shared articulated route controller parks within 50 mm and 0.05 rad of
the commanded pose with low residual chassis speed. Cartesian motion then
uses the measured arm base pose, with separate end-effector, load and
placement checks. The docking envelope accounts for small wheel-ground
position residuals near the waypoint.

If a stopped chassis lies within an inflated obstacle margin, route planning
permits exit through its nearest horizontal face. Pickup planning still
includes the target object's body. The controller reads the target before and
after the approach and aborts before grasping if the body moved over 50 mm.

The layout seed places independently treatable deposits on three actual wall
faces. The transit road and hall also contain irregular radiation sources on
floor runoff, covers, equipment and curved overhead pipework. The pipe sections
use closed hollow steel shells with explicit wall thickness in transport.

Run `python -m scripts.build_decommissioning_campus OUTPUT_DIR --seed 11` with
the simulator's Python environment to generate the USD stage and its streamed
tiles and spot activity maps. Keep those files together when opening the stage.
Record the layout seed, transit endpoints, obstacle contacts, and treatment
results for each spot.

`scripts.run_campus_source_guided_decontamination --transport-cargo` adds a
2.2 kg maintenance case at the hall entrance. One Ridgeback and Franka pick up
the case, cross the 12 mm threshold and 54 mm cable cover on their rollers,
detour around the damaged floor and equipment, and set the case down at the
maintenance bay. The same robot then wipes and withdraws from the wall selected
by the survey. The output records wheel contact by feature, actual chassis
displacement, case placement, pad load and activity balance. The grasp uses a
fixed constraint after gripper closure and alignment.
