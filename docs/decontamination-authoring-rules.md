# Surface-source and decontamination authoring rules

This file is the repository's canonical specification for surface contamination
and its removal. It records the implementation used for the August 6, 2026
reference videos so later work does not regress to a tidy framed rectangle or an
unverified animation.

## Canonical references

The authoritative visual and behavioral references are:

- `scripts/isaac_shield_placement_video.py`, especially
  `author_irregular_drum_surface_source`, and
  `~/Pictures/Research/RadInterAct/manipulator_surface_source_shield_video_20260806/manipulator_surface_source_shield_placement_20s.mp4`.
  The recorded source has 252 active faces selected from 968 candidates.
- `scripts/isaac_surface_decon_validation.py`, especially `activity_field`,
  `create_high_wall_surface_source`, `_high_reach_scan_target`, and
  `render_high_reach_decontamination_video`, and
  `~/Pictures/Research/RadInterAct/high_reach_wall_decontamination_video_20260806/high_reach_wall_decontamination_20s.mp4`.
  The recorded 20-second run reduced activity from 61,772,808.55 Bq to
  6,670,376.89 Bq (89.20% removed).

The absolute video paths are evidence locations on the development machine, not
runtime dependencies. The scripts and the rules below are the portable source of
truth.

## Surface-source construction

1. Sample a dense two-dimensional lattice on the existing host surface. The
   reference implementations use 44 x 22 candidates on the drum and 48 x 28 on
   a flat wall or floor.
2. Form a deterministic scalar deposition field from several offset,
   differently scaled Gaussian lobes plus correlated sinusoidal roughness. A
   single ellipse, rectangle, or manually arranged handful of polygons is not an
   acceptable substitute.
3. Threshold the field, subtract at least one clean hole, and add detached
   droplets or satellite islands. The result must have an asymmetric ragged
   boundary, concavities, internal gaps, and disconnected deposits.
4. Author geometry only for active cells/faces. Inactive candidates must expose
   the underlying wall, floor, vessel, or component; they must not become a
   visible rectangular backing plate.
5. Store activity per active face/cell, proportional to the local field value.
   Color is a muted scientific overlay blended with the host material and varies
   with local activity. The contamination is not a uniformly colored red sign.
6. Keep fixtures separate. A frame is allowed only when it represents real
   equipment required by the scenario, never to outline or tidy the source.
7. The geometry used by contact/raycast decontamination must be the same
   activity-bearing irregular geometry that is rendered. A hidden regular
   collision or activity proxy is forbidden.
8. A generator must be deterministic for a fixed configuration and expose enough
   metadata to audit candidate count, active count, total activity, and the
   irregular-mask method.
9. Runtime radiation sampling must load the activity map with shape/value checks
   and sample the triangles of this same visible mesh. The map must cover every
   and only every triangle of the contamination mesh. No checksum is required;
   centroid, stratified, or detector-adaptive quadrature must
   preserve total activity and original triangle identity. When batching
   triangles, retain inactive faces with zero weight and the original seeded
   draw order. Apply the current USD parent transform to every source sample,
   including rotations and scaling of attached sources. Reuse an unchanged
   activity map only while the file identity, metadata and USD activity
   revision match. Reload an edited or atomically replaced map. A missing
   file or mismatched triangle coverage must fail the step. A hidden regular
   source proxy or a separately sampled bounding rectangle is forbidden.
10. Use `author_wall_contamination` for each wall spot. When placing multiple
    spots, give each mesh its own activity map and register a separate treatment
    handler for its prim path. Verify that treating one spot leaves the others
    unchanged and count all transferred activity in the waste source.
11. For offline photon replay, use `author_intervention_environment` to
    recreate the same 994 visible faces, material solids and shield. Apply the
    recorded activity to the corresponding face indices. Keep the waste in
    the declared collection zone and retain all other emitters. Changing only
    activity can reuse the response matrix. Moving a shield invalidates
    scattering paths, including interactions outside direct sight. Deterministic
    direct contributions may carry across one known edit only for unchanged
    source and detector rows whose entire aperture misses the changed volume.
    Compare a moving plate with a cold calculation at the same poses. An endpoint
    replay supplies no new evidence of contact or controller decisions.
    In a public joint forecast the visible wall is one distributed source.
    Allocate a separate history budget to each distinct point. All recovered
    material of one isotope at the same collection point shares one response
    column regardless of its face of origin.
12. A CAD cut face can hide a solid interior. Locate the detector and source
    on the air side of the visible wall and check support under the robot.
    The public Fukushima building profile uses the west side of the inner
    wall. A valid rendered viewpoint alone does not establish a free pose.

## Decontamination operation

1. Use a continuous boustrophedon/serpentine raster over the contaminated extent,
   as in the six-lane high-wall reference scan. Alternate lane direction and
   choose spacing from the physical tool footprint so the sweep covers the
   irregular field, its holes, and its satellite deposits without converting the
   source to a rectangle. Inset each centerline endpoint by the pad's projected
   half-extent; the pad boundary, rather than an unnecessarily extreme center
   pose, covers the edge of the source.
2. Move the real articulated robot and tool through approach, scan, and retreat
   phases. A visual-only tool animation is insufficient for operational
   validation. Scripted reference renders may use analytical motion, but product
   workflows must retain articulation/IK and physics evidence.
3. Change activity only from verified treatment contact. Enforce surface identity,
   tool-to-surface distance, treatment-axis/normal alignment, maximum surface
   speed, and dwell/exposure. Misses and invalid contacts must not remove
   activity. Sample the full physical pad footprint densely enough for the
   activity-cell pitch; a few center/corner rays are not an area-contact model.
   The articulated dry-contact tool has a colliding pad cartridge on a passive
   25 mm axial slider. Enable the pad collider when the robot selects the tool
   for treatment and disable it for gripper-only operations. An articulated dry
   raster requires the load-sensing pad collider to be configured. During the raster,
   require current-step PhysX normal
   impulse between that collider and the visible activity-bearing mesh. The
   prototype pad requires at least 3 N on the target mesh. Footprint queries
   identify the treated faces within the loaded contact area. Start the probes
   behind the pad face to account for compression and ignore only the pad's own
   collider. Contact with another object cannot authorize surface treatment.
   The controller approaches at a reduced speed and follows Cartesian targets
   at most 50 mm apart on the loaded sweep to limit joint interpolation
   curvature along the wall. Select interpolation ticks from stroke length,
   preserving both the speed limit and a nominal 0.10 m/s mean speed.
   In the controlled speed experiment, set both the mean and peak limits
   explicitly. The 24-tick floor, approach limit, force gates and 0.35 m/s
   treatment cutoff still apply. Report achieved motion from the pose trace.
   At each target it adjusts depth toward an 18 N load. During the stroke or
   dwell, the controller withdraws and retries at a shallower depth when the
   measured slider compression reaches 15 mm or total pad load reaches 38 N.
   After relief, if total load is zero and compression is at most 1 mm, recover
   up to 2 mm of the retreat per target, stopping at the nominal waypoint.
   A pad touching the declared target below 3 N can guide a correction but
   earns no treatment time. If all load is lost after prior contact and
   compression is at most 1 mm, a fresh center ray must confirm the intended
   surface within 6 mm and the allowed incidence before pressing past nominal.
   Positive adjustments beyond nominal are limited to 1.5 mm per segment and
   4 mm in total. Any load from a different collider blocks that increase.
   Recheck the actual force on every tick even after geometric confirmation.
   A relief offset must not leave the tool sweeping in free space indefinitely.
   If the total pad load exceeds 65 N, stop the stroke before crediting that
   tick and attempt withdrawal. Record measured load, travel, pressure relief,
   attempts to recover low pressure and withdrawal. These parameters describe a prototype
   and require hardware calibration for deployment.
4. Use the reference cumulative-exposure model: each contacted cell/triangle
   decays exponentially according to footprint exposure, local efficiency, and
   the material-specific removal-rate constant. The surface must author
   `rad:decon:substrateMaterialId` and `rad:decon:treatmentModelUri`; the runtime
   checks the parameters and rejects a substrate mismatch. Legacy checksum
   attributes are accepted but ignored. Dry-contact rate and efficiency and water-jet
   removal/washability parameters come only from that versioned file. Do not
   duplicate them in robot-control settings or USD attributes. Claims of
   experimentally validated removal performance require an
   `experimentally_calibrated` model. Numerical mechanism and integration studies
   may use the explicitly `synthetic_validation_only` repository fixture, with
   assumed coefficients and the absence of measured calibration stated in their
   results. Give each contacted face one
   speed-adjusted frame of exposure regardless of how many footprint rays hit
   it; ray count is spatial sampling density, not elapsed time. Use the shared
   `effective_contact_exposure_s` model for analytical grids and PhysX contact.
   The authored `rad:decon:minToolDwellS` is mandatory. Persist unique-face
   verified contact in `verified_contact_dwell_s`; no treatment exposure or
   activity removal is allowed before that threshold. On the tick that crosses
   the threshold, only the portion beyond it contributes speed-adjusted
   exposure. This prevents a single transient ray hit from being reported as
   treatment while keeping ray density independent of elapsed time. Removed
   activity must be transferred to the configured waste sink when that mode is
   enabled.
5. Update the overlay from remaining per-face activity during treatment. Author
   the host color on the activity-bearing mesh as
   `rad:decon:hostDisplayColor`, then derive both color and opacity from the same
   live residual fraction. The Isaac contact renderer uses monotonic nonlinear
   display curves (`residual**2.40` for the contaminated-color mix and the
   normalized residual above 10%, raised to `2.20`, for opacity) so meaningful
   partial removal is visible in a recorded view. This transfer function changes
   presentation only: it must not feed contact, transport, activity, coverage,
   or success. Fade toward the host material and hide a face only below the
   documented residual threshold; the reference renderer uses 10% of initial
   local activity.
6. Success requires physical tool motion, accepted contacts, reduced total
   activity, and meaningful coverage of the active irregular source. Merely
   touching one triangle is not a successful request to decontaminate the whole
   source.
7. Record at minimum: initial/final/removed activity, removed fraction, accepted
   and rejected contacts, treated face indices or coverage, waypoint errors, tool
   path length, robot/navigation audit, and collateral-object displacement.
   Also record the minimum dwell, dwell-qualified faces, and still-pending faces
   so accepted contact cannot be confused with completed treatment. Record the
   activity balance error computed from initial surface activity, cumulative
   recontamination, remaining surface activity, and activity transferred to the
   explicit waste source; the paper runner rejects a dry-treatment record that
   omits this balance.
8. Preserve the full approach -> raster treatment -> retreat sequence and verify
   that navigation and manipulation do not move unrelated drums, shields, or
   obstacles.
   The Ridgeback drives through its wheel joints and live roller-to-floor
   contacts. Approach poses are measured on its floating chassis. When the
   robot parks for a wall scan, the wheel drives brake the hubs while the pad
   and wall continue to interact through PhysX.
   The GUI wall scenario plans a 0.75 m chassis-origin standoff to keep the
   Panda away from full extension. Check clearance and the reach to all rows
   when placing the work surface in a different environment.
   If the chassis settles under load, recompute the wrist target against the
   current chassis pose. Apply bounded corrections along the wall while the
   normal-load controller regulates pressure.
   In a multi-spot route, plan from the live chassis origin. After withdrawal,
   stow the arm and back the vehicle clear of the serviced wall before routing
   around it to the next spot.
   When a mission includes cargo delivery, keep the dry pad disabled during
   manipulation. Use the measured raised load and arm envelope for any loaded
   turn. Preserve the checked carrying heading over shallow floor transitions,
   and route around marked low obstacles. Complete placement and withdraw the
   gripper before enabling the wiping tool on the same robot.
9. Water treatment must intersect the same visible activity-bearing triangles
   used by radiation sampling. A ray through an irregular-field hole performs no
   treatment. Cone coverage is evaluated on those triangle centroids and areas,
   and the runtime must report contacted face IDs, standoff, incidence, water
   use, recovered volume, activity removed/captured/redeposited/run off, and both
   activity and water balance errors. Captured wastewater becomes a source in
   visible shielded storage; activity not retained on the surface becomes an
   explicit in-scene runoff source so later measurements include it.
   Dry-contact and water-jet implementations must register under distinct
   `(surface_path, treatment_method)` keys. An action requesting `water_jet`
   must never fall back to a dry-contact implementation (or vice versa). The
   articulated raster may use their shared treatment-tick contract, but water
   results additionally retain applied/recovered/retained/discharged volumes
   and activity/water balances. Reserve the action's declared clean-water and
   wastewater limits before motion, then debit mission resources from measured
   applied and recovered volumes after successful execution.
10. Natural-language multi-pass requests must remain bounded. A single logical
   decontamination step may request at most five complete passes and may stop
   early only from host-computed public metrics: cumulative remaining or removed
   activity relative to the first pass baseline, or treated
   active-face coverage. Every pass must independently re-resolve feasibility
   and execute the complete approach -> irregular-surface raster -> retreat
   sequence. The LLM must never declare that a threshold was reached, and an
   unmet threshold at the attempt limit must be reported to the operator rather
   than silently presented as success.
11. Time-resolved acquisition during treatment commits the live per-face
    activity sidecar before synchronizing radiation. Increment the integer USD
    `rad:source:activityRevision` after a changed sidecar is saved so listeners
    invalidate activity without hashing or forcing a geometry retrace.
    The source and waste must reflect the same completed physics
    tick. Sample after the treatment callback, or before the next physical step;
    a renderer callback must not determine acquisition timing. Contact-qualified
    dwell and actual tool/shield poses share the observation's simulation clock.
    Sampling and NPZ persistence do not add treatment exposure. Treatment
    efficiency realizations use the declared experiment seed. The quantitative
    integration error is checked by reducing the physical sampling interval.
12. Experimental feedback policies receive observed counts, integration times,
    and declared detector identities only. Neither ground-truth remaining
    activity nor a post-action expected response may select the next operation.
    Fixed and feedback policies share predeclared action, measurement, work-time,
    and material budgets. Physical execution time, including unsuccessful
    attempts, is charged from the simulation clock; overruns remain visible.
    Synthetic-model experiments verify these mechanisms and must not be
    presented as experimentally calibrated decontamination performance.
13. A synthetic model may record `parameter_definition_date` in place of a
    measurement date; this never qualifies it as experimentally calibrated.
    Calibrated models still require `measured_date`. Sampling defaults to each
    60 Hz physics tick as the declared trajectory reference. Coarser acquisition
    intervals must be assessed against the current transport implementation;
    pre-fix artifacts from fully internal source-detector segments must not be
    used to justify a sampling-accuracy claim. USD membership may be indexed,
    but every numeric state remains live and composition/schema edits invalidate
    membership before acquisition.
14. Joint intervention inference consumes disjoint public count windows and
    measured per-face treatment exposure. Hypothetical source/efficiency states
    must conserve activity into waste and use an isolated radiation scene.
    Private true activity, removal efficiency, and execution realizations may
    appear in offline evaluation only. A finite hypothesis experiment is not
    evidence of continuous SMC/RJ inference or empirical calibration.

## Operator monitoring visualization

1. The viewport may draw a planned base route, the physical tool's planned
   raster centerline, a target marker, robot beacons, and detector measurement
   positions as operator guidance. These overlays are annotations only and must
   never be used as collision, contact, activity, coverage, or success geometry.
2. Planned and treated decontamination areas must remain visibly distinct. The
   path is the planned sweep; the treated result is the live per-face fade on
   the same irregular activity-bearing mesh accepted by contact validation.
   Never show a regular rectangular coverage proxy, hidden or visible, in place
   of those real faces.
3. Coverage and progress shown in the operator bar must come from controller
   events and the contact report. `coverage_fraction` remains the fraction of
   actual active irregular faces treated, not the fraction of a raster bounding
   rectangle traversed. A partially completed action retains its own state in
   the monitor instead of forcing 100% progress.
4. The automatic work camera may frame both tool and surface, but it must not
   modify surface geometry, collision, activity, waypoint reachability, contact
   thresholds, or treatment results. It switches once when the controller
   enters the treatment phase; operator camera input cancels automatic tracking.
5. Radiation paths used to explain a detector reading must be derived one-way
   from the exact per-source incident-fluence contributions submitted to that
   detector response on the same simulation tick. When the viewport shows only
   a subset, sample without replacement in proportion to those contributions,
   use a fixed documented seed, and record the selected source identities and
   their share of total incident fluence. Path count and styling may encode the
   live fluence, but viewport geometry, camera state, frame rate, and sampling
   must never feed back into transport or detector response.
6. Robot position, heading, labels, minimap and tracking cameras use the moving
   physical base frame, not an organizational root Xform. Bounds still cover the
   full robot hierarchy. The overview unions every authored facility section.
   A disabled legacy contamination fixture must be invisible and absent from
   monitor markers; the active irregular source remains the visible contact and
   radiation geometry. Missing tracking frames are explicit monitor errors.
7. Overview distance is computed from all facility-bound corners, the camera's
   actual aperture/focal length and viewport aspect ratio. A fixed multiple of
   scene span is insufficient and must not crop remote rooms at wide aspects.
8. Third-person follow and work cameras check visibility against the actual
   PhysX collision scene. When a wall or ceiling obscures the robot or tool,
   try elevated views and closer positions around the same focus. Retain a
   clear viewpoint until it becomes obstructed. Camera recovery
   changes no collision or visibility attributes on scene objects. Onboard
   views retain the physical camera viewpoint, including real obstructions.
   Check both sides of the moving wheelbase as well as its center at doors.
   Test the interpolated eye against the current scene. Limit focal length by
   projecting the moving hierarchy bounds through the current aperture and
   viewport aspect. Leave room under the wheels and above the arm. Zoom out
   immediately and ease back in as clearance returns.
   Keep the active robot's outline on the overview and free camera only.
   The close-up must show the arm and wheels unobscured by the outline.
   Preserve all robot entries on the minimap and in the tracking log.
   Elevate floor guidance only. Draw a wrist raster at the three-dimensional
   waypoint heights issued to the controller. Clear completed strokes on
   withdrawal and keep the surface fade independent of the path overlay.
   For a nearby carried or released object include its live bounds when
   choosing a lens and a viewpoint. A ray that terminates at the object's
   visible face may confirm the payload's line of sight only. The operator
   camera has a 30 mm near plane in the metre-scale scene. A visible ray
   alone does not suffice if the whole robot cannot fit in the image.
9. The operator summary shows the most recent complete public observation,
   prioritizing the work and storage monitors. Keep zero counts and the
   acquisition duration visible. Do not blend windows or display predicted
   rates as measured counts. Recording sessions may temporarily collapse the
   content, console and property panes. Restore their visibility at shutdown.
   A move to a measurement station only navigates. In a bound scene the
   measure button must run the workflow's physical acquisition, debit the
   requested duration exactly once and expose only public observations
   to estimation. Invalidate a pending observation on robot motion. The
   visible command sequence must separately acquire and estimate at both
   destinations and retain the fresh measurement times after each action.
10. Visible method demonstrations must also repaint during acquisition-only
   dwell periods. Otherwise a completed action can remain labelled as active
   for an entire observation window despite a correct internal monitor state.
   Promote rendering on already scheduled physics ticks; never add physics
   steps merely to refresh the GUI. The joint-method entry point renders at
   least once per six existing ticks and records that cadence. Verify the
   completion label in an actual recording as well as checking tracking-error
   flags; absent render callbacks cannot report their own missing updates.
   Interactive operation requests a redraw every two 60 Hz physics ticks,
   including observation windows. It retains the same physics and sampling
   steps while reducing the number of viewport renders.

## Complex validation environment

The facility in this section belongs to the standalone `vertical-slice`
environment. It must not be silently authored over an imported CAD, point
cloud, or other catalog environment. External environments keep their own
visible/collision geometry and use named catalog spawn anchors for robots,
work surfaces, and inspection cameras. A decontamination overlay placed in an
external environment must still lie on the visible host CAD surface and retain
the exact rendered/contact/activity geometry required above.

1. Product GUI validation uses the deterministic layout returned by
   `decommissioning_facility_layout`: the original cell, remote decontamination
   room, reactor service room, and shield-staging room are connected by three
   declared corridor segments. Do not collapse this validation scene back to a
   single room or a straight two-room demonstration.
2. Author at least ten fixed, individually identified decommissioning obstacles
   or equipment assemblies, including process, maintenance, waste, and service
   equipment. Their room, type, and stable equipment ID must remain available as
   public facility metadata so GUI artifacts can audit the environment without
   depending on display names.
3. Keep the primary decontamination and staging service centerlines clear. The
   pure layout regression uses a 0.65 m minimum planar clearance from declared
   walls and equipment, exceeding the current 0.55 m mobile-planner clearance.
   Added visual complexity must not make a required robot route physically
   impossible or rely on collision-disabled obstacles.
4. The remote room's east wall and the irregular activity-bearing mesh retain
   the same visible collision/contact geometry described above. Additional rooms
   and fixtures must not introduce a regular activity proxy or replace the
   canonical irregular source.
5. A staged secondary physical shield may be present in the shield-staging room,
   but it must have a distinct inventory identity and must not alter or obstruct
   the existing primary shield's pickup, placement, or correction routes.
6. The primary shield's single service handle is authored on its west face.
   The robot may turn during transport when the swept load and the route to
   the final heading are clear. Placement uses the matching yaw-zero,
   handle-side approach. The remote-room service
   alcove keeps the 25% placement base and the return route to the 65% placement
   clear. An opposite approach needs a verified grasp frame and clearance
   between the chassis, arm and payload.
   Give the plate a positive `rad:shield:thicknessM` for its normal-incidence
   preview. Use the same material boxes for mass, inertia, collision and
   photon transport in the [framed sheet](robot-physics.md#handling-a-mobile-screen).
   Keep the 50 mm benchmark's effective mass distinct from the sheet assembly.

7. A source-directed shield candidate uses the geometric center of the public
   source template with the largest total estimated activity. Selecting the
   strongest individual quadrature point incorrectly favors point sources over
   distributed fields and makes placement depend on triangle order. Collision
   and grasp feasibility remain mandatory for every placement and correction.
   When the selected shield is known, refresh its placement choices against
   the current scene. Keep the same identity if placement becomes a move.
   Within a planning pass a detour can be shared only when both endpoints
   and the complete expanded obstacle bounds match. Return independent
   waypoint arrays. Reset saved routes with the collision bounds before
   the next pass. Batching corner tests preserves obstacle order, navigation
   height and the first representative of points within 1 micrometre.
   Treat service poses separately to retain the departure clearance check.
   Use the measured chassis origin for both the pickup feasibility query
   and the route sent for execution. Use the arm mount for height and IK.
   A carry starts from the planned pickup base position and is checked
   again against measured robot and payload poses once the load is raised.
8. Returning the measurement robot home requires a new route from its current
   physical pose through the current collision scene. Never reuse the reverse
   of an earlier outbound path after another station visit or an intervention.
9. Use the intersection of the loaded articulation and named IK joint limits
   before solving the arm path. Clipping a solved wrist command at a physical
   stop can produce substantial lateral pad motion during pressure relief.
   Confirm the retreat pose as well as the reduced load before reapproaching.
10. The portable fixture has a dedicated wipe receiver and a separate parking
    pose for its hollow sample carrier. Keep both activities in the scene
    through the last measurement. Use their actual material geometry and
    record the two source positions separately.
    In the scripted handling demonstration, fit a possible point contribution
    at the midpoint of the two observable end panels of the carrier. Update
    this hypothesis after every move, independently of whether the case
    contains activity. Never use an emitter pose, flag or concentration to
    create or adjust this public candidate. It must never generate counts or
    become a treatment target. The portable count-policy experiment uses a
    separately declared stationary bay. Keep that prior fixed throughout.
11. Consecutive dry-contact passes on the same surface may start at the
    cleared end of the previous raster. Require a successful withdrawal, the
    same target position and heading, a single stationary route point, no
    intervening motion and a base within 50 mm of the target. Compare the
    current pose with the measured pose after withdrawal. Allow up to 25 mm
    translation and 0.025 rad rotation. Otherwise use the regular stow and
    approach. Reverse the traversal on alternating stationary passes. This
    avoids folding the arm against the wall while preserving the physical
    approach, force, dwell, coverage and withdrawal tests for every pass.
12. Respect USD winding and omit hole faces from ordinary sheet queries.
    For an activity-bearing mesh, remove the missing cells from topology
    before numbering triangles. Reject authored `holeIndices` in emission,
    dry contact and water treatment. Compacting only one representation
    assigns activity to the wrong PhysX face. A solid
    attenuator needs explicit closed boundaries around a physical aperture.
    Never fill USD hole faces as if they contained material. Synchronize
    geometry between measurements. Discard any spectrum assembled across a
    geometry change, including a change between two emission lines.
13. A measured treatment on the generic Fukushima CAD requires its own
    catalogued survey positions and a physical receiver. Add the six walls
    of the steel case without importing any of the four-room facility.
    Retain the CAD in collision and photon transport throughout. Acquire
    the mobile and fixed counters before and after the articulated action.
    Fit only the public observations, then compare the results with the
    surface and wipe inventories. A surface-only visualization cannot
    establish a reduction in the combined detector response.
    Illuminate the task from clear points in the lower room. Author viewer
    lights on the session layer and keep them out of radiation and contact.
    Check visible detail in the captured viewport as well as pose tracking.
14. Use the same local Poisson covariance in the public display and
    planning. Scale response columns before determining rank. Never cap
    uncertainty with a fixed diagonal in Bq units. Mark indistinguishable
    templates as unresolved. A finite covariance on the identifiable
    subspace does not bound the missing directions. Omit
    a symmetric uncertainty bar at a zero bound. The fitted activity assumes
    public positions, response and background, and carries no position error
    estimate or instrument calibration.

## Live checks with photon scattering

If a raised load cannot follow the nominal path at either terrain or level
clearance, allow a local A* search at level-floor speed. Use the measured
load and robot parts, the actual pickup position, and the original placement
position and yaw. Check every proposed shortcut against continuous swept
bounds. The regular turn check, live posture and load guards and placement
tolerance still apply. If no route is clear, stop with the payload retained.
On a flat loaded approach, a final lateral correction may stall just outside
the arrival tolerance. Increase the wheel speed request progressively only
when the chassis is nearly still and wheel odometry indicates low slip.
Maintain motor torque, acceleration and speed limits. Preserve the same
arrival criterion and stop after unproductive wheel commands.
For the visible operation sequence, sample all four measured hub rates
and the measured chassis twist before each velocity command. Use the same
body frame for the encoder-derived twist and PhysX readings. Pass copies
to the recorder and report discrepancies in m/s and rad/s separately.
At the same samples read the four hub and 48 passive roller joint angles.
Compare integrated wheel odometry with motion in the instantaneous body
frame only on consecutive ticks with the same load. Keep sampled angular
velocity, angle increments and chassis travel separate. A disagreement
cannot establish the slip at a roller contact point.
During carrying, keep the loaded leg type on the progress strip and
distinguish a chassis waypoint from the planned object position. Prefer
an unobstructed oblique view that shows the raised load beside the arm.
Keep the physically clear fallback when a passage limits the view.
During travel, wait for 0.35 m of continuously clear base displacement
before returning to a preferred trailing view. A pause or a glimpse
through a narrow opening cannot trigger a return. If the active view
becomes obstructed, change immediately and prefer a nearby clear
oblique viewpoint. Check the frame and all sight lines as before.
Clip close-up route guidance to the rendered image. Keep the full route on
the mini-map and do not connect separate visible pieces across a hidden turn.
Check handle approach and placement against the actual arm base pose.
When the high waypoint is unreachable, retain the full clearance height
140 mm toward the base and enter the last 80 mm vertically over the handle.
Both points must have a valid inverse kinematics solution. Preserve the
grasp target, stand-off and attachment tolerance. Record a failed withdrawal
as a failed operation even when the object itself settled correctly.

Record the photon model, histories, transport seed and counting seed with
each run. A multiple-scatter result must include actual native collision
histories and receiver scores. A direct-only run instead requires native ray
traces. The matched `uncollided` control uses the same probe aperture, air,
solids, density precedence and cross sections as the scattering model.
Require nonzero probe scores and zero launched histories and collisions.
All modes use the same contact, inventory and operation failure checks.
Keep the transport seed fixed when comparing counting seeds.
Record nonzero `rayleigh_samples` and any launch or depth bias. Compare
their single-update variability at a common budget separately from errors
of averaged predictions. The aperture and phase proposals affect variance
and require a finite probe when `rayleigh_samples` is positive.
For paired pose or sensor-response studies, `paired_aperture: true`
assigns aperture directions within each photon history. It requires a
finite probe. Record the setting and keep the same source order, budget
and seed within each pair. Compare primary rates before dead time. A
change in the total rate also changes the recorded primary component.
Do not splice observations from two sampling schemes into one trial.
Hold each material's density fixed when comparing matched direct and
multiple-scatter controls. After a failed native edit invalidate cached
paths and require a successful rebuild before scoring the revised scene.
Ordinary pose updates should poll rigid bodies, respond to changes in
ancestor transforms, and leave unrelated stationary geometry untouched.

For adaptive comparisons at fixed probes, keep the realized face indices,
source weights, receiver position and released shield pose in each stationary
state. Reweighting is valid only for the same emitting positions and geometry.
Pair streams within each batch and use independent batches for uncertainty.
Select further probes from the simulator's predictions alone. Exclude Geant4
scores and observed counts from allocation. Extra histories must leave the
original counting stream, the pad inventory and the operation outcome intact.
See [adaptive changes at fixed stations](radiation_model.md#adaptive-changes-at-fixed-stations).

In the four-room count comparison, keep both 20 s observations (work area
and storage) before intervention and after each action. Select the feedback
operation type from the work-area counts alone. Determine the candidate
plate pose from the separate public source fit using all six detectors,
including the storage monitor. Save the counts used for the fit, inferred
activities, intended and settled plate coordinates, feedback choices,
observed ratios, actual contacts and 18 evaluation rates separately. Include
failed operations in the denominator. Keep the count comparison separate
from the four-detector planner, which uses its own public hypotheses.
The benchmark target is 0.80 of the initial gross rate at R. A sensitivity
run can set `--remaining-rate-target` before the survey. Keep the declared
target in every decision and in the final readout. Use the same inclusive
test at both times. When the durations match, divide counts directly so
rounding two rates cannot change an exact tie. Keep different targets
separate when pooling results. For an action-order comparison with the
same input counts, check every channel through the first verification.
In a paired sensitivity check compute one change per full-scene stream.
Use the same station order and weights, count the planned thresholds
and looks, and leave a numerically unresolved sign open. This diagnostic
uses expected rates outside control. A single noisy survey is a separate
experiment.

The optional `separate_line_streams` setting derives draws from energy
and root seed. Keep the same draws for a given line across poses, preserve
each photon yield, and apply electronics only after combining all lines.
Record the setting with the run. Do not mix these draws into an earlier
fixed-seed trial.

For the new roller-base comparison use `--uncapped-work`. Match three
actions, treatment medium, shield resources and four 20 s observations.
Report elapsed simulated work, including transport, and how often the
historical 300 s allowance was exceeded. Keep the original 300 s test
separate and strict. A failed action remains a failure regardless of time.

For an axisymmetric instrument declare the outward local front in its
response profile. Transform that axis with the live parent pose at every
measurement. Use the same angular table, orientation and pulse grouping
in the public fit and in the sensor. Retain receiver axes in the evaluator
samples while keeping hidden activity private. Freeze both positions and
orientations in any fixed comparison. Keep the uniform front-response
control separate from the rotating instrument. An angular response from
a different instrument is a sensitivity test and cannot calibrate the robot.

When fitting sources over a moving measurement, integrate the known
per-Bq templates over the same physical window as the observations.
Apply the detector electronics to the combined pre-electronic rates at
each time sample. Keep the public source basis fixed over the fitted
window. Store steering counts by pulse bin. A second, independent
one-second acquisition provides evaluator evidence and cannot substitute
for a twenty-second steering observation. Retain partial observations
when a final acquisition step fails and mark the operation unsuccessful.

Only the scripted carrier demonstration pools disjoint windows with
the same ordered public candidates and declared constant activities.
Declare the wipe receiver at the start of the treatment command before
any contact. It is a public candidate even when recovery is zero. Record
the end of the physical operation separately from the end of verification,
and match the time interval of every fitted counter to the acquisition.
Track the case midpoint after relocation and storage. Both moves retain
the emitting contents in this scene. Start a new fit at the wipe, before
the first post-treatment acquisition. Keep a separate response, time
integration and electronics correction for each observation. Report how
many windows the fit used and the residuals of the latest window. For a
held-out detector comparison exclude that detector from every window of
the fit. Do not pool the count-policy trials or feed true inventories,
surface maps, or later observations into an earlier fit.
For a proposed survey move rotate the offset and detector axis according
to the last approach segment. Use the achieved axis for later estimates
and the same reference orientation for every fixed-route comparison.
When repeating a physical fixture with new counting noise, hold the
treatment draw, source sampling and placement perturbation under the
declared fixture seed. Change only the counting stream. Actual movement
and transfer can diverge after the first count-dependent decision.

For a common-isotope comparison, set the spectrum in the USD session before
constructing the radiation simulator. Keep the irregular deposit, holder,
hidden-source status and physical activity unchanged. The first generated
waste point must inherit the wall's isotope. Check the emitter identities
at every fixed comparison state. For a multi-line emitter, the counter and
its public likelihood use photons per decay at every line. Add the rates
before applying the electronics once. A preview uses the public detector
templates and fitted strengths, including any stationary nuisance term.
Apply the candidate's nominal factor only to the affected source. Use
the same material data as the selected photon model for the idealized
shield factor. For dry transfer to storage include a one-Bq response at
the declared wipe receiver and transfer the predicted loss there. Never
map unmatched public candidates or private activities onto an actionable
surface. Post-action counts and updated poses supersede the preview.

The visible four-detector planning demo also measures elapsed work without
a time cap. Preserve the action, observation and decontamination budgets
and the explicit time cost. Reuse a route score only within one decision
for identical actuator targets, attached source position and per-face
exposure. Reuse kernels only at identical public geometry revision, observed
and proposed poses, source positions and detectors. A planning refresh
must never advance the physics clock or introduce a measurement.
In the last decision slot, score each first action with the stop option.
An additional physical action cannot fit the remaining budget. Its omission
must preserve the candidate losses, information measure, tie order and
selection under the same posterior and virtual-observation seed.

For paired count-policy recordings, pass the same private disturbance,
treatment model and physical seed to scene creation as in the benchmark.
Keep the estimator blind to the extra emitter and the treatment draws.
Compare both reported operation choices and actual placement coordinates.
Different activity estimates can move the plate without changing the
order of operations.

Keep the protected station P visible beside the observed work and waste
counts when all three are present. During placement, identify the selected
public target and label the commanded XY location as planned. Never
substitute the controller disturbance, an achieved pose or a hidden source
for this preview.

At the end of the count policy compare the first and last **public**
observations by detector path. Display the threshold verdict for R beside
the changes at W and P. Use actual acquisition durations and report a
zero baseline as undefined. The joint counting limits describe the three
prespecified stations within this run. They do not enter control or change
the success criterion. Never substitute simulated rates for missing counts.

For an inference comparison, keep scattering in all detector counts
and substitute the matched uncollided kernel in the public unit responses
used for fitting and candidate forecasts. Keep the count policy's first
feasible choice independent of those forecasts. Preserve the finite
aperture, cross sections, detector motion,
background, dead time and Poisson draws. Compare both steering windows
through the first wipe and the resulting 994 face activities before
attributing a placement difference to the fit. Measurements after the
robot chooses different actions are conditional on the resulting scene.

For a visible demonstration, start recording the simulator window before
releasing the first action. Retain the measured phase times, actual camera
modes, tracking errors and motion evidence. A successful command sequence
does not establish that the recorded robot was visible. Check the video
against those times. Replaying archived endpoints cannot replace a live
measurement, decision, contact or video.
Use one complete public window for both the counter summary and the
detector list. When an operation acquires a verification window, refresh
the live measurement export as well. A partial reading or an older station
visit must not replace the most recent completed observation. A loaded
report may replace the readout but cannot expose an unrelated live export.
Apply this rule to manual acquisition, CAD and count-driven workflows.

## Contact and post-action measurement study

The optional dry mode `carry_to_waste` keeps removed activity on a point
20 mm behind the actual contact face, including during free flight. In the
[mechanical exchange example](../examples/pad_exchange), each cartridge
is a separate rigid body. The driven cover must reach its open stop. Check
the coupling pose before removing its joint. Require all corners of the
cartridge envelope inside the assigned opening, contact impulses against
its own floor, and 18 consecutive quiet physics steps before transferring
any inventory. A closed lid, missed release, rim strike without seating or
interrupted drop must leave the activity on the cartridge. The stored
emitter stays in that same physical frame. The other cartridge must pass
alignment and lift checks before enabling a second contact pass.

Use the same station in interactive treatment, CAD validation and the
matched facility missions. Arm height and aperture proximity cannot
transfer an inventory. Retain material by default on the actual tool.
Instant credit and discard are explicit controls for isolated calculations. Never fall back to them on
a failed delivery. Initialize the held and stored point of each pad
before the first observation. Keep them on its rigid frame and give
each emitter a disjoint launch range. Do not create a second copy at a
fixed case center. Preserve the per-pad inventory and lid displacement
in recorded states. The solid steel cover uses its actual volume and
density for its mass (27.36 kg) and principal moments.

The articulated service key has a simulated mechanical latch. Align the
open jaws within 4 mm before closing, measure the aperture and require
both fingers to load the handle for at least three consecutive steps.
Use the measured attachment transform. Check the live joint, the enabled flag
and the payload target while driving and before release. On loss, stop and
report the payload as lost. A missed jaw, sole proximity or a
commanded closure must not lift anything. Leave the handle available for
contacts with the room. Release without resetting linear or angular
velocity. Test support, low motion and orientation over the final 12
steps separately from position and arm withdrawal. A displaced but
stable plate retains its measured pose for transport. Use full containment
and sustained support for disposal. Never disable a source in midair.

For the held-out panels, a commanded raster or target is never evidence of
contact or of final pose. Reweighting a measured exposure map is valid only
for exogenous source weights that cannot change the commanded motion or
the contact mechanics. Count such contrasts separately from robot runs.
In the transport ablations, direct-only *reuse* still computes all scattering.
Require matching per-bin outputs, including across rotations and joint edits.

## Controlled studies of contact resolution and scene changes

The opt-in experiments in [the extended study](../validation/isonees/extension/README.md)
use the existing visible deposit, actuator, load, speed and dwell checks.

* On the wall, conserve activity in each parent cell when splitting a
  contaminated cell. Aggregating four parents into a coarse cell can enlarge
  the support. Report this explicitly. Report the nominal area of the active
  cells in surface coordinates so that overlapping render margins are not
  counted twice. Keep the actual triangle IDs and centroid emission sites.
* An optional sampler projects the active triangles' geometric centroids
  onto the current working rectangle of the pad. Its rays still have to
  hit the visible surface first. Trial commands cannot use activity weights.
  A replay of a fixed pose and pressure history is a separate planar
  sensitivity calculation. It cannot certify new physical contacts.
* Lock the stroke commands after the pilot. Retain failed runs and the
  unmatched totals. Record the inventory and the final rate separately.
  A new removal efficiency on a shared path is not a new trajectory.
  For curved deposits map the same surface coordinates onto the tank and use
  the resulting geometry for emission and contact.
* In the pad study, assign each recorded transfer once at its measured
  contact pose. Move the retained inventory with the pad until release.
  The point, distributed and hardware comparisons are alternate transport
  models of the same motion. Keep assumed masses, materials and source depths
  visible in the interpretation. Report transfer to the wall, wheels or
  floor as conditional scenarios with an explicit activity balance.
  At the final delivery pose, keep the waste point unchanged when adding
  the steel receiver. Vary the fill height in a separate comparison.
* For approach variants, hold the wipe targets, sampling and speed fixed.
  Preserve both sides of every pairing and report departures from the
  planned removal tolerance. For a survey chassis sensitivity study,
  transform the equivalent material with the measured chassis pose on the
  original detector clock. Reproduce the bare response before comparing
  it to the response with the added material.
* For large static, unapproximated triangle colliders, bound the triangles
  within the vertical sweep individually. A building's enclosing box can
  contain open rooms. Preserve the chassis, load, braking and turn margins.
  Keep the conservative outer bounds for collision hulls and unsupported
  geometry. A failed release or departure must remain distinguishable from
  successful placement.
* The recovery experiments use the actual public count or a rejected release
  to choose the next action. Preserve both measurements, the single retry
  limit and the result. For mixed nuclides, treat the two deposits and
  receivers separately, fold spectral bins through shared dead time and
  withhold the evaluation probes from all fitted choices.

## Matched multisite executions

Use the two physical bays for both passes. Define the screen transect
from the first tray at a nominal emission height of 0.425 m before the
run. Keep station positions fixed throughout. For the static Geant4
comparison, check displacement of frame corners over each survey against
10 micrometres (one fortieth of the facing thickness). Quaternions are
unitless and their signs can flip without any motion. Preserve stopped
states and flag them separately. During final docking a small wheel stall
may trigger one axial backoff and retry with unchanged tolerances. Keep
the missed goal and actual recovery in the trace.

For commissioning run `validation/isonees/handling_checks.py` with
`nominal`, `open`, `one_jaw`, `offset`, `drop`, `tip` and `blocked`. The drop
fault opens the jaws after loss of the latch at travel height. Test the
resulting fall and the retained-load flag. Use
`multisite_mission.py --pilot --gui` for A, F, B and C. Confirm the
fixed-point surveys and the actual stage, including occlusion from
walls and pipes, before launching the matched runs.

In the final survey, a spatial control may reweight both loads at the
first measured position, with all other sources and materials unchanged.
Apply the detector response and dead time to each total before differencing.
This control must never write to the live stage or the ledger.

For a single wipe, use the selected stage. In the ordinary vertical slice,
compose the remote rooms and enter along the reserved corridor. Make the
last pivot west of the service drum and approach the receiver head-on.
A deposit accompanied by motion of a bystander object fails the test.
On the imported building use its original anchors and collision geometry.
A missed receiver approach within 60 mm and 0.12 rad may trigger one
180 mm wheel-driven backoff after a stall. The same 25 mm target applies
on both attempts.

For a GUI replay record the visible USD primitives and their rigid frames
at the start, then capture the live camera, poses and per-face activity on
the same clock. Use the same execution for the rendered movie. Only optical
shading, lighting and sampling may differ. Never dress the scene, add
obstacles, hide objects or adjust paths or source positions for the movie.
Resolve additional surface maps relative to the authored stage.

* In `validation/isonees/multisite_mission.py`, express the six scan lanes
  and the pad normal in the work face's local frame. The tilted service wall
  and the curved vessel use the actual ragged source triangles as colliders.
  The vessel scan follows the tangent frame. Do not flatten the source.
  Keep the same synthetic treatment parameters for the three substrates.
* For a paired disturbance, alter wrist targets before the physics step.
  A 6 mm withdrawal affects the first two lanes of sweep one. A separate
  placement test moves the still-grasped wrist 95 mm in world y before
  release. Keep the nominal plate goal and the existing settlement test.
  Never override a pose, face activity, contact, or transfer after the fact.
* Preserve the 35% contacted-face gate, positive removal, successful
  withdrawal, and all receiver checks. At fine docking the wheels can
  stick just outside the yaw tolerance. Increase yaw effort only for a
  nearly stationary, unladen chassis and hubs already at the required
  position. A slipping wheel must never earn progress. A short wheel-driven
  re-approach is allowed once on a near miss at the work face. Retain the
  original error, both attempts and all stall, acceleration and speed limits.
* This is a fixed sequence of two wipes and two deposits separated by
  screen placement. Keep the same dwell ledger, settled screen and case
  inventory throughout. Record all completed windows and the terminal
  state on failure. Do not substitute a successful run for a failed one.
  Compare fixed stations at the same coordinates and times. The moving
  survey vehicle has its own position record, separate from fixed stations.
* The four-room GUI records the same nominal mission on the physics clock.
  Redraw without stepping physics. Paint marks belong to the rotating hubs,
  floor marks to the fixed room. Neither takes part in contact or transport.
  Align the two non-colliding yellow panels of the imported base with its
  undertray. A shield approaching the floor after loaded travel is in the
  set-down phase until release and withdrawal finish. Do not infer a new
  pickup from low height alone.
  Check the right-front index in the recorded pixels against the hub angle.
  Use actual roller contact points, normal impulses and link twists for a
  separate estimate of tangential slip. Do not assign a camera observation
  to a missing tick or count a filmed repeat as another initial condition.

## Required maintenance workflow

Any pull request or local change that intentionally alters source generation,
contact constraints, scan planning, activity decay, visual fading, or success
criteria must:

1. update this document with the new invariant and rationale;
2. update or add regression tests for the invariant;
3. run the relevant unit tests and at least one Isaac validation for behavior
   that depends on articulation, PhysX contact, or raycasts; and
4. retain an auditable artifact containing the metrics listed above.

For a bounded multi-pass request, the artifact must additionally record the
logical workflow step, attempt number, configured maximum, completion criterion,
threshold, observed public value, and whether the stop condition was met.

Do not weaken these rules solely to make a failing run pass. Fix geometry,
reachability, scan planning, or physics setup and document any intentional change.
