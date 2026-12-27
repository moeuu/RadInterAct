# Radiation model and units

Positions and material paths are in metres, activity in Bq, energy in keV,
effective area in m² and rates in counts/s. The simulated count channel is
an instrument response. It carries no dose calibration by itself.

## Choose the photon calculation

The resident vertical-slice and Fukushima CAD profiles use `multiple_scatter`
in ordinary interactive sessions. Other profiles, explicit runtime files and
scripted evaluations keep their configured model. The command-line overrides take precedence.
Rebuild the native extension once after updating its source.

```bash
./scripts/build_native.sh
./scripts/run_app.sh --photon-transport multiple_scatter --scatter-histories 32768
./scripts/run_app.sh --photon-transport uncollided
./scripts/run_app.sh --photon-transport primary_only
```

Use `uncollided` to isolate collisions. It keeps the same finite aperture,
air, material coefficients and overlap rules as `multiple_scatter`, traces
no collision histories, and applies dead time to its own spectrum.
`primary_only` retains the original point model and configured coefficients.
The three modes can change both the observations and subsequent decisions.

The USD runtime accepts this object in the existing radiation JSON file.

```json
"photon_buildup": {
  "mode": "multiple_scatter",
  "histories": 4096,
  "workers": 4,
  "seed": 96487,
  "probe_radius_m": 0.038,
  "first_flight_bias": 0.0,
  "rayleigh_samples": 0,
  "paired_aperture": true,
  "separate_line_streams": true,
  "local_bremsstrahlung": false,
  "cache_mib": 96
}
```

For a controlled geometry, also specify `world_bounds_m` as two ordered XYZ
corners in metres. The default air volume extends 5 m beyond the resident
transport geometry in every direction. With no solid it spans ±50 m. A photon
escapes at that boundary. Check the air volume when comparing scenes, since a
different volume also changes the opportunity for air scattering.

The standalone `radcounter-headless` point-source command accepts normalized
mesh imports and a YAML radiation block. Its seed comes from `runtime.seed`.
Source `scripts/host_env.sh` and put `build/native/python` on `PYTHONPATH`
for the native CLI. Use the USD runtime for native stages. The analytic path supports free space
and explicit infinite slabs.

```yaml
radiation:
  transport_backend: embree
  scatter_model: multiple_scatter
  scatter_histories: 4096
  scatter_workers: 4
  probe_radius_m: 0.038
  minimum_distance_m: 0.01
```

## Direct and scattered response

For a point receiver, element i, line l and detector d, primary fluence is

```text
Phi_idl = A_i Y_l exp(-sum_m mu_m(E_l) L_idm) / (4 pi r_id^2)
```

The direct option `primary_only` uses the configured attenuation and range
clamp. A separate legacy option `reference_calibrated_optical_depth_buildup`
requires tabulated material coverage and applies a multiplier before detector
folding. Neither path represents energy changes or off-axis contributions.

`MultipleScatterModel.kernel` returns two arrays with shape
`(emitting elements, detectors, output bins)` in cps/Bq. The first contains
uncollided photons and the second already includes them. For a finite probe
of radius h, the primary term averages transmission over its subtended solid
angle, multiplies by the solid-angle fraction and divides by the projected
area πh². The three Gauss–Radau rings have 4, 8 and 16 azimuths. A transmission
range exceeding 0.025 times its maximum plus 0.0002 triggers 512 opposite
direction pairs. Thin geometry viewed nearly edge-on can miss all 28 pilot
rays. For each narrow instance, clip the source-to-probe cone against its
transformed local bounding planes. We include the largest triangle's normal
when export has baked a plate's rotation into its vertices. A world bounding
box check keeps that rule inside the cache invalidation envelope.
A plane qualifies for the grazing check
when the normal projection of the center segment is at most 0.3 times its
length plus h. Let r be h times the largest retained fractional distance.
A width below 0.5 r triggers 512 pairs even if all pilot rays transmit.
Below 0.1 r use 2,048 pairs. This check works at the instance level. Very
small internal features of a wide mesh may still evade the pilot rays.
Setting the radius to zero uses the clamped point formula.
Emitters must lie outside a finite probe.

The solver samples the optical flight length to the next interaction. In the
ordered solid intervals, duplicate material occupies the union, denser material
takes priority in overlaps and air fills gaps. At each collision it samples
one direction uniformly within each probe cone and evaluates all detected
outgoing channels along that leg. Each contribution is weighted by interaction
probability, angular density, cone solid angle, transmission to first entry,
and the detector's interpolated effective area at the outgoing photon energy.
A sampled continuation carries the surviving photon weight. Below weight 0.1,
Russian roulette preserves expected weight. There is no fixed collision-order
cut. Tracking ends at escape, absorption, roulette loss or the lower of the
instrument's observable energies, subject to the library's 5 keV floor.

The packaged [interaction data](../radcounter/core/radiation/photon_interactions.npz)
use [xraylib](https://doi.org/10.1016/j.sab.2011.09.011) 4.2.1 for angular
laws and total and partial interaction rates up to 800 keV. Above that energy
we use elemental rates from [NIST XCOM 3.1](https://doi.org/10.18434/T48G6X).
Mass fractions and densities are explicit in the generation script.

| Material | Density (g/cm³) |
| --- | ---: |
| air | 0.00120479 |
| water | 1.00 |
| concrete | 2.30 |
| aluminum | 2.699 |
| steel (98% Fe, 2% C by mass) | 7.85 |
| lead | 11.35 |

Use `density_g_cm3` to supply measured bulk densities for the same
compositions. For example, in the runtime `photon_buildup` object or the
scenario `radiation` section set

```json
"density_g_cm3": {"concrete": 2.195, "air": 0.001243}
```

Omitted materials retain the table densities. Each value applies to all
volumes of that material. Both `uncollided` and `multiple_scatter` scale
every partial and total rate by the density ratio. The matched direct
control retains the densities when switching from a configured scatter run.
Photon energies, reaction probabilities conditional on a collision,
angular distributions and mass stopping powers stay fixed. Optional local
electron ranges scale inversely with density. Overlap priority follows the
new density order, breaking ties by the original material order. Air must
remain the least dense medium. To represent different chemistry, supply
appropriate interaction data. Radiation densities do not set PhysX mass.

Both direct and collision terms use the same reference media. A zero-volume
`thin_sheet` approximation,
unmapped solid, incomplete streamed scene or energy outside 5–3,000 keV
causes an explicit error. Use closed, outward-wound solids. Imported CAD may
have gaps or illustrative material assignments. Check the actual detector's
response range separately. Model sheet metal as a volume with the actual
gauge. The USD importer respects `orientation` and removes hole faces from
surface sampling. A solid with authored hole faces needs closed geometry
around the opening. Avoid concurrent edits during scoring. The solver
rejects a changed geometry revision during a multiline spectrum.
For example, the built-in four-channel counter
has no response table above 1,500 keV.

The 326 knots resolve Pb and Fe absorption edges. The 192 angular bins are
uniform in the fourth root of (1 − cos θ)/2. The solver includes Compton recoil,
Rayleigh scattering and grouped Fe and Pb K fluorescence. Above 800 keV the
fluorescence yield conditional on photoabsorption retains the 800 keV value.
Pair conversion contributes two 510.999 keV photons at the collision. One
isotropic continuation carries their expected multiplicity for linear
measurements. The default omits charged-particle range, coincidences,
bremsstrahlung, full atomic cascades and Doppler broadening.

To regenerate the table explicitly, obtain the
[NIST XCOM archive](https://physics.nist.gov/PhysRefData/Xcom/Text/download.html)
and run the following on the simulation host.

```bash
uv run --with xraylib==4.2.1 --with scipy python scripts/build_photon_interactions.py --xcom /path/to/XCOM.tar.gz
```

Ordinary runs require neither xraylib nor Geant4.

## Reuse and uncertainty

Histories are allocated per emitting object and line. For S elements the actual
count is S × ceil(histories/S). The same per-site budget is retained after a
face is cleaned. Public hypothesis calculations use caller-supplied positions,
isotope data and detector curves. They do not take simulator activities.
In joint intervention forecasts, the surface shares one history budget
across its faces. The separate point candidates and collection point each
receive their own budget. Repeated hypotheses at the same point with the
same isotope reuse a single column. Otherwise Monte Carlo variation could
produce spurious evidence for one attachment state before the object moves.

Changes to activity reuse response columns. A moving probe reuses collision
histories and scores its new location. For one consecutive USD edit, direct
apertures can be retained when their source-to-probe segments miss the old
and new bounds expanded by the probe radius and a ray-roundoff margin.

After the first edit, the analog solver also records individual flights,
including escapes. It reuses a random-stream block only when every flight
misses the changed bounds. A saved detector score additionally requires the
same ordered receivers and response, and clear cones from all collisions to
their probes. A change outside a direct line of sight can still affect these
scores. The USD adapter combines the old and new bounds of changed sibling
meshes under a common parent, keeping top-level objects separate. This makes
a moving frame or cargo case one rejection region. Enlarging a bound can
reject extra paths safely. The original per-mesh extents are retained for
segment queries. New source positions, world limits, material mapping,
skipped revisions or more than eight regions prevent history reuse. A fixed emission
cone permits reuse because the launch distribution is independent of the
geometry. Optical-depth bias and local bremsstrahlung use fresh histories
after an edit.

On the direct aperture, trace the inner four pilot rays individually.
The remaining 8 and 16 rays use groups of eight. When the aperture needs
refinement, every four opposite pairs share one eight-lane Embree query.
We use one trigonometric evaluation
for a pair. Each ray retains its own ordered material intervals, flight
length and direction at the detector. Accumulation uses the original
sample order. The quadrature and the number of samples are unchanged.

The cache is bounded per transport instance. A multiline spectrum looks
up its detector table once, with all active emission lines sharing this
lookup. Content changes between acquisitions invalidate old response
scores. A table larger than the cache bypasses score retention without
copying the table into a key. Its collision histories can still be reused.
When a spectrum has more collision histories than the cache can hold,
keep separate least-recently-used queues for probe responses and paths.
While the probe columns occupy at most one quarter of the cache, evict
paths first. Either queue can use space left by the other. Response tables
are charged once to the same total memory budget. Emission yields can
change between calls because the cached columns are per photon. For a
multiline spectrum in a static scene, insert an incoming path set at the
least-recently-used end if it would require eviction. A hit promotes it
as usual. This lets some paths survive sequential scans of more energy
lines than fit in memory. Reuse after changing detector position still
requires scoring new last flights for that detector.
Statistics distinguish scored
and cached probes, direct apertures and retained blocks. History and collision
counts include retained blocks. Set `cache_mib` to zero to disable retention.
Repeated queries with the same seed
are correlated. For an effect estimate, pair before and after within a seed,
then repeat with independent transport seeds. Assess sign stability and
absolute error especially behind thick shielding. The count RNG is separate.

### Adaptive changes at fixed stations

`AdaptiveSurvey` is an opt-in evaluation on a fully resident, non-streamed
Isaac stage with multiple scattering enabled. Call `capture()` at stationary
endpoints. It synchronizes the scene, copies the actual emitting samples
and freezes material geometry when the committed revision changes. It never
draws counts or changes the measurements delivered to the controller.

```python
from radcounter.isaac.runtime import AdaptiveSurvey

survey = AdaptiveSurvey(simulation)
before = survey.capture()
# Execute the operation and wait for the resulting state to settle.
after = survey.capture()
result = survey.compare(
    positions_m, [(before, after)],
    batch_histories=32_768, looks=(4, 8), window_s=20.0,
)
print(result.change_cps, result.direction, result.batches_per_probe)
```

The optional window screens for small changes on the scale of the expected
count noise. A difference exceeding 1.96 times `sqrt((pre + post) / window_s)`
at the default alpha keeps the single batch. This normal approximation
assumes two independent Poisson counts. A single-batch sign is provisional.
The Monte Carlo half-width is masked for that station. Supply the original
disjoint photon streams as `initial_seeds={(source_path, isotope_name): seed, ...}`
to match a prior first pass with the same detector and transport settings.
The comparison pairs finite-aperture draws and separates the random streams
of different emission energies. Use those settings for the original run as
well if its first pass must match exactly.
Without a window, all stations start at the first scheduled batch count.
The defaults use 4,096 histories per object and emission line in each of
8, 16, 32 and 64 cumulative batches. Rounding occurs per emitting site.

The estimator pairs random draws across states, keeps the direct term once,
and scores further batches only for stations with an unresolved comparison.
At each station all requested states advance together, so changes through
successive operations still sum to the net change. Ask only for the net
comparison if that is the decision of interest. Grouping several changes
can require more work at the same station. A new batch can still require
whole photon flights even if only a single probe needs more scores.

For an offline small-change check with the 32,768-history batches above,
choose `looks=(4, 8, 16, 32, 64, 128, 256, 512)` before running the
comparison. This allows up to 16,777,216 requested histories per source
and emission line. The larger number of looks also changes the earlier
cutoffs. The caller can keep the short schedule for routine surveys.

Use `direction` of +1 or -1 for a predicted rise or fall. Zero indicates a
deferred decision unless `identical_inputs` proves there was no change.
The paired t diagnostic divides alpha among the scheduled looks at one
station and one contrast. It is approximate for skewed photon histories,
and does not cover model error, measurement noise or simultaneous decisions
at other stations. Increasing transport effort never extends the observation
window.

See the [multisite workflow](../validation/isonees/REPRODUCE.md) for the matched robot trials and Geant4 calculation.
