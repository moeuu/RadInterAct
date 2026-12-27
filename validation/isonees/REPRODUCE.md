# Robot execution, photon transport and repeated surveys

This guide covers the three-facility study of wiping, transfer and shielding.
The repository provides the simulation and analysis code. The commands generate
the trajectories, transport histories and tables in a separate directory.
Isaac Sim assets, Geant4 data, original run archives and movies are external.

## What is compared

The same irregular surface triangles supply the contact and emission sites.
Activity travels on one of two physical cartridges. A transfer is
credited only after the released cartridge rests on the bottom of its
assigned bay. Both positions come from the recorded rigid bodies.
The same [exchange station](../../examples/pad_exchange) handles both
wipes and the spare. The steel lid has a prismatic joint. Its dimensions
determine its mass, inertia and shielding. An interrupted delivery keeps
the source on its physical cartridge.

The transport calculation
uses the pose of the frame, handle and lead sheet after release.

| Code | Configuration | Initial conditions |
| --- | --- | --- |
| A | Four-room building, local pickup | 6353, 6379, 6421 |
| F | Same building, remote pickup via all four rooms | 6701, 6737, 6791 |
| B | Pipe gallery | 6521, 6551, 6577 |
| C | Cylindrical vessel and recovery bay | 6607, 6653, 6689 |

For each initial condition, run the baseline, the 6 mm wrist offset during
the first two wiping lanes and the separate 95 mm offset before release.
Only the targets change. The robot determines contact and the final poses.
The first three stages are shared by the baseline and release branches.
Keep interrupted runs through the last completed operation. The analysis
checks matched initial states and retains records of failed motions.

## Setup

Use a Linux workstation with Python 3.12, uv, Embree 4 and a C++17 compiler.
The study used Isaac Sim 6.0.1, Embree 4.3 and Geant4 11.2.1 with its
electromagnetic data. Follow the [native build notes](../../docs/native-embree.md).
Set `ISAAC` to your Isaac Sim Python launcher, `ASSET_ROOT` to the asset
root containing `Isaac/Robots`, and `G4_SETUP` to the path of `geant4.sh`.
Run the following Bash blocks from the repository root. Use a fresh output
directory for every campaign.

```bash
set -e
uv sync --locked --all-groups
./scripts/build_native.sh
source "$G4_SETUP"
export RADCOUNTER_HOST_ENV_NO_ROS=1
source scripts/host_env.sh
study="$PWD/validation/isonees"
out="$PWD/outputs/multisite"
mkdir -p "$PWD/outputs"
mkdir "$out" "$out/missions"
export PYTHONPATH="$PWD:$PWD/source/extensions/radcounter.isaac:$PWD/build/native/python:$study${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for n in 1 10 12; do
  g++ -O3 -DRADINTERACT_PROBES="$n" $(geant4-config --cflags) \
    "$study/last_flight.cpp" -o "$out/flight$n" $(geant4-config --libs)
done
```

## Commissioning

Use a separate folder. These cases do not add to the 36 evaluation runs.
Use a visible X11 display on the Isaac workstation for the GUI checks.
Record the viewport before starting each command. For a batch, keep each
set of three executions on the same host. Optical pose checks and
transport scoring use the physics clock, independent of the recording.

```bash
pre="$out/commissioning"
mkdir -p "$pre"
for case in nominal open one_jaw offset drop tip blocked; do
  "$ISAAC" -B "$study/handling_checks.py" "$case" --asset-root "$ASSET_ROOT" \
    --output "$pre/$case.json"
done
for site in A F B C; do
  "$ISAAC" -B "$study/multisite_mission.py" "$site" 6037 nominal \
    "$pre/${site}nominal.npz" --asset-root "$ASSET_ROOT" --pilot --gui
  n=10
  if [[ "$site" == F ]]; then n=12; fi
  .venv/bin/python "$study/multisite_state.py" "$pre/${site}nominal.npz"
  .venv/bin/python "$study/multisite_reference.py" "$pre" "$out/flight$n" \
    "$site" 6037 --pilot --jobs 4
done
```

The pilot uses a separate deposition seed, the commissioning layout,
4,096 requested histories per source and a single Geant4 batch. Use the
full eight batches for the evaluation. A static comparison uses the
midpoint geometry and checks the motion of the screen corners over each
20-second window. The carried source uses all 21 recorded poses. Each
stored point is scored at its own position.

## Matched missions and reference calculation

The [mission](multisite_mission.py) records fixed surveys before work,
with the load on the pad, after delivery, after placement and after a second
delivery. The [reference](multisite_reference.py) uses the recorded
activities, source coordinates, geometry and detector response. The comparison
tests photon transport conditional on these inputs. It cannot calibrate a
physical removal law or detector.

```bash
for pair in A_6353 B_6521 C_6607 A_6379 B_6551 C_6653 A_6421 B_6577 C_6689 F_6701 F_6737 F_6791; do
  site="${pair%_*}"
  seed="${pair#*_}"
  for branch in nominal contact release; do
    "$ISAAC" -B "$study/multisite_mission.py" "$site" "$seed" "$branch" \
      "$out/missions/${pair}_${branch}.npz" --asset-root "$ASSET_ROOT"
  done
  n=10
  if [[ "$site" == F ]]; then n=12; fi
  .venv/bin/python "$study/multisite_reference.py" "$out" "$out/flight$n" \
    "$site" "$seed" --jobs 4
done
.venv/bin/python "$study/multisite_analysis.py" "$out"
.venv/bin/python "$study/paper_metrics.py" "$out"
```

For a single configuration, run the inner loop and reference command for
one pair, then pass the pair ID, for example `A_6353`, after the output
directory to `multisite_analysis.py`. This prints a partial result. The
paper metrics require the full set.

## Sampling check for small shielding changes

At fixed inventory, replay the parked screen and both measured placements
with matched primary draws. Each of eight batches uses 524,288 primaries
per pose. The active source positions and solids come from each snapshot.

```bash
.venv/bin/python "$study/multisite_shared_photons.py" "$out" "$out/flight10" "$out/flight12" --jobs 4
```

In `shared_photons.csv`, group by site, seed, probe and batch seed.
Subtract the parked rate from each placed rate before averaging over batches.

## Precision check at the pipe gallery monitor

Run the endpoint comparison at P for each completed pipe-gallery mission.
The native calculation uses 16 streams with eight times the requested
histories. Geant4 uses 16 batches and one probe at the same coordinates.
Each batch uses 4,096 primaries per treated triangle before wiping and
2,048 after the second delivery, 1,024 per other triangle and 3,145,728
per seated cartridge. Keep shared starting states paired within batches.

```bash
.venv/bin/python "$study/gallery_monitor.py" "$out" --native
.venv/bin/python "$study/gallery_monitor.py" "$out" --flight1 "$out/flight1" --jobs 4
.venv/bin/python "$study/gallery_monitor.py" "$out" --summary
```

If the executions used several hosts, run `--native --seed SEED` for each
B condition on its original host, then collect the three
`gallery_native_SEED.npz` files and use `--merge-native` before `--summary`.
This keeps the comparison to the live stream on the same machine.
For the separate probe-position check, add `--displaced "$out/flight1"` as
a separate invocation before the summary. It scores P at ±38 mm along y.

## Reading the results

- `executions.csv` includes stops, activity balance and pose checks.
- `rates.csv` separates expected rates from simulated counts. R is at the
  work surface, W at the case and P at a separate monitoring point.
- `changes.csv` records signed differences at fixed probes. Subtract the
  initial survey from the survey after the second delivery for the net change.
  `disturbances.csv` compares the changes against the matched baseline.
- For each configuration, the relative discrepancy divides the net-change
  MAE by the mean absolute Geant4 change. Both means give equal weight to the
  ten common probes, completed branches within each seed and then seeds.
  The two additional probes in F are reported separately.
- The post hoc paired comparison uses the first delivery and screen placement
  in A and F. It keeps runs that stopped later. For P, compute the placement
  change after disturbed contact minus the placement change after baseline
  contact. Calculate this contrast within each of eight reference batches.
  The interval quantifies Monte Carlo variability at the recorded states.
  Settled poses can differ, so this comparison cannot isolate the effect of
  the transferred activity alone.

The [study layouts](multisite_layout.py), [state checks](multisite_state.py),
[transport analysis](multisite_analysis.py) and [figure inputs](multisite_figures.py)
use the same site and seed identifiers.

For the public movie, add `--gui --record-scene "$out/replay"` to the same
F 6701 nominal command. Use a separate recording directory for any other
trial. The [renderer](../../examples/pad_exchange/README.md#replay-a-gui-recording)
uses that directory. Generate the shot selection, English captions and
survey table with the following command.

```bash
.venv/bin/python examples/pad_exchange/highlights.py "$out/missions/F_6701_nominal.npz" "$out/replay"
```

Pass `--frames "$out/replay/selection.txt"` to the Blender script and encode
the selected frames at 30 fps. The [CSV](../../docs/media/surveys.csv)
contains live window means and simulated counts for R, W and P.
The spatial control in `rates.csv` assigns the activity of both stored
cartridges to the first measured position at the final survey. It preserves
the total activity and geometry and applies dead time to each sum separately.
