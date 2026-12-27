# Physical pad exchange

[Watch the 1080p replay](https://moeuu.github.io/RadInterAct/#demo) · [Five simulated surveys](../../docs/media/surveys.csv) · [Station implementation](../../source/extensions/radcounter.isaac/radcounter/isaac/robot/pad_exchange.py)

The service robot wipes an irregular wall deposit, delivers a loaded cartridge, places a screen, picks up a spare and repeats the wipe. Each cartridge remains a separate rigid body. Its radioactive material stays with it during transport and free fall.

## Try the station

Use [the Isaac Sim setup](https://moeuu.github.io/RadInterAct/guide.html#isaac) on Linux. The commands assume the Isaac Sim Python environment with the NVIDIA license setup completed, local robot assets under `$ISAAC_ASSETS/Isaac/Robots` and the native extension built as described in the guide. Run from the root of the main branch.

```bash
export RADCOUNTER_HOST_ENV_NO_ROS=1
source scripts/host_env.sh
export ISAAC_ASSETS="$RADCOUNTER_ISAAC_ROOT/assets"
isaac="$RADCOUNTER_ISAAC_ROOT/.venv/bin/python"
"$isaac" scripts/run_gui.py --pad-exchange --bench
```

This short mechanical test exercises both drops and the replacement without contaminating the pads. The window closes on completion. The first cartridge starts attached and the spare starts on its cradle. Use a fresh output directory for each run.

## Run the full mission

```bash
repo="$PWD"
demo="$repo/examples/pad_exchange"
work="$repo/outputs/exchange-mission"
"$isaac" scripts/run_gui.py --pad-exchange --output-directory "$work"
```

To run the same physics without the viewer, replace the last line with the following.

```bash
"$isaac" "$demo/mission.py" --output-directory "$work"
```

The four-room layout and irregular deposit use seed 6701. The original 180 mm case cannot accept a rigid 190 × 150 mm cassette. The new station has two 280 × 260 mm openings, a 360 mm sliding cover and a clean cradle. The lid motor is a force-limited prismatic drive. A passive axial slider remains on the wrist.

| Stage | Acceptance condition |
| --- | --- |
| Release | The cover reaches its stop. The arm lowers the pad face to 14 mm above the rim. The fingers open and the latch releases only within the alignment tolerance. |
| Flight | PhysX advances the independent cartridge under gravity, with continuous collision detection. All recovered activity remains on the free cartridge. |
| Storage | The full cartridge envelope clears the rim and walls. The pad must receive vertical contact impulses from its assigned floor for 18 consecutive steps at 60 Hz, moving less than 0.4 mm and 0.003 rad per step. |
| Pickup | A distinct clean cartridge must align with the wrist within 4 mm and 2°. The fingers close on its key. A fixed joint captures the measured relative pose. The robot must lift the cartridge at least 80 mm before enabling a new wipe. |

The latch is a simulated mechanical coupling. Retention does not depend on finger friction alone. The model does not resolve breakaway loads, leakage, secondary transfer or ejection of loose dust. No picker or cleaning efficiency is calibrated to hardware.

A failed operation halts the sequence. A failed drop cannot earn a transfer. When recorded frames exist, the interrupted run is stored separately in `interrupted.npz`. A completed run writes `motion.npz` with the rigid transforms at 30 Hz, per-face activity snapshots, events in 60 Hz ticks, both contact reports and a five-column activity ledger in Bq (wall, two held inventories, two stored inventories). The point source stays 20 mm behind each face. At seating its inventory changes owner at that same physical location.

## Render and measure your own run

Export the scene from the same checkout and asset library. This local intermediate contains vendor robot meshes. Keep it with the local simulation assets. The repository distributes scripts and renders.

```bash
"$isaac" "$demo/mission.py" --geometry-only --output-directory "$work"
cd "$work"
"$repo/.venv/bin/python" "$demo/surveys.py"
"$repo/.venv/bin/python" "$repo/examples/inspection_gallery/textures.py"
blender -b --factory-startup --python-exit-code 1 --python "$demo/film.py" -- --width 1920 --samples 6
ffmpeg -framerate 24 -i film/%04d.png -an -c:v libx264 -pix_fmt yuv420p -g 48 -crf 17 -preset slow -movflags +faststart four-rooms.mp4
```

The replay uses Blender 4.5 LTS, the [inspection gallery's CC0 maps](../inspection_gallery#visual-references-and-textures) and the measured rigid poses. Try `--start 336 --end 396` for the first drop. The film compresses travel and wiping. The two falls and the clean pickup play at simulation speed. Industrial lighting, surface finishes and background fittings are visual dressing. The display uses the same active triangles and residual activity as the contact simulation.

[Surveys](surveys.py) evaluates five static snapshots of the motion. The first load is sampled just after wiping, and delivery is sampled with the lid closed. Each snapshot uses a synthetic 20 s count window, a 661.657 keV line, the configured gamma-counter, direct and scattered responses, 32,768 histories per source group, 2 counts/s background and 1 µs dead time. The transport mesh includes the room structure, fixed equipment, screen, handle and updated case. Each loaded pad is a separate point emitter. The robot and cartridge self-shielding are omitted. Surveys are offline and do not drive the controller.

The [three-facility study](../../validation/isonees/REPRODUCE.md) uses a smaller case and a position-gated ideal handoff. Its reference calculations and performance tables apply to that version of the experiment. The example here has its own motion, geometry, simulated counts and completion checks.
