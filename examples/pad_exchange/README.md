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

The four-room layout and irregular deposit use seed 6701. The station has two 280 × 260 mm openings, a 360 mm sliding cover and a clean cradle. The lid motor is a force-limited prismatic drive. A passive axial slider remains on the wrist.

| Stage | Acceptance condition |
| --- | --- |
| Release | The cover reaches its stop. The arm lowers the pad face to 14 mm above the rim. The fingers open and the latch releases only within the alignment tolerance. |
| Flight | PhysX advances the independent cartridge under gravity, with continuous collision detection. All recovered activity remains on the free cartridge. |
| Storage | The full cartridge envelope clears the rim and walls. The pad must receive vertical contact impulses from its assigned floor for 18 consecutive steps at 60 Hz, moving less than 0.4 mm and 0.003 rad per step. |
| Pickup | A distinct clean cartridge must align with the wrist within 4 mm and 2°. The fingers close on its key. A fixed joint captures the measured relative pose. The robot must lift the cartridge at least 80 mm before enabling a new wipe. |

The mechanical latch holds the measured grip until release.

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

The replay uses Blender 4.5 LTS, the [inspection gallery's CC0 maps](../inspection_gallery#visual-references-and-textures) and the measured rigid poses. Try `--start 336 --end 396` for the first drop. The film compresses travel and wiping. The two falls and the clean pickup play at simulation speed. Lighting and optical surface finishes are applied to the recorded geometry. The display uses the same active triangles and residual activity as the contact simulation.

### Replay a GUI recording

For a completed simulation, keep `scene.npz` and `motion.npz` from the same invocation. The following commands reproduce the public four-room run with the actual service camera, wheel rotations, lid travel, cartridges and surface activity. Set `repo` to the checkout root and run Blender from the directory containing the [gallery texture maps](../inspection_gallery#visual-references-and-textures).

```bash
# Use repo, work and isaac from the preceding steps.
cd "$work"
export PYTHONPATH="$repo:$repo/source/extensions/radcounter.isaac:$repo/build/native/python:$repo/scripts:${PYTHONPATH:-}"
mkdir -p "$work/gui"
"$isaac" "$repo/validation/isonees/multisite_mission.py" F 6701 nominal \
    "$work/gui/F_6701_nominal.npz" --asset-root "$ISAAC_ASSETS" --gui \
    --record-scene "$work/gui/replay"
"$repo/.venv/bin/python" "$demo/highlights.py" "$work/gui/F_6701_nominal.npz" "$work/gui/replay"
blender -b --factory-startup --python-exit-code 1 --python "$repo/examples/pad_exchange/film.py" -- \
    --scene "$work/gui/replay/scene.npz" --motion "$work/gui/replay/motion.npz" \
    --frames "$work/gui/replay/selection.txt" --samples 9 --width 1920 --jpeg --output "$work/gui/frames"
ffmpeg -framerate 30 -i "$work/gui/frames/%04d.jpg" -an -c:v libx264 -crf 15 \
    -pix_fmt yuv420p -movflags +faststart "$work/gui/mission.mp4"
```

The GUI recorder samples at 30 Hz with a final endpoint sample. The selection file, captions and survey CSV all refer to that run. Use `--frames selection.txt` to render an excerpt from a list of zero-based sample indices, one per line. Choose the video frame rate to match the intended playback speed. The renderer never supplies substitute geometry or interpolates the recorded poses. Each physical setup, including an obstructed bay in a fault test, supplies its own scene. The same recorder is available with `handling_checks.py` and the visible `run_gui_validation.py --decontamination-smoke-test`.

For the [three-facility study](../../validation/isonees/REPRODUCE.md) each survey integrates 21 samples over 20 seconds of continuing physics. For the standalone station example, [surveys.py](surveys.py) scores five static snapshots using the recorded poses, material IDs and emitting triangles.
