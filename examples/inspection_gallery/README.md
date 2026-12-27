# Inspection gallery

[Watch both views](https://moeuu.github.io/RadInterAct/#inspection) · [Explore the mesh](https://moeuu.github.io/RadInterAct/guide.html#gallery) · [Expected rates](../../docs/media/inspection.csv)

[![Inspection rover in a simulated service corridor](../../docs/media/inspection.jpg)](https://moeuu.github.io/RadInterAct/#inspection)

Drive a six-wheel rover past a fallen drum. The recorded path connects three tools.

- **Isaac Sim** drives six revolute joints in PhysX, records rigid transforms and can show or capture the RTX viewport.
- **RadInterAct** computes a moving detector's expected count rate from the pose track using direct and scattered photons.
- **Blender** builds the visual scene and replays the same seven rigid transforms with a mast camera and four exterior views. The Cycles movie is rendered offline.

The inspection is an example on `main` after the v1.0 release. The [four-room study](../../validation/isonees/REPRODUCE.md) uses a separate scene and robot.

## Build and drive

Use Linux, a working Isaac Sim 6.0.1 Python environment, and the [RadInterAct native build](../../docs/native-embree.md). The scene was rendered with Blender 4.5 LTS. Its bundled Python provides the USD bindings. Install Noto Sans CJK for Japanese signs if you localize the scene. FFmpeg is only needed for MP4 output.

From the repository root, point `RADCOUNTER_ISAAC_ROOT` and `RADCOUNTER_EMBREE_ROOT` at your installations as in the [GUI setup](https://moeuu.github.io/RadInterAct/guide.html#isaac). Use a separate output directory. The first command that fetches assets downloads 18 CC0 JPEG maps.

```bash
export RADCOUNTER_HOST_ENV_NO_ROS=1
source scripts/host_env.sh
uv sync --locked --group native
./scripts/build_native.sh
repo="$PWD"
demo="$repo/examples/inspection_gallery"
mkdir -p outputs/inspection
cd outputs/inspection
"$repo/.venv/bin/python" "$demo/textures.py"
blender -b --factory-startup --python-exit-code 1 --python "$demo/render.py" -- --export
```

The recordings use Japanese signage. The source defaults to short English labels. For localized signs, pass `--signs /path/to/signs.json` to both the export and Cycles commands. Use a UTF-8 object such as `{"power":"AUX","voltage":"HV","access":"STAFF","rover":"RI"}` and keep the text short enough for each panel.

This writes `gallery.usdc` and its `textures/` directory. The USD contains visual parts in their rigid-body frames. The drive script adds their poses, wheel drives, collision geometry and viewport camera. After completing NVIDIA's license setup, use the Python environment that contains Isaac Sim.

```bash
isaac_python="$RADCOUNTER_ISAAC_ROOT/.venv/bin/python"
"$isaac_python" "$demo/drive.py" "$PWD/drive.npy" --scene "$PWD/gallery.usdc" --gui
"$repo/.venv/bin/python" "$demo/survey.py" drive.npy inspection.csv
```

The GUI follows one drive and closes at the end. To record the native view, replace `--gui` with `--record "$PWD/native"` and use a new directory for each capture. A single preview is available with `--preview "$PWD/view.png"`. The `--light-gain` option sets the conversion between exported light intensities and RTX. It has no effect on gamma transport.

For a motion and detector run without textures or Blender, start from the native build, skip the two asset commands and omit both `--scene` and `--gui`. Collision bodies are unchanged. See [layout.py](layout.py) for the route, sensor mount, drum position and structural dimensions.

## Replay and record

Run the following in the same output directory. Choose only the outputs you need. The first line writes a portable scene with its textures, poses and five camera shots. Open `inspection.usdz` in a USD viewer, select `/World/InspectionView` and play frames 0 through 576 at 24 fps. This is a replay. To change the motion, run the joint drives again.

```bash
blender -b --factory-startup --python-exit-code 1 --python "$demo/render.py" -- --replay
blender -b --factory-startup --python-exit-code 1 --python "$demo/render.py" -- --wireframe --frames 81 --width 1440 --samples 10 --output wire
blender -b --factory-startup --python-exit-code 1 --python "$demo/render.py" -- --width 1440 --samples 12 --output frames
ffmpeg -framerate 24 -i frames/%04d.png -an -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart inspection.mp4
```

For a quick look, add `--frames 81 161 275 386 496` to the Cycles command. For the continuous RTX movie, use `native/%04d.png` and `viewport.mp4` in the FFmpeg command. Each full frame sequence uses about 1 GB before encoding. The 24 fps playback rate describes simulation time.

## Interpreting the trace

The recorded chassis travels 8.99 m. It pauses just short of the drum and then drives past it. The detector comes closest about 15.1 s into the drive. The maximum one-second mean is 31.5 counts/s during 15–16 s.

| Quantity | Convention |
| --- | --- |
| Motion | PhysX at 120 Hz. The six wheels are driven by angular velocity targets with a torque limit. |
| `drive.npy` | 577 samples at 24 Hz, including both endpoints. Body, then six wheels in `HUBS` order. Each row is x, y, z in metres and quaternion x, y, z, w. Z points up. |
| Source | Synthetic 5 MBq cesium-137 point source at the drum center. One 661.657 keV line with yield 0.851. |
| Transport | Concrete shell and piers, hollow steel drum with 1.5 mm walls and end caps. 32,768 histories, seed 6701, with a shared stream across detector positions. |
| Detector | Body-fixed synthetic response, one energy bin, 2 counts/s background and 1 µs dead time. The position follows the sampled body rotation and translation. |
| CSV | Window start and end in seconds, cumulative horizontal chassis travel at the **end** of the window, and expected rate averaged over the window by trapezoidal integration. |

The collision model uses the structure, the drum envelope, a hull and cylindrical wheel proxies. The visual track plates share the floor contact plane. Tread lugs, debris, pipes, cabinets and cables are visual details. Photon transport excludes those details and the robot's self-shielding. The trace is computed from the motion after the drive and does not steer the rover. The footage and rates are synthetic, with no field calibration.

## Visual references and textures

This fictional corridor combines visual cues from TEPCO's public photographs of Fukushima Daiichi. See [the Unit 3 remote decontamination area](https://photo.tepco.co.jp/date/2014/201406-j/140620-01j.html), [the Quince survey](https://photo.tepco.co.jp/date/2011/201107-j/110727-01j.html), [floor plates](https://photo.tepco.co.jp/date/2011/201107-j/110704-01j.html) and [robot camera imagery](https://photo.tepco.co.jp/date/2011/201104-j/110419-01j.html). No site photography is used as a texture or video frame. The geometry, equipment arrangement, materials and lights are illustrative.

[Poly Haven CC0](https://polyhaven.com/license) surfaces used by [textures.py](textures.py) include [Concrete Wall 008](https://polyhaven.com/a/concrete_wall_008), [Concrete Layers 02](https://polyhaven.com/a/concrete_layers_02), [Concrete Floor 01](https://polyhaven.com/a/concrete_floor_01), [Metal Plate 02](https://polyhaven.com/a/metal_plate_02), [Rusty Metal 02](https://polyhaven.com/a/rusty_metal_02) and [Rusty Metal 04](https://polyhaven.com/a/rusty_metal_04).
