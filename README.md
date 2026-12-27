<div align="center">

<img src="docs/media/mark.svg" alt="" width="70">

# RadInterAct

**Radiation surveys and robotic cleanup in a shared 3D scene**

[Project website](https://moeuu.github.io/RadInterAct/) · [Documentation](https://moeuu.github.io/RadInterAct/guide.html) · [Watch the demo](https://moeuu.github.io/RadInterAct/#demo) · [Release notes](https://github.com/moeuu/RadInterAct/releases)

[![Core CI](https://github.com/moeuu/RadInterAct/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/moeuu/RadInterAct/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-356f98)](pyproject.toml)
[![Isaac Sim 6.0.1](https://img.shields.io/badge/Isaac%20Sim-6.0.1-537d00)](docs/isaac-workflow.md)
[![License BSD 3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-176657)](LICENSE)

<a href="https://moeuu.github.io/RadInterAct/#inspection"><img src="docs/media/inspection.jpg" alt="A six-wheel survey rover on steel floor plates in a simulated decommissioning corridor" width="760"></a>

[**Watch the inspection and follow the detector**](https://moeuu.github.io/RadInterAct/#inspection) · [Cycles replay](https://moeuu.github.io/RadInterAct/media/inspection.mp4) · [Isaac Sim RTX](https://moeuu.github.io/RadInterAct/media/viewport.mp4)

</div>

RadInterAct simulates how a robot changes the radiation field it measures.
A wipe moves activity from the contacted surface to the pad. That material
keeps emitting while the robot carries it. Once the robot places a shield,
the next survey uses the geometry where the shield settled.

## Highlights

- **Contact and transfer.** Use the same surface triangles for contact and emission. Follow residual contamination, a loaded tool and its handoff to a collection case.
- **Photon transport.** Choose a point model, direct transmission through material geometry, or multiple scattering with energy-dependent detector response.
- **Robot execution.** Run articulated robots in NVIDIA Isaac Sim, load custom environments and connect optional ROS 2 controllers.
- **Repeatable comparisons.** Vary contact and shield placement independently. Compare expected rates with sampled counts at fixed probes and check transport against Geant4.

## Quick start

For the CPU example, use Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). The project uses Python 3.12. You can start without Isaac Sim, a GPU or ROS.

```bash
git clone https://github.com/moeuu/RadInterAct.git
cd RadInterAct
uv sync --locked
uv run radcounter-validate configs/scenarios/analytic_free_space.yaml
uv run radcounter-headless configs/scenarios/analytic_free_space.yaml
```

Open `outputs/analytic_free_space/seed-20260714/measurements.json`. For the
synthetic point source, the expected total rate drops from about **79.97 to
20.29 counts/s** when the detector moves from 1 m to 2 m. The file also
includes the counts sampled over each 10-second window.
[Change the detector distance](https://moeuu.github.io/RadInterAct/guide.html#first-run) or
[set up the robot GUI](https://moeuu.github.io/RadInterAct/guide.html#isaac).

## Documentation

| Start here | Guides and examples |
| --- | --- |
| Run a simulation | [Installation and first run](https://moeuu.github.io/RadInterAct/guide.html) · [Scenarios](docs/scenarios.md) · [Experiment cases](docs/experiments.md) |
| Work with robots | [Isaac Sim workflow](docs/isaac-workflow.md) · [Robot physics](docs/robot-physics.md) · [Camera views](docs/robot-monitoring.md) · [Control](docs/robot-control.md) |
| Build a scene | [Import geometry](docs/environment-import.md) · [Large environments](docs/large-environments.md) · [Robot models](docs/generic-robots.md) · [System profiles](docs/system-profiles.md) |
| Model a detector | [Radiation and units](docs/radiation_model.md) · [Embree](docs/native-embree.md) · [Detector integration](docs/detector-integration.md) · [Sensor rigs](docs/robot-sensor-rigs.md) |
| Connect a controller | [ROS 2 Jazzy](docs/ros2.md) · [Gateway](docs/ros-motion-gateway.md) · [Local language interface](docs/natural-language-control.md) |
| Evaluate an intervention | [Reproduce the multi-site experiment](validation/isonees/REPRODUCE.md) · [Validation](docs/validation.md) · [Water washing](docs/water-decontamination.md) |

The Python core lives in [`radcounter/core`](radcounter/core), the C++17
transport backend in [`native`](native), and the Isaac Sim extensions in
[`source/extensions`](source/extensions). The package and command names retain
`radcounter` for compatibility. Estimators and planners receive public
observations and belief states. The simulator owns the source truth.

## Inspection gallery

[![Rendering and mesh comparison](docs/media/mesh.jpg)](https://moeuu.github.io/RadInterAct/guide.html#gallery)

The rover drives 8.99 m, pauses beside a fallen drum and continues down the
corridor. Switch between the Isaac Sim viewport and the path-traced replay
at the same time in the [24-second recording](https://moeuu.github.io/RadInterAct/#inspection).
The chart follows a virtual gamma detector on the rover. The original scene
takes visual cues from [TEPCO’s photographs](https://photo.tepco.co.jp/date/2014/201406-j/140620-01j.html).
Its layout and readings are synthetic.

[Build the scene on main](examples/inspection_gallery) · [Inspect the mesh](https://moeuu.github.io/RadInterAct/guide.html#gallery) · [Detector trace](docs/media/inspection.csv)

## Four-room example

<a href="https://moeuu.github.io/RadInterAct/#demo"><img src="docs/media/preview.gif" alt="The robot wipes an irregular deposit, transfers the recovered material, and carries a shield." width="760"></a>

[**Play the 55-second video with survey data**](https://moeuu.github.io/RadInterAct/#demo) · [MP4](https://github.com/moeuu/RadInterAct/releases/download/v1.0/four-rooms.mp4) · [Full simulator view](docs/media/console.jpg)

| Survey | Wipe | Handoff | Shield |
| :---: | :---: | :---: | :---: |
| ![Survey robot in room 3](docs/media/survey.jpg) | ![Pad contacting the wall](docs/media/wipe.jpg) | ![Robot above the case](docs/media/handoff.jpg) | ![Raised screen in room 4](docs/media/shield.jpg) |

In [this recording](https://moeuu.github.io/RadInterAct/#demo), the expected rate at the wall falls from **548.11 to 57.87 counts/s** on the first delivery. At the same time, the rate by the case rises from **2.17 to 178.72 counts/s**. The monitor records a smaller change again when the screen is placed. [Download the five surveys](docs/media/surveys.csv).

These are simulated measurements for one configuration. Geant4 comparisons use the same realized sources, geometry and detector response. Physical removal and detector performance require separate calibration. Use the examples for research, not for radiological safety decisions.

## Releases

[**v1.0**](https://github.com/moeuu/RadInterAct/releases/tag/v1.0) is the first tagged source release. See the [changelog](docs/CHANGELOG.md) for the included components. The [GUI setup](https://moeuu.github.io/RadInterAct/guide.html#isaac) targets Ubuntu 24.04, Isaac Sim 6.0.1 and Embree 4. ROS 2 Jazzy is optional.

## Contributors

Maintained by [Eiji Morita (@moeuu)](https://github.com/moeuu). Contributions to scenarios, detector models, documentation and tests are welcome.

[Contributing guide](CONTRIBUTING.md) · [Report a bug or propose a feature](https://github.com/moeuu/RadInterAct/issues/new/choose) · [Contributor history](https://github.com/moeuu/RadInterAct/graphs/contributors)

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software. Include the release tag,
scenario and seed when reporting results.

RadInterAct source code is available under the [BSD 3-Clause license](LICENSE).
Isaac Sim, third-party robot assets, Geant4 data, optional CAD models and local
inference weights are distributed separately. See the [third-party notices](THIRD_PARTY_NOTICES.md).
