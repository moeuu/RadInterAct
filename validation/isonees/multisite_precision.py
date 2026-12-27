"""Post hoc transport checks on recorded states in B and A-remote.

Retain live observations. Measure sampling variation at the edge in the pipe
gallery and separate the handle from the rest of the screen in A-remote.
"""

import json
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from facility_mission import ROOT, make_shell
from multisite_layout import HISTORIES, WORLD, layout
from verify_readings import write

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel


def replay_states(record, states):
    """Reconstruct static transport from recorded, not commanded, states."""
    from pxr import Gf, Usd, UsdGeom
    from radcounter.isaac.robot.payloads import screen_parts
    from radcounter.isaac.robot.real_robots import RealRobotAssetConfig, _author_box_parts
    from radcounter.isaac.runtime.simulation import NativeStageTransport, RuntimeConfiguration

    info = json.loads(record["info"].item())
    code = info["layout"]["code"]
    fixture = layout(code, info["layout"]["pilot"])
    np.testing.assert_array_equal(record["probes"], fixture.xyz)
    cfg = RuntimeConfiguration.from_json(ROOT / "configs/scenarios/vertical_slice.runtime.json")
    with TemporaryDirectory() as tmp:
        scene = Path(tmp) / "plant.usda"
        make_shell(scene, code, fixture)
        stage = Usd.Stage.Open(str(scene))
        body = UsdGeom.Xform.Define(stage, "/World/LeadShield")
        position = body.AddTranslateOp()
        rotation = body.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        parts = screen_parts(RealRobotAssetConfig().shield_grasp_offset_m)
        _author_box_parts(stage, "/World/LeadShield", parts)
        case = "/World/DisposalStorage/WipeReceiver"
        if info.get("exchange") != "two-bay":
            raise ValueError("expected two physical cartridges")
        from radcounter.isaac.robot.pad_exchange import COVER, ExchangeStation

        station = ExchangeStation(fixture.receiver)
        UsdGeom.Xform.Define(stage, case)
        _author_box_parts(stage, case, [p for p, _ in station.fixed_parts()])
        slide = UsdGeom.Xform.Define(stage, case + "/Slide").AddTranslateOp()
        _author_box_parts(stage, case + "/Slide", [COVER])
        for k, omitted in states:
            if omitted and not stage.RemovePrim("/World/LeadShield/Handle"):
                raise ValueError("the handle is missing from the fixture")
            # PhysX also rounds the transverse coordinates of the slide.
            # Recover its measured centre from the material export.
            rows = (row.split() for row in record["geometry"][k].splitlines())
            (cover,) = [
                np.asarray(row[1:], dtype=float)
                for row in rows
                if row[0] == "oriented_steel"
                and np.allclose(np.asarray(row[4:7], float) * 2, COVER.size, atol=1e-7, rtol=0)
            ]
            np.testing.assert_allclose(
                cover[:3], station.closed + [record["lid_travel"][k], 0, 0], rtol=0, atol=1e-6
            )
            np.testing.assert_allclose(cover[6:15].reshape(3, 3), np.eye(3), atol=1e-7)
            slide.Set(Gf.Vec3d(*cover[:3]))
            pose = record["plate"][k]
            position.Set(Gf.Vec3d(*pose[:3]))
            rotation.Set(Gf.Quatd(float(pose[3]), Gf.Vec3d(*pose[4:])))
            transport = NativeStageTransport(
                stage, replace(cfg, buildup_model=MultipleScatterModel())
            )
            groups = np.split(record["sources"][k], record["sizes"][k].cumsum()[:-1])
            yield k, omitted, transport, cfg, groups


def component_rates(transport, cfg, groups, probes, seeds, histories, workers=2):
    """Return per-emitter source rates before background and electronics."""
    rates = np.zeros((len(groups), len(probes)))
    for j, (part, seed) in enumerate(zip(groups, seeds, strict=True)):
        if not part[:, 3].sum():
            continue
        model = MultipleScatterModel(
            histories=int(histories),
            seed=int(seed),
            workers=workers,
            paired_aperture=True,
            world_bounds_m=WORLD,
            cache_mib=0,
        )
        _, full = model.kernel(
            transport,
            part[:, :3],
            probes,
            [661.657],
            [0.851],
            cfg.detectors["gamma-counter"],
            cfg.minimum_distance_m,
        )
        rates[j] = part[:, 3] @ full.sum(-1)
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("invalid source rates")
    return rates


def scores(file, mode):
    with np.load(file, allow_pickle=False) as f:
        record = dict(f)
    info = json.loads(record["info"].item())
    assert [w["stage"] for w in info["windows"]][2:4] == ["stored", "shield"]
    code = info["layout"]["code"]
    if file.stem != f"{code}_{info['seed']}_{info['branch']}":
        raise ValueError("mission does not match its file name")
    states = {
        "gallery": [(2, False), (3, False)],
        "offset": [(3, False)],
        "handle": [(3, False), (3, True)],
    }[mode]
    rows = []
    for k, omitted, transport, cfg, groups in replay_states(record, states):
        for stream in range(8):
            settings = [(HISTORIES, 0)] if mode == "handle" else [(HISTORIES * 8, 0)]
            if stream == 0 and mode != "handle":
                if mode == "gallery":
                    settings.insert(0, (HISTORIES, 4))
                settings.insert(0, (HISTORIES, 0))
            for n, extra in settings:
                for j, part in enumerate(groups):
                    if not part[:, 3].sum():
                        continue
                    seed = info["seeds"][j] + 1000000 * stream
                    model = MultipleScatterModel(
                        histories=n,
                        seed=seed,
                        paired_aperture=True,
                        world_bounds_m=WORLD,
                        workers=2,
                        cache_mib=0,
                        rayleigh_samples=extra,
                    )
                    primary, full = model.kernel(
                        transport,
                        part[:, :3],
                        record["probes"],
                        [661.657],
                        [0.851],
                        cfg.detectors["gamma-counter"],
                        cfg.minimum_distance_m,
                    )
                    direct = part[:, 3] @ primary.sum(-1)
                    values = part[:, 3] @ full.sum(-1)
                    if n == HISTORIES and not extra and not omitted:
                        np.testing.assert_allclose(
                            values, record["components"][k, stream, j], rtol=1e-6, atol=1e-5
                        )
                    for p, label in enumerate(info["monitors"]):
                        rows.append(
                            dict(
                                **(
                                    dict(branch=info["branch"], omit_handle=omitted)
                                    if mode != "gallery"
                                    else {}
                                ),
                                stage=info["windows"][k]["stage"],
                                stream=stream,
                                histories=n,
                                extra_rayleigh=extra,
                                seed=seed,
                                source=info["paths"][j],
                                probe=label,
                                primary=direct[p],
                                total=values[p],
                            )
                        )
                print("done", k, stream, n, extra, flush=True)
    return rows


def run(folder, mode):
    stem, output = {
        "gallery": ("B_6521", "gallery_precision"),
        "offset": ("B_6577", "gallery_offset"),
        "handle": ("F_6701", "screen_handle"),
    }[mode]
    rows = []
    for branch in ("nominal",) if mode == "gallery" else ("nominal", "release"):
        rows.extend(scores(folder / "missions" / f"{stem}_{branch}.npz", mode))
    write(folder / f"{output}.csv", rows)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument(
        "--handle",
        dest="mode",
        action="store_const",
        const="handle",
        help="isolate the steel handle in A-remote",
    )
    choice.add_argument(
        "--offset",
        dest="mode",
        action="store_const",
        const="offset",
        help="repeat the paired placements in B where the edge sign differed",
    )
    args = cli.parse_args()
    run(args.folder, args.mode or "gallery")
