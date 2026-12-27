"""Live viewport for the stationary surveys and the two-robot intervention."""

import numpy as np


def clear_offset(target, preferred, boxes):
    """Use the preferred shot unless a solid blocks the line to the chassis."""
    if not len(boxes):
        return preferred
    limits = boxes-target
    for d in (preferred,preferred*[-1,1,1],preferred*[1,-1,1],preferred*[-1,-1,1],
              np.array((0.,-1.3,2.1)),np.array((1.3,0.,2.1)),
              np.array((-1.3,0.,2.1)),np.array((0.,1.3,2.1)),
              np.array((-.35,-.5,2.25))):
        t = limits/np.where(abs(d)<1e-9,1.e-9,d)
        near = t.min(axis=1).max(axis=-1)
        far = t.max(axis=1).min(axis=-1)
        if not np.any((near<=far)&(far>.001)&(near<1.02)):
            return d
    return np.array((-.20,-.35,1.93))


def service_view(stage, world, cfg, site, station):
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, "/World/ServiceView")
    cam.CreateClippingRangeAttr(Gf.Vec2f(.02, 70.))
    cam.CreateHorizontalApertureAttr(36.)
    cam.CreateFocalLengthAttr(25.)
    transform = cam.MakeMatrixXform()
    get_active_viewport().set_active_camera(cam.GetPath())
    rover = stage.GetPrimAtPath(cfg.countermeasure_articulation)
    survey = stage.GetPrimAtPath(cfg.measurement_articulation)
    obstacles = []
    cache = UsdGeom.BBoxCache(0.,[UsdGeom.Tokens.default_])
    for prim in stage.GetPrimAtPath("/World/Plant").GetChildren():
        box=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty() or box.GetMax()[2]<.15:
            continue
        obstacles.append([np.array(box.GetMin())-.06,np.array(box.GetMax())+.06])
    obstacles=np.asarray(obstacles)
    last = None

    def draw(tick, event, final):
        nonlocal last
        exchange = event in {
            "open",
            "lower",
            "unlatch",
            "release",
            "stored",
            "close",
            "align",
            "grip",
            "latch",
            "ready",
        }
        interval = 2 if exchange else 10
        if event == last and tick % interval and not final:
            return
        last = event
        cache = UsdGeom.XformCache()
        pos = cache.GetLocalToWorldTransform
        if exchange:
            target = np.r_[station.center - [.253,0.],.662]
            offset = np.array([1.083,-1.48,1.131])
        else:
            watching = event in ("survey","start","initial")
            x,y,_ = pos(survey if watching else rover).ExtractTranslation()
            target = np.array([x,y,.64])
            if site.code in ("A","F"):
                from four_room_view import OFFSETS, room_section
                offset = np.array(OFFSETS[room_section(x,y)])
                if x<6 and y>1.4:
                    offset = np.array([.55,-2.16,1.28])
            else:
                offset = np.array([-1.46,-1.32,1.68])
                if site.code == "C" and y>2.1:
                    offset = np.array([.9,1.6,1.7])
                if event in ("wipe","withdraw","held"):
                    offset = np.array([-.94,-1.43,.75])
                    target = np.array(site.wall) - [.24,.05,.05]
                elif event in ("pickup","loaded","place","shield"):
                    p = pos(stage.GetPrimAtPath(cfg.shield_path)).ExtractTranslation()
                    if np.linalg.norm(target[:2]-p[:2]) < 1.6:
                        target[:2] = (target[:2]+np.array(p[:2]))*.5
                        offset = np.array([.48,-1.92,1.36])
        offset=clear_offset(target, offset, obstacles)
        transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(target+offset)),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
        world.render()

    return draw
