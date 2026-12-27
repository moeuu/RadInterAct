"""Belief-source and position-uncertainty visualization layers."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._common import author_points, finite_points, finite_values, sequential_color


class SourceEstimateVisualizer:
    def __init__(
        self,
        stage: Any,
        *,
        estimate_path: str = "/World/RadInterActVisualization/BeliefSources",
        uncertainty_path: str = "/World/RadInterActVisualization/SourceUncertainty",
    ) -> None:
        self.stage = stage
        self.estimate_path = estimate_path
        self.uncertainty_path = uncertainty_path

    def author(
        self,
        positions_world_m: object,
        activity_bq: object,
        *,
        position_standard_deviation_m: object | None = None,
        activity_standard_deviation_bq: object | None = None,
    ) -> tuple[str, str | None]:
        positions = finite_points(positions_world_m)
        activity = finite_values(activity_bq, len(positions), name="source activity")
        if np.any(activity < 0.0):
            raise ValueError("source activity must be nonnegative")
        colors = sequential_color(activity, logarithmic=True)
        widths = np.full(len(positions), 0.09, dtype=np.float64)
        estimate = author_points(
            self.stage,
            self.estimate_path,
            positions,
            colors_rgb=colors,
            widths_m=widths,
            data_class="belief_source_activity_bq",
        )
        from pxr import Gf, Sdf, UsdGeom, Vt

        estimate.CreateAttribute(
            "rad:visualization:activityBq", Sdf.ValueTypeNames.DoubleArray, custom=True
        ).Set(activity.tolist())
        if position_standard_deviation_m is not None and activity_standard_deviation_bq is not None:
            raise ValueError("choose position or activity uncertainty, not both")
        if position_standard_deviation_m is None and activity_standard_deviation_bq is None:
            if self.stage.GetPrimAtPath(self.uncertainty_path).IsValid():
                self.stage.RemovePrim(self.uncertainty_path)
            return self.estimate_path, None
        if position_standard_deviation_m is not None:
            standard_deviation = np.asarray(position_standard_deviation_m, dtype=np.float64)
            if np.any(standard_deviation < 0):
                raise ValueError("position uncertainties must be nonnegative")
            if standard_deviation.shape == (len(positions), 3):
                radial = np.linalg.norm(standard_deviation, axis=1)
            elif standard_deviation.shape == (len(positions),):
                radial = standard_deviation
            else:
                raise ValueError("position uncertainty must be N or N x 3")
            data_class = "belief_position_uncertainty_2sigma_m"
            attribute_name = "rad:visualization:standardDeviationM"
            # Hollow orthogonal rings, each with diameter 2 times the radial SD.
            # They expose the estimate and robot instead of covering both.
            phi = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            xy = np.stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)), axis=1)
            rings = np.stack([np.roll(xy, i, axis=1) for i in range(3)])
            lines = positions[:, None, None, :] + radial[:, None, None, None] * rings
        else:
            radial = finite_values(
                activity_standard_deviation_bq,
                len(positions),
                name="activity uncertainty",
            )
            data_class = "belief_activity_uncertainty_bq"
            attribute_name = "rad:visualization:activityStandardDeviationBq"
            # Activity uncertainty is not spatial extent. Plot a vertical
            # bar above the estimate, scaled relative to the largest SD.
            maximum = max(float(np.max(radial, initial=0.0)), np.finfo(np.float64).eps)
            lines = np.repeat(positions[:, None, :], 12, axis=1)
            lines[:, :, 2] += 0.05 + np.linspace(0, 0.32, 12) * radial[:, None] / maximum
        if np.any(~np.isfinite(radial)) or np.any(radial < 0.0):
            raise ValueError("source uncertainty must be finite and nonnegative")
        # A single point cloud gives the same marker in Kit and usdview.
        # It also avoids an unsupported curve array during Fabric population.
        dots = UsdGeom.Points.Define(self.stage, self.uncertainty_path)
        vertices = np.ascontiguousarray(lines.reshape(-1, 3), dtype=np.float32)
        dots.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        dots.CreateWidthsAttr([0.016])
        dots.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        dots.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(0.95, 0.72, 0.18)])
        uncertainty = dots.GetPrim()
        uncertainty.CreateAttribute(
            "rad:visualization:dataClass", Sdf.ValueTypeNames.String, custom=True
        ).Set(data_class)
        uncertainty.CreateAttribute(
            "rad:visualization:annotationOnly", Sdf.ValueTypeNames.Bool, custom=True
        ).Set(True)
        uncertainty.CreateAttribute(
            attribute_name,
            Sdf.ValueTypeNames.DoubleArray,
            custom=True,
        ).Set(radial.tolist())
        return self.estimate_path, self.uncertainty_path
