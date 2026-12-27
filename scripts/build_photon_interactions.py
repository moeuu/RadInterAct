"""Build the packaged table from xraylib 4.2.1 and NIST XCOM 3.1 (keV, metres).

The table contains no detector, scene or Geant4 outcome. Concrete is
Portland concrete. Steel is the repository's 98/2 Fe/C reference mixture.
"""

import argparse
import tarfile
from pathlib import Path

import numpy as np
import xraylib as xr
from scipy.interpolate import CubicSpline

OUTPUT = Path(__file__).resolve().parents[1] / "radcounter/core/radiation/photon_interactions.npz"
MATERIALS = {
    "air": (0.00120479, {6: 0.000124, 7: 0.755268, 8: 0.231781, 18: 0.012827}),
    "water": (1.0, {1: 0.111894, 8: 0.888106}),
    "concrete": (
        2.30,
        {
            1: 0.010,
            6: 0.001,
            8: 0.529107,
            11: 0.016,
            12: 0.002,
            13: 0.033872,
            14: 0.337021,
            19: 0.013,
            20: 0.044,
            26: 0.014,
        },
    ),
    "aluminum": (2.699, {13: 1.0}),
    "steel": (7.85, {26: 0.98, 6: 0.02}),
    "lead": (11.35, {82: 1.0}),
}
# K-alpha and K-beta grouped fluorescence for the heavy constituent.
FLUORESCENCE = {"lead": 82, "steel": 26}
LINES = [xr.KA_LINE, xr.KB_LINE]


def interaction_grid():
    # Resolve the Pb K/L and Fe K edges, as well as all emitted lines.
    edges = [xr.EdgeEnergy(82, s) for s in (0, 1, 2, 3)] + [xr.EdgeEnergy(26, 0)]
    lines = [xr.LineEnergy(z, k) for z in FLUORESCENCE.values() for k in LINES]
    return np.unique(
        np.concatenate(
            (
                np.geomspace(5.0, 800.0, 193),
                np.geomspace(800.0, 3000.0, 97)[1:],
                [
                    898.042,
                    1000,
                    1022,
                    1173.228,
                    1250,
                    1332.492,
                    1460.822,
                    1500,
                    1836.06,
                    2000,
                    2044,
                    2614.511,
                ],
                lines,
                [80, 100, 300, 511, 600, 661.657],
                [e + shift for e in edges for shift in (-0.001, 0, 0.001)],
            )
        )
    )


def differential(z, energy, angles):
    result = np.empty((2, len(angles)))
    for i, angle in enumerate(angles):
        # The incoherent scattering function vanishes at zero momentum
        # transfer. The first tabulated momentum for some atoms is nonzero.
        try:
            result[0, i] = xr.DCS_Compt(z, energy, angle)
        except ValueError:
            if xr.MomentTransf(energy, angle) >= 0.002:
                raise
            result[0, i] = 0.0
        result[1, i] = xr.DCS_Rayl(z, energy, angle)
    return result


def high_energy_rates(archive, z, grid):
    """Read only the requested element. XCOM gives energies in eV and barns/atom."""
    member = archive.extractfile(f"XCOM/MDATX3.{z:03d}")
    if member is None:
        raise ValueError(f"missing XCOM element {z}")
    fields = member.read().split()
    element, mass, edges, size = map(float, fields[:4])
    if element != z or mass <= 0:
        raise ValueError("invalid XCOM element header")
    start = 4 + 3 * int(edges)
    data = np.asarray(fields[start : start + 6 * int(size)], dtype=float).reshape(6, -1)
    keep = data[0] >= 100_000  # above the largest edge of any supported element
    energy = data[0, keep] / 1000
    cross_sections = data[1:, keep] * (0.602214076 / mass)
    if not np.all(np.diff(energy) > 0) or not np.all(cross_sections >= 0):
        raise ValueError("invalid XCOM cross sections")

    def interpolate(e, values):
        return np.exp(CubicSpline(np.log(e), np.log(values), bc_type="natural")(np.log(grid)))

    coherent, compton, photo = (interpolate(energy, row) for row in cross_sections[:3])
    # Remove the threshold factor before interpolation in the two pair channels.
    pair = np.zeros_like(grid)
    for threshold, values in zip((1022.0, 2044.0), cross_sections[3:], strict=True):
        positive = energy > threshold
        e = energy[positive]
        reduced = values[positive] / (1 - threshold / e) ** 3
        near = np.exp(np.polyval(np.polyfit(e[:3], np.log(reduced[:3]), 2), threshold))
        pair += np.maximum(0, 1 - threshold / grid) ** 3 * interpolate(
            np.r_[threshold, e], np.r_[near, reduced]
        )
    return np.column_stack((coherent + compton + photo + pair, compton, coherent, photo, pair))


def build(xcom, output):
    energy = interaction_grid()
    high = energy > 800
    with tarfile.open(xcom, "r:gz") as archive:
        rates = {
            z: high_energy_rates(archive, z, energy[high])
            for z in {z for _, elements in MATERIALS.values() for z in elements}
        }
    # 1-cos(theta) = 2 t^4 resolves the forward coherent peak. Integrate
    # with respect to solid angle and store a normalized bin probability.
    half_widths = np.diff(np.linspace(0, 1, 193) ** 4)
    angles = np.arccos(1 - 2 * (np.cumsum(half_widths) - half_widths / 2))
    coefficients = np.zeros((len(MATERIALS), len(energy), 6))
    probabilities = np.zeros((*coefficients.shape[:2], 2, len(angles)))
    fluorescence = np.zeros((len(MATERIALS), len(LINES)))
    for i, (name, (density, fractions)) in enumerate(MATERIALS.items()):
        np.testing.assert_allclose(sum(fractions.values()), 1.0, atol=1e-6)
        if name in FLUORESCENCE:
            emitter = FLUORESCENCE[name]
            fluorescence[i] = [xr.LineEnergy(emitter, k) for k in LINES]
            # XCOM tabulates photoelectric absorption without shell branching.
            # Retain the last xraylib line yield conditional on photoabsorption.
            line_ratio = np.array([xr.CS_FluorLine(emitter, k, 800.0) for k in LINES])
            line_ratio /= xr.CS_Photo(emitter, 800.0)
            coefficients[i, high, 3:5] = (
                fractions[emitter] * rates[emitter][:, 3, None] * line_ratio
            )
        for z, fraction in fractions.items():
            coefficients[i, high, :3] += fraction * rates[z][:, :3]
            coefficients[i, high, 5] += fraction * rates[z][:, 4]
        for j, e in enumerate(energy):
            for z, fraction in fractions.items():
                probabilities[i, j] += fraction * differential(z, e, angles)
                if high[j]:
                    continue
                coefficients[i, j, :3] += fraction * np.array(
                    [xr.CS_Total(z, e), xr.CS_Compt(z, e), xr.CS_Rayl(z, e)]
                )
                if z == FLUORESCENCE.get(name) and e > xr.EdgeEnergy(z, xr.K_SHELL):
                    coefficients[i, j, 3:5] = fraction * np.array(
                        [xr.CS_FluorLine(z, k, e) for k in LINES]
                    )
        coefficients[i] *= density * 100.0  # cm^2/g * g/cm^3 to m^-1
    probabilities *= half_widths
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    if np.any(coefficients[:, :, 1:].sum(axis=2) > coefficients[:, :, 0]):
        raise ValueError("scattering plus fluorescent yield exceeds interaction probability")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("invalid angular distribution")
    np.savez_compressed(
        output,
        materials=list(MATERIALS),
        density_g_cm3=[m[0] for m in MATERIALS.values()],
        energy_keV=energy,
        coefficients_m_inv=coefficients,
        fluorescence_keV=fluorescence,
        angular_probability=probabilities.astype(np.float32),
        library=f"xraylib {xr.__version__} and NIST XCOM 3.1",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xcom", type=Path, required=True, help="NIST XCOM.tar.gz")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.xcom, args.output)
