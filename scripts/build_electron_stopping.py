"""Read NIST ESTAR default electron tables (10 keV through 3 MeV).

Save the ESTAR text-only output for each material as estar-NNN.html in
--estar-dir. There is no transport or detector simulation in this conversion.
Source: https://physics.nist.gov/PhysRefData/Star/Text/ESTAR-t.html
"""

import argparse
import re
from pathlib import Path

import numpy as np

RADIATION = Path(__file__).resolve().parents[1] / "radcounter/core/radiation"
NAMES = {
    6: "AMORPHOUS CARBON",
    13: "ALUMINUM",
    26: "IRON",
    82: "LEAD",
    104: "AIR, DRY (NEAR SEA LEVEL)",
    144: "CONCRETE, PORTLAND",
    276: "WATER, LIQUID",
}
ROWS = {"air": 104, "water": 276, "concrete": 144, "aluminum": 13, "lead": 82}


def read_estar(folder, material):
    page = (folder / f"estar-{material:03d}.html").read_text()
    section = page.split("<pre>", 1)[-1].split("</pre>", 1)[0]
    lines = re.split(r"<br\s*/?>", section)
    if lines[0].strip() != "Electrons in  " + NAMES[material]:
        raise ValueError(f"wrong material in ESTAR {material}")
    lines = lines[next(i for i, s in enumerate(lines) if "KINETIC" in s) + 1 :]
    values = np.array(
        [line.split() for line in lines if re.match(r"\s*\d\.\d+[Ee][+-]\d+", line)],
        dtype=float,
    )
    data = values[values[:, 0] <= 3]
    if (
        data.shape[1] != 7
        or not np.isfinite(data).all()
        or (data[:, :6] <= 0).any()
        or (np.diff(data[:, [0, 4, 5]], axis=0) <= 0).any()
        or data[0, 0] != 0.01
        or data[-1, 0] != 3
    ):
        raise ValueError(f"invalid energy, stopping power, range or yield for {material}")
    return data


def steel(iron, carbon):
    """Apply mass additivity to stopping powers before integrating over energy."""
    energy = iron[:, 0]
    np.testing.assert_array_equal(carbon[:, 0], energy)
    collision, radiation = (0.98 * iron[:, 1:3] + 0.02 * carbon[:, 1:3]).T
    total = collision + radiation
    # The initial 0–10 keV residuals use the tabulated pure material values.
    initial = 0.98 * iron[0] + 0.02 * carbon[0]

    def integral(v, first):
        return first + np.r_[0, np.cumsum(0.5 * (v[:-1] + v[1:]) * np.diff(energy))]

    ranges = integral(1 / total, initial[4])
    yield_ratio = integral(radiation / total, initial[5] * energy[0]) / energy
    return np.column_stack((energy, ranges, yield_ratio))


def build(folder, output):
    table = {m: read_estar(folder, m) for m in NAMES}
    rows = {name: table[number][:, [0, 4, 5]] for name, number in ROWS.items()}
    rows["steel"] = steel(table[26], table[6])
    with np.load(RADIATION / "photon_interactions.npz") as data:
        names, density = data["materials"], data["density_g_cm3"]
    # Kinetic energy in keV, CSDA range in metres, energy yield as a fraction.
    # Include the origin for the last 10 keV of range / energy interpolation.
    values = np.stack([np.vstack((np.zeros(3), rows[m])) for m in names])
    values[:, :, 0] *= 1000
    values[:, :, 1] /= 100 * density[:, None]
    np.savez_compressed(output, materials=names, density_g_cm3=density, stopping=values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estar-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RADIATION / "electron_stopping.npz")
    args = parser.parse_args()
    build(args.estar_dir, args.output)
