"""Fetch only the CC0 PBR maps used in the gallery. See README for credits."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

SURFACES = (
    "concrete_wall_008",
    "concrete_layers_02",
    "rusty_metal_04",
    "metal_plate_02",
    "rusty_metal_02",
    "concrete_floor_01",
)


def fetch(path):
    surface, channel = path
    target = Path("maps") / f"{surface}_{channel}_2k.jpg"
    if target.is_file():
        return
    url = f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{surface}/{target.name}"
    request = Request(url, headers={"User-Agent": "RadInterAct/1.0 (public research scene)"})
    with urlopen(request, timeout=90) as response:
        jpg = response.read()
    if not jpg.startswith(bytes([255, 216])) or len(jpg) < 8192:
        raise ValueError(f"Missing texture {url}")
    partial = target.with_suffix(".part")
    partial.write_bytes(jpg)
    partial.replace(target)


if __name__ == "__main__":
    Path("maps").mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, ((s, k) for s in SURFACES for k in ("diff", "nor_gl", "rough"))))
