"""Which inside and outside label a scene category name gets."""
from __future__ import annotations

INSIDE, OUTSIDE = 0, 1
INSIDE_ENDINGS = ("indoor", "interior")
OUTSIDE_ENDINGS = ("outdoor", "exterior")


def places_io_labels(text: str) -> dict[str, int]:
    """Parse the official `IO_places365.txt` (lines such as `/a/airfield 2`, 1 inside, 2 outside) into a map from the
    category name (spaces, no underscores or slashes) to 0 for inside and 1 for outside. The line number is the
    category number of Places365."""
    out = {}
    for line in text.split("\n"):
        if line.strip():
            path, io = line.split()
            name = path.split("/", 2)[2].replace("/", " ").replace("_", " ")
            if io not in ("1", "2"):
                raise ValueError(f"unknown inside or outside value {io!r}")
            out[name] = INSIDE if io == "1" else OUTSIDE
    return out


def places_ids(text: str) -> list[int]:
    """Inside (0) or outside (1) for category numbers 0, 1, 2 ... of Places365."""
    ids = []
    for line in text.split("\n"):
        if line.strip():
            ids.append(INSIDE if line.split()[1] == "1" else OUTSIDE)
    return ids


def sun_label(name: str, places: dict[str, int]) -> int | None:
    """Inside or outside for a SUN397 category name, or None when it cannot be told from the rules: an exact name of
    Places365 first, then a name that ends in indoor or interior (inside), outdoor or exterior (outside)."""
    name = name.strip().lower()
    if name in places:
        return places[name]
    last = name.split(" ")[-1]
    if last in INSIDE_ENDINGS:
        return INSIDE
    if last in OUTSIDE_ENDINGS:
        return OUTSIDE
    return None
