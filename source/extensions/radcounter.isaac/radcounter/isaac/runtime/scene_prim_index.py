"""Notice-invalidated USD radiation membership index."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any


class RadiationPrimIndex:
    """Index radiation-related prims and invalidate on USD composition/schema edits."""

    _membership_attributes = frozenset(
        {
            "rad:role",
            "rad:material:id",
            "rad:source:type",
            "rad:detector:id",
        }
    )

    def __init__(self, stage, *, on_change: Callable[[Any], None] | None = None) -> None:
        """Use USD notices when supported; custom test stages keep exhaustive scans."""
        self.stage = stage
        self._dirty = True
        self._groups = {}
        self._listener = None
        self._on_change = on_change
        self.rebuild_count = 0
        try:
            from pxr import Tf, Usd
        except ImportError:
            return
        if not isinstance(stage, Usd.Stage):
            return
        reference = weakref.ref(self)

        def changed(notice, _sender):
            """Invalidate membership only; motion and numeric changes stay cheap."""
            target = reference()
            if target is None:
                return
            if any(
                not path.IsPropertyPath() or path.name in target._membership_attributes
                for path in notice.GetResyncedPaths()
            ) or any(
                path.IsPropertyPath() and path.name in target._membership_attributes
                for path in notice.GetChangedInfoOnlyPaths()
            ):
                target._dirty = True
            if target._on_change is not None:
                target._on_change(notice)

        self._callback = changed
        self._listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._callback, stage)
        self._finalizer = weakref.finalize(self, self._listener.Revoke)

    @property
    def observes_changes(self) -> bool:
        return self._listener is not None

    @staticmethod
    def _attribute(prim, name):
        """Read an authored public classification attribute without numerical state."""
        attribute = prim.GetAttribute(name)
        return attribute.Get() if attribute and attribute.HasAuthoredValueOpinion() else None

    @staticmethod
    def _authored(prim, name):
        """Retain even malformed authored values for the runtime's validation."""
        attribute = prim.GetAttribute(name)
        return bool(attribute and attribute.HasAuthoredValueOpinion())

    def prims(self, group: str):
        """Return current members, retaining malformed-source validation candidates."""
        if group not in {"geometry", "detectors", "sources"}:
            raise ValueError("unknown radiation prim group")
        if self._dirty or self._listener is None:
            groups = {"geometry": [], "detectors": [], "sources": []}
            for prim in self.stage.Traverse():
                role = self._attribute(prim, "rad:role")
                if self._authored(prim, "rad:material:id"):
                    groups["geometry"].append(prim)
                if role in {"detector", "detector_station"}:
                    groups["detectors"].append(prim)
                if self._authored(prim, "rad:source:type") or role in {
                    "source",
                    "contaminated_surface",
                }:
                    groups["sources"].append(prim)
            self._groups = {name: tuple(items) for name, items in groups.items()}
            self.rebuild_count += 1
            self._dirty = False
        return self._groups[group]

    def close(self) -> None:
        """Release the stage notice subscription explicitly when the host closes."""
        if self._listener is not None:
            self._finalizer()
            self._listener = None
