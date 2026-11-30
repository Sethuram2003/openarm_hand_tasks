# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Live view of the tactile map in its own window, next to the simulator.

* ``rerun`` (preferred): opens the Rerun viewer (``pip install rerun-sdk``, or Isaac Lab's ``rerun`` extra). It shows
  the object model in 3D - contacts coloured by finger, the reconstructed surface coloured by uncertainty, the
  recognised shape, the direction of gravity - and plots every fingertip force and both IMUs over time, with a
  timeline you can scrub back.
* ``matplotlib``: a 3D plot in a separate process (no extra dependency), refreshed about twice a second.

:func:`make_live_view` picks what is available (``kind="auto"``); every method is a no-op on :class:`NullView`.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
import time

import numpy as np

# finger colours: right hand warm, left hand cool (thumb, index, middle, ring, pinky)
FINGER_COLORS = np.array(
    [
        [255, 80, 40], [255, 140, 0], [255, 200, 0], [230, 90, 160], [170, 60, 40],
        [0, 170, 255], [0, 220, 200], [90, 120, 255], [150, 220, 60], [40, 90, 160],
    ],
    dtype=np.uint8,
)  # fmt: skip
"""Colour of contact label k = 5 * hand + finger (hand 0 = right, 1 = left)."""


def uncertainty_colors(std: np.ndarray) -> np.ndarray:
    """Green (known to 2 mm) -> yellow (5 mm) -> red (unknown, >= 10 mm)."""
    t = np.clip((np.asarray(std) - 0.002) / 0.008, 0.0, 1.0)
    r = np.clip(2 * t, 0, 1)
    g = np.clip(2 * (1 - t), 0, 1)
    return (np.stack([r, g, np.full_like(t, 0.15)], axis=1) * 255).astype(np.uint8)


def shape_lines(kind: str, center: np.ndarray, size: np.ndarray, rotation: np.ndarray | None = None,
                radius: float | None = None) -> list[np.ndarray]:  # fmt: skip
    """Wireframe polylines of a recognised primitive."""
    R = np.eye(3) if rotation is None else np.asarray(rotation)
    c = np.asarray(center, dtype=float)
    t = np.linspace(0, 2 * np.pi, 48)
    if kind == "sphere":
        r = float(radius)
        circles = [
            np.c_[np.cos(t), np.sin(t), 0 * t],
            np.c_[np.cos(t), 0 * t, np.sin(t)],
            np.c_[0 * t, np.cos(t), np.sin(t)],
        ]
        return [r * cc @ R.T + c for cc in circles]
    if kind == "cylinder":
        r, h = float(radius), float(size[2]) / 2
        rings = [np.c_[r * np.cos(t), r * np.sin(t), np.full_like(t, z)] for z in (-h, h)]
        posts = [
            np.array([[r * np.cos(a), r * np.sin(a), -h], [r * np.cos(a), r * np.sin(a), h]])
            for a in (0, 1.57, 3.14, 4.71)
        ]
        return [p @ R.T + c for p in rings + posts]
    half = np.asarray(size, dtype=float) / 2
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return [corners[[a, b]] @ R.T + c for a, b in edges]


class NullView:
    """Does nothing (no viewer available or requested)."""

    kind = "none"

    def set_time(self, t: float) -> None: ...

    def contacts(self, points: np.ndarray, labels: np.ndarray) -> None: ...

    def surface(self, verts: np.ndarray, faces: np.ndarray, std: np.ndarray) -> None: ...

    def shape(self, kind: str | None, center=None, size=None, rotation=None, radius=None, text: str = "") -> None: ...

    def arrow(self, name: str, origin: np.ndarray, vector: np.ndarray) -> None: ...

    def scalar(self, name: str, value: float) -> None: ...

    def text(self, message: str) -> None: ...

    def close(self) -> None: ...


class RerunView(NullView):
    """Streams to a Rerun viewer window."""

    kind = "rerun"

    def __init__(self, app_id: str = "tactile_map", spawn: bool = True):
        import rerun as rr

        self.rr = rr
        rr.init(app_id, spawn=spawn)
        self._scalar = getattr(rr, "Scalars", None) or rr.Scalar
        rr.log("object", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    def set_time(self, t: float) -> None:
        rr = self.rr
        if hasattr(rr, "set_time"):
            try:
                rr.set_time("sim_time", duration=float(t))
                return
            except TypeError:
                pass
        rr.set_time_seconds("sim_time", float(t))

    def contacts(self, points, labels) -> None:
        rr = self.rr
        if len(points):
            rr.log("object/contacts", rr.Points3D(np.asarray(points), colors=FINGER_COLORS[np.asarray(labels) % 10],
                                                  radii=0.0022))  # fmt: skip

    def surface(self, verts, faces, std) -> None:
        rr = self.rr
        if len(faces):
            rr.log("object/surface", rr.Mesh3D(vertex_positions=np.asarray(verts), triangle_indices=np.asarray(faces),
                                               vertex_colors=uncertainty_colors(std)))  # fmt: skip

    def shape(self, kind, center=None, size=None, rotation=None, radius=None, text: str = "") -> None:
        rr = self.rr
        if kind is None:
            return
        strips = shape_lines(kind, center, size, rotation, radius)
        rr.log("object/shape", rr.LineStrips3D(strips, colors=[[80, 140, 255]], radii=0.0008))
        if text:
            rr.log("summary", rr.TextDocument(text))

    def arrow(self, name, origin, vector) -> None:
        rr = self.rr
        rr.log(f"object/{name}", rr.Arrows3D(origins=[np.asarray(origin)], vectors=[np.asarray(vector)]))

    def scalar(self, name, value) -> None:
        self.rr.log(f"plots/{name}", self._scalar(float(value)))

    def text(self, message) -> None:
        self.rr.log("events", self.rr.TextLog(message))


def _matplotlib_worker(q: mp.Queue) -> None:  # pragma: no cover - runs in a separate process with a window
    import matplotlib.pyplot as plt

    plt.ion()
    fig = plt.figure("Tactile map (object frame)", figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    plt.show(block=False)
    last = None
    while True:
        try:
            msg = q.get(timeout=0.1)
            if msg is None:
                break
            last = msg
        except queue.Empty:
            pass
        if last is not None:
            ax.cla()
            P, L = last["points"], last["labels"]
            if len(P):
                ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=FINGER_COLORS[L % 10] / 255.0, s=10, depthshade=False)
            V, F, S = last["verts"], last["faces"], last["std"]
            if len(F):
                tri = ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=F, cmap="RdYlGn_r", alpha=0.45, linewidth=0)
                tri.set_array(S[F].mean(1) * 1000.0)
                tri.set_clim(2, 10)
            for line in last["lines"]:
                ax.plot(*line.T, color="tab:blue", lw=1.0)
            if len(P):
                c, h = P.mean(0), max(0.04, float(np.ptp(P, axis=0).max()) * 0.75)
                ax.set_xlim(c[0] - h, c[0] + h)
                ax.set_ylim(c[1] - h, c[1] + h)
                ax.set_zlim(c[2] - h, c[2] + h)
            ax.set_box_aspect((1, 1, 1))
            ax.set_title(last["title"], fontsize=9)
            last = None
        plt.pause(0.05)


class MatplotlibView(NullView):
    """A 3D plot in a separate process, refreshed at most ``rate`` times per second."""

    kind = "matplotlib"

    def __init__(self, rate: float = 2.0):
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=2)
        self.proc = ctx.Process(target=_matplotlib_worker, args=(self.q,), daemon=True)
        self.proc.start()
        self.period = 1.0 / rate
        self._next = 0.0
        self.state = {
            "points": np.zeros((0, 3)), "labels": np.zeros(0, dtype=int), "verts": np.zeros((0, 3)),
            "faces": np.zeros((0, 3), dtype=int), "std": np.zeros(0), "lines": [], "title": "touching...",
        }  # fmt: skip

    def _push(self) -> None:
        now = time.monotonic()
        if now < self._next or not self.proc.is_alive():
            return
        self._next = now + self.period
        with contextlib.suppress(queue.Full):
            self.q.put_nowait(dict(self.state))

    def contacts(self, points, labels) -> None:
        self.state["points"], self.state["labels"] = np.asarray(points), np.asarray(labels, dtype=int)
        self._push()

    def surface(self, verts, faces, std) -> None:
        self.state["verts"], self.state["faces"], self.state["std"] = (
            np.asarray(verts),
            np.asarray(faces),
            np.asarray(std),
        )
        self._push()

    def shape(self, kind, center=None, size=None, rotation=None, radius=None, text: str = "") -> None:
        if kind is not None:
            self.state["lines"] = shape_lines(kind, center, size, rotation, radius)
            self.state["title"] = text.split("\n")[0] if text else kind
            self._push()

    def close(self) -> None:
        with contextlib.suppress(queue.Full):
            self.q.put_nowait(None)


def make_live_view(kind: str = "auto", app_id: str = "tactile_map") -> NullView:
    """A live view of the requested kind ("auto", "rerun", "matplotlib" or "none"); falls back gracefully."""
    if kind in ("auto", "rerun"):
        try:
            return RerunView(app_id)
        except Exception as exc:  # rerun missing or no display
            if kind == "rerun":
                print(f"[tactile] Rerun live view unavailable ({exc}); falling back to matplotlib.")
    if kind in ("auto", "rerun", "matplotlib"):
        try:
            return MatplotlibView()
        except Exception as exc:
            print(f"[tactile] Matplotlib live view unavailable ({exc}); running without a live view.")
    return NullView()
