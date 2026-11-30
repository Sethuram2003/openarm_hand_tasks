# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Plot a saved tactile map: contacts, reconstructed surface (coloured by uncertainty), recognised and true shapes.

    python scripts/tactile_map_view.py outputs/tactile_mapping/<task>/<time>/env0
    python scripts/tactile_map_view.py <folder> --animate --save growth.gif   # the map growing touch by touch

Needs only numpy and matplotlib (no simulator).
"""

import argparse
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation


def box_edges(center, size, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(size) / 2
    corners = corners @ R.T + np.asarray(center)
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return [corners[[a, b]] for a, b in edges]


def sphere_lines(center, radius, n=12):
    t = np.linspace(0, 2 * math.pi, 60)
    lines = []
    for lat in np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 2)[1:-1]:
        lines.append(np.c_[np.cos(t) * math.cos(lat), np.sin(t) * math.cos(lat), np.full_like(t, math.sin(lat))])
    for lon in np.linspace(0, math.pi, n // 2, endpoint=False):
        lines.append(np.c_[np.cos(t) * math.cos(lon), np.cos(t) * math.sin(lon), np.sin(t)])
    return [line * radius + np.asarray(center) for line in lines]


def shape_lines(desc: dict):
    if desc["kind"] == "sphere":
        return sphere_lines(desc["center"], desc["radius"])
    if desc["kind"] == "box":
        return box_edges(desc["center"], desc["size"], desc.get("yaw", 0.0))
    r, h = desc["size"][0] / 2, desc["size"][2] / 2
    t = np.linspace(0, 2 * math.pi, 60)
    c = np.asarray(desc["center"])
    return [np.c_[np.cos(t) * r, np.sin(t) * r, np.full_like(t, z)] + c for z in (-h, h)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="An env<k> folder written by scripts/tactile_explore.py")
    parser.add_argument("--animate", action="store_true", help="Replay the contacts in the order they were felt.")
    parser.add_argument("--save", default=None, help="Save the figure (.png) or the animation (.gif / .mp4).")
    args = parser.parse_args()

    data = np.load(os.path.join(args.folder, "map.npz"))
    with open(os.path.join(args.folder, "summary.json")) as f:
        summary = json.load(f)
    objects = summary["objects"]
    truths = summary.get("ground_truth", [])
    fig = plt.figure(figsize=(6 * max(len(objects), 1), 6))
    axes = []
    for k, obj in enumerate(objects):
        oid = obj["id"]
        ax = fig.add_subplot(1, max(len(objects), 1), k + 1, projection="3d")
        axes.append(ax)
        P = data[f"object{oid}_points"]
        arms = data[f"object{oid}_arms"]
        V, F, S = (
            data[f"object{oid}_surface_verts"],
            data[f"object{oid}_surface_faces"],
            data[f"object{oid}_surface_std"],
        )
        if len(F):
            tri = ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=F, cmap="RdYlGn_r", linewidth=0, alpha=0.55)
            tri.set_array(S[F].mean(axis=1) * 1000)
            tri.set_clim(0, 8)
        shape = obj.get("shape")
        if shape:
            est = dict(shape, center=shape["center_env"], yaw=math.radians(shape["yaw_env_deg"]))
            for line in shape_lines(est):
                ax.plot(*line.T, color="tab:blue", lw=1.0)
        ev = obj.get("evaluation", {})
        truth = next((t for t in truths if t.get("name") == ev.get("matched")), None)
        if truth:
            for line in shape_lines(truth):
                ax.plot(*line.T, color="k", lw=0.6, ls="--")
        colors = np.where(arms[:, None] <= 0, [[1.0, 0.45, 0.05]], [[0.05, 0.6, 1.0]])
        sc = ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=colors, s=14, depthshade=False)
        title = shape["description"] if shape else f"object {oid}"
        if "chamfer_mm" in ev:
            title += f"\nsurface error {ev['chamfer_mm']:.1f} mm, {len(P)} contacts"
        ax.set_title(title, fontsize=10)
        c = P.mean(0)
        half = 0.045
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_zlim(max(c[2] - half, -0.005), c[2] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        obj["_scatter"], obj["_P"], obj["_T"] = sc, P, data[f"object{oid}_times"]
    fig.suptitle("Tactile map: contacts (orange right / cyan left hand), surface coloured by uncertainty "
                 "(green sure, red unknown), recognised shape (blue), true shape (dashed)", fontsize=9)  # fmt: skip
    if args.animate and objects:
        t_end = max(float(o["_T"].max()) for o in objects if len(o["_T"]))
        frames = np.linspace(0, t_end, 120)

        def update(t):
            artists = []
            for o in objects:
                m = o["_T"] <= t
                o["_scatter"]._offsets3d = tuple(o["_P"][m].T)
                artists.append(o["_scatter"])
            return artists

        anim = animation.FuncAnimation(fig, update, frames=frames, interval=60, blit=False)
        if args.save:
            anim.save(args.save, writer="pillow" if args.save.endswith(".gif") else None, fps=15)
            print(f"saved {args.save}")
            return
    elif args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"saved {args.save}")
        return
    plt.show()


if __name__ == "__main__":
    main()
