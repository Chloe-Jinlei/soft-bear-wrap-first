#!/usr/bin/env python3
"""Three synchronized views of the soft bear, the garment and both Pandas.

    python soft_film.py --run runs/soft
    python soft_film.py --run runs/soft --output build/check --stills-only --frames 0 -1

OpenGL/EGL, ffmpeg, ffprobe, Noto Sans CJK and Noto Sans Mono are required.
Each displayed state comes directly from replay-frames.npz. Only the camera
follows a smoothed path. The two smaller views use the same states as the main view.
"""

import argparse
import csv
import itertools
import json
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from fem_ipc.render import PANDA_XML, encoder, inspect_video, sample_indices, sha
from panda_film import CORNERS, Studio, fixed, load_panda
from rigid_film import font, orbit

ROOT = Path(__file__).resolve().parent
SIDES = ("left", "right")
LABELS = {
    "initial": "桌面初态",
    "approach": "夹爪接近衣片",
    "grasp": "夹取平铺衣片",
    "lift": "提起衣片",
    "align": "移向胸前",
    "wrap": "包裹躯干",
    "press": "压合背部魔术贴",
    "release": "松开衣片",
    "reposition": "移向衣摆",
    "reseal": "补压魔术贴",
    "retreat": "夹爪撤回",
    "settle": "观察衣片",
    "finish": "背部补压",
    "approach_paws": "移向袖口",
    "insert": "夹爪伸入袖口",
    "grip_paws": "合爪夹取熊掌",
    "pull": "夹爪向外拉动",
    "seat": "向内上方推整衣片",
    "hold": "夹爪保持与调整",
    "open": "张开夹爪",
    "withdraw": "撤爪与观察",
    "thread": "穿袖",
    "regrasp": "换抓熊掌",
    "grip": "夹取熊掌",
}
PAW = {
    "approach_paws",
    "insert",
    "grip_paws",
    "pull",
    "seat",
    "hold",
    "open",
    "regrasp",
    "grip",
}
BACK = {"press", "release", "reposition", "reseal", "retreat", "finish"}


def stage(raw):
    name = str(raw)
    for side in SIDES:
        if name.endswith("_" + side):
            return name[: -1 - len(side)], side
    return name, None


def caption(raw):
    name, side = stage(raw)
    title = LABELS.get(name, name.replace("_", " "))
    return {"left": "左侧 · ", "right": "右侧 · ", None: ""}[side] + title


def state_info(data, i):
    """Describe a committed state, keeping jaw travel distinct from contact."""
    return {
        "state": int(i),
        "time_s": float(data["time"][i]),
        "phase": str(data["phase"][i]),
        "caption_zh": caption(data["phase"][i]),
        "active_bonds": int(data["bonds"][i]) if "bonds" in data else None,
        "finger_joint_sum_mm": {
            side: float(data[side + "_qpos"][i, 7:9].sum() * 1000) for side in SIDES
        },
    }


def ease(x):
    t = float(np.clip(x, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def camera(yaw, pitch, target, height, fov=31.0):
    # Frustum height in metres at the target. Do not displace scene vertices.
    return orbit(yaw, pitch, target, height / (2 * np.tan(np.radians(fov / 2))), fov)


class Shots:
    def __init__(self, data, cfg, studio, wide_aspect):
        self.t = t = data["time"]
        self.phase = data["phase"]
        self.stages = [stage(p) for p in self.phase]
        self.h = float(cfg["table"]["height"])
        self.start_y = float(data["cloth"][0, :, 1].mean())
        self.duration = max(0.01, t[-1] - t[0])

        # Bound every recorded soft-body position, not just the rest pose.
        x = data["bear"]
        bounds = 0.5 * (
            x.max(1)[:, None] + x.min(1)[:, None] + CORNERS * np.ptp(x, axis=1)[:, None]
        )
        points = np.vstack([studio.workspace(data), bounds.reshape(-1, 3)])
        self.overview = fixed(points, wide_aspect, 0.0, 17.0)
        self.overhead = fixed(points, wide_aspect, 0.0, 90.0)

        with (
            np.load(ROOT / "assets/bear.npz") as b,
            np.load(ROOT / "assets/cotton.npz") as c,
        ):
            paw = np.stack([x[:, b[k + "_paw_indices"]].mean(1) for k in SIDES], axis=1)
            rim = np.stack(
                [data["cloth"][:, c[k + "_hole_indices"]].mean(1) for k in SIDES],
                axis=1,
            )
        self.displacement = np.linalg.norm(paw - paw[0], axis=2) * 1e3
        self.pads = data["tools"][:, :4, :3, 3].reshape(-1, 2, 2, 3)
        centers = self.pads.mean(2)
        sigma = max(1.0, 0.11 / np.median(np.diff(t))) if len(t) > 1 else 1.0
        self.paw = gaussian_filter1d(paw, sigma, axis=0, mode="nearest")
        self.rim = gaussian_filter1d(rim, sigma, axis=0, mode="nearest")
        self.centers = gaussian_filter1d(
            centers, max(1.0, sigma * 0.3), axis=0, mode="nearest"
        )
        self.begin = np.empty(len(t))
        self.end = np.empty(len(t))
        cuts = np.r_[0, 1 + np.where(self.phase[1:] != self.phase[:-1])[0], len(t)]
        self.number = np.zeros(len(t), dtype=int)
        for n, (a, b) in enumerate(itertools.pairwise(cuts), 1):
            self.begin[a:b] = t[a]
            self.end[a:b] = t[b - 1]
            self.number[a:b] = n

        def first(names, other):
            return next(
                (i for i, (s, _) in enumerate(self.stages) if s in names), other
            )

        self.lift = first({"lift"}, 0)
        self.contact = first({"grasp"}, self.lift)
        self.switch = first(PAW, len(t))
        self.closing = first(BACK, len(t) - 1)
        pad = data["tools"][self.closing, :4]
        tilt = np.degrees(
            np.arctan2(np.abs(pad[:, 1, 2]).mean(), np.abs(pad[:, 2, 2]).mean())
        )
        self.seam_pitch = float(np.clip(tilt + 6.0, 27.0, 58.0))
        self.pad_yaw = []
        for k, sign in enumerate((-1, 1)):
            v = self.pads[self.contact, k, 0] - self.pads[self.contact, k, 1]
            u = np.array([v[1], -v[0]])
            if abs(u[0]) < 0.2 * np.linalg.norm(u):
                if u[1] > 0:
                    u *= -1
            elif u[0] * sign < 0:
                u *= -1
            self.pad_yaw.append(float(np.degrees(np.arctan2(u[0], -u[1]))))

    def cameras(self, i):
        """Return the main camera, then either one or two secondary cameras."""
        s, side = self.stages[i]
        now = self.t[i]
        u = ease((now - self.begin[i]) / max(0.01, self.end[i] - self.begin[i]))
        h, y = self.h, self.start_y
        if i >= self.switch:
            # Frame both arms during bilateral pulls. For sequential moves,
            # ease the hero camera toward the indicated side over 0.55 s.
            sign = {"left": -1.0, "right": 1.0, None: 0.0}[side]
            if s in ("hold", "open", "withdraw", "settle"):
                sign = 0.0
            prev = max(0, int(np.searchsorted(self.t, self.begin[i])) - 1)
            prev_s, prev_side = self.stages[prev]
            old = (
                {"left": -1.0, "right": 1.0, None: 0.0}[prev_side]
                if prev_s in PAW - {"hold", "open"}
                else 0.0
            )
            a = ease((now - self.begin[i]) / 0.55)
            shift = old * (1.0 - a) + sign * a
            center = self.paw[i].mean(0)
            target = np.array([0.0, 0.067, 0.99]) * 0.66 + center * 0.34
            target[0] += shift * 0.079
            span = np.ptp(self.paw[i, :, 0])
            height = max(0.600, span * 1.29) - 0.11 * abs(shift)
            main = camera(shift * 23.0, 10.0, target, height)
            details = []
            for k, b in enumerate((-1.0, 1.0)):
                part = 0.55 * self.rim[i, k] + 0.45 * self.paw[i, k]
                spread = np.linalg.norm(self.paw[i, k] - self.rim[i, k])
                # Tilt below each wrist as the jaws approach. This remains
                # outside the toy and above the table throughout insertion.
                dist = np.linalg.norm(part - self.centers[i, k])
                close = ease((0.26 - dist) / 0.145)
                focus = part + [b * 0.006, 0.0, 0.004]
                extent = np.clip(0.14 + spread * 0.53, 0.148, 0.205)
                yaw = b * (95.0 + 16.0 * close)
                pitch = -5.0 - 54.0 * close
                distance = min(
                    0.19, (focus[2] - h - 0.022) / max(0.1, -np.sin(np.radians(pitch)))
                )
                fov = np.degrees(2 * np.arctan(0.5 * extent / distance))
                details.append(
                    (orbit(yaw, pitch, focus, distance, fov), ("左袖口", "右袖口")[k])
                )
            return main, details

        if s in ("initial", "approach", "grasp"):
            a = ease((now - self.t[0]) / max(0.01, self.t[self.lift] - self.t[0]))
            main = camera(
                -7.0 + 7.0 * a,
                48.0 - 14.0 * a,
                (0.0, 0.51 * y, h + 0.161 - 0.021 * a),
                1.058 - 0.036 * a,
            )
        elif s == "lift":
            main = camera(
                0.0,
                34.0 - 15.0 * u,
                (0.0, 0.51 * y * (1.0 - u) - 0.034 * u, h + 0.14 + 0.137 * u),
                1.022 - 0.054 * u,
            )
        elif s == "align":
            main = camera(
                0.0,
                19.0 - 4.0 * u,
                (0.0, -0.034 + 0.052 * u, h + 0.277 - 0.006 * u),
                0.968 - 0.07 * u,
            )
        elif s == "wrap":
            main = camera(
                -8.0 * u,
                15.0 - 6.0 * u,
                (0.0, 0.018 + 0.043 * u, h + 0.271 - 0.028 * u),
                0.898 - 0.29 * u,
            )
        elif s in BACK:
            main = camera(172.0, 10.0, (0.0, 0.102, h + 0.234), 0.54)
        else:
            main = camera(0.0, 11.0, (0.0, 0.055, h + 0.245), 0.612)

        if self.lift and self.t[self.contact] - 0.24 <= now < self.t[self.lift] + 0.35:
            details = []
            for k in range(2):
                aim = self.centers[i, k].copy()
                rise = max(0.0, aim[2] - h - 0.012)
                aim[2] += 0.005 - 0.23 * min(rise, 0.13)
                details.append(
                    (
                        camera(self.pad_yaw[k], 12.0, aim, 0.087 + 0.95 * rise, 23.0),
                        ("左夹爪", "右夹爪")[k],
                    )
                )
        elif s == "wrap" and u > 0.52:
            details = [(camera(180.0, 23.0, (0.0, 0.13, h + 0.248), 0.415), "背面")]
        elif s == "press" or (s == "release" and now < self.begin[i] + 0.22):
            aim = self.centers[i].mean(0) - [0.0, 0.0, 0.006]
            details = [(camera(180.0, self.seam_pitch, aim, 0.108, 39.0), "压合区")]
        elif s in BACK:
            details = [(camera(0.0, 8.0, (0.0, 0.05, h + 0.235), 0.555), "正面")]
        else:
            details = [(self.overhead, "俯视")]
        return main, details


class Plate:
    """One strong action frame, a continuous reference and a second angle."""

    ink = "#112837"
    accent = "#ffc283"
    text = "#f5f8f8"
    faint = "#aac3cb"

    def __init__(self, w, h):
        self.w, self.h = w, h
        unit = self.u
        self.top = unit(106)
        self.gap = unit(5)
        self.half = (h - self.top - self.gap) // 2
        self.col = round(self.half * 16 / 9)
        self.x = w - self.col
        self.hero = (self.x - self.gap, h - self.top)
        self.wide = (self.col, self.half)
        self.pair = ((self.col - self.gap) // 2, self.half)
        self.big = font("NotoSansCJK-Bold", unit(42))
        self.small = font("NotoSansCJK-Medium", unit(25))
        self.note = font("NotoSansCJK-Medium", unit(28))
        self.mono = font("NotoSansMono-Bold", unit(31))
        self.digit = font("NotoSansMono-Regular", unit(30))
        self.clock = font("NotoSansMono-Bold", unit(35))

    def u(self, v):
        return max(1, round(v * self.h / 1080))

    def label(self, pic, text):
        u = self.u
        d = ImageDraw.Draw(pic, "RGBA")
        w = round(self.small.getlength(text)) + u(34)
        d.rounded_rectangle(
            (u(14), u(14), u(14) + w, u(58)), radius=u(7), fill=(13, 34, 47, 185)
        )
        d.text((u(31), u(34)), text, fill=self.text, anchor="lm", font=self.small)
        return pic

    def compose(self, i, data, studio, shots):
        p = Image.new("RGB", (self.w, self.h), self.ink)
        hero, secondary = shots.cameras(i)
        p.paste(studio.draw(hero, *self.hero), (0, self.top))
        p.paste(
            self.label(studio.draw(shots.overview, *self.wide), "双臂全景"),
            (self.x, self.top),
        )
        size = self.wide if len(secondary) == 1 else self.pair
        for j, (camera_, label) in enumerate(secondary):
            img = self.label(studio.draw(camera_, *size), label)
            p.paste(img, (self.x if not j else self.w - size[0], self.h - self.half))

        d = ImageDraw.Draw(p)
        u = self.u
        y = self.top // 2 - u(3)
        t = shots.t[i]
        stage_label = caption(data["phase"][i])
        d.text((u(33), y), "软体熊穿衣", anchor="lm", fill=self.accent, font=self.note)
        d.line((u(207), y - u(21), u(207), y + u(21)), fill="#495f6e", width=u(2))
        d.text(
            (u(237), y),
            str(shots.number[i]).zfill(2),
            anchor="lm",
            fill=self.faint,
            font=self.mono,
        )
        d.text((u(300), y), stage_label, anchor="lm", fill=self.text, font=self.big)

        def right(x, label, f, color):
            d.text((self.w - u(x), y), label, anchor="rm", font=f, fill=color)

        right(33, f"{t:05.2f} s", self.clock, self.text)
        for x in [224, 506, 1080]:
            d.line(
                (self.w - u(x), y - u(19), self.w - u(x), y + u(19)),
                fill="#495f6e",
                width=u(2),
            )
        if "audit_overlay" in data:
            left, right_paw, both_clear, registered = data["audit_overlay"][i]
            for x, label, ok in [(1050, "左掌", left), (864, "右掌", right_paw)]:
                d.text(
                    (self.w - u(x), y),
                    label,
                    anchor="lm",
                    font=self.note,
                    fill=self.faint,
                )
                d.text(
                    (self.w - u(x - 70), y),
                    "穿出" if ok else "未全出",
                    anchor="lm",
                    font=self.small,
                    fill="#7be3c1" if ok else self.accent,
                )
            right(530, "指垫离开" if both_clear else "指垫邻近", self.small, self.faint)
            for dy, label, val in [
                (-19, "粘合", int(data["bonds"][i])),
                (19, "对齐", registered),
            ]:
                d.text(
                    (self.w - u(476), y + round(dy * self.h / 1080)),
                    label,
                    anchor="lm",
                    font=self.small,
                    fill=self.faint,
                )
                d.text(
                    (self.w - u(250), y + round(dy * self.h / 1080)),
                    f"{val}/68",
                    anchor="rm",
                    font=self.mono,
                    fill="#7be3c1" if val == 68 else self.accent,
                )
        else:
            right(343, "激活粘合点", self.note, self.faint)
            right(
                264,
                str(int(data["bonds"][i])) if "bonds" in data else "—",
                self.mono,
                self.accent,
            )
            right(864, "熊掌位移 (mm)", self.note, self.faint)
            right(810, "左", self.note, self.faint)
            right(697, f"{shots.displacement[i, 0]:.1f}", self.digit, self.text)
            right(640, "右", self.note, self.faint)
            right(531, f"{shots.displacement[i, 1]:.1f}", self.digit, self.text)
        progress = (t - shots.t[0]) / shots.duration
        d.rectangle((0, self.top - u(4), self.w, self.top - 1), fill="#49606b")
        d.rectangle(
            (0, self.top - u(4), round(self.w * progress), self.top - 1),
            fill=self.accent,
        )
        return p


def render(args, out):
    start = time.monotonic()
    data, cfg, digest = load_panda(args.run)
    t = data["time"]
    overlay = {}
    if args.audit_overlay:
        audit = args.run / "audit"
        summary = json.loads((audit / "summary.json").read_text())
        if summary["archive_sha256"] != digest or summary["quick"]:
            raise ValueError("A complete audit of this trajectory is required")
        paths = [audit / "frames.csv", audit / "alignment-history.csv"]
        overlay = {p.name: sha(p) for p in paths}
        rows = []
        with paths[0].open() as f, paths[1].open() as g:
            for i, a, b in zip(
                range(len(t)), csv.DictReader(f), csv.DictReader(g), strict=True
            ):
                for row in (a, b):
                    if (
                        int(row["frame"]) != i
                        or abs(float(row["time_s"]) - t[i]) > 1e-7
                        or int(row["active_bonds"]) != int(data["bonds"][i])
                    ):
                        raise ValueError("Audit and film timeline mismatch")
                rows.append(
                    (
                        a["left_fully_out"] == "True",
                        a["right_fully_out"] == "True",
                        a["all_pads_clear"] == "True",
                        int(b["pair_geometry_count"]),
                    )
                )
        data["audit_overlay"] = rows
    indices = [] if args.stills_only else sample_indices(t, args.fps).tolist()
    cuts = np.r_[0, 1 + np.flatnonzero(data["phase"][1:] != data["phase"][:-1]), len(t)]
    if args.frames:
        stills = {int(np.arange(len(t))[i]) for i in args.frames}
    else:
        stills = {0, len(t) - 1} | {
            int((i + j - 1) // 2) for i, j in itertools.pairwise(cuts)
        }
    steps = sorted(set(indices) | stills)
    repeats = np.bincount(indices, minlength=len(t))
    studio = Studio(cfg, data, args.scale)
    plate = Plate(args.width, args.height)
    shots = Shots(data, cfg, studio, plate.col / plate.half)
    meta = {
        "archive_sha256": digest,
        "audit_overlay_sha256": overlay,
        "sources": {
            f: sha(ROOT / f)
            for f in (
                "soft_film.py",
                "panda_film.py",
                "rigid_film.py",
                "fem_ipc/render.py",
                "fem_ipc/fingers.py",
                "fem_ipc/pads.py",
                "assets/bear.npz",
                "assets/cotton.npz",
                "assets/bear_fur.png",
                "assets/cotton_weave.png",
            )
        },
        "panda_xml_sha256": sha(PANDA_XML),
        "device": studio.device,
        "visual_meshes_per_arm": len(studio.links) // 2,
        "scale": args.scale,
        "fps": args.fps,
        "state_indices": indices,
        "phases": [
            {"first": state_info(data, i), "last": state_info(data, j - 1)}
            for i, j in itertools.pairwise(cuts)
        ],
        "phase_note_zh": "阶段名称表示控制器动作。release 对应松开衣片，open 对应拉掌后张开夹爪。实际抓持、指垫脱离和穿袖状态见本次几何与接触核验。",
        "pad_half_extents_m": data["tool_half"][:4].tolist(),
        "pad_order": [
            "left/left_finger",
            "left/right_finger",
            "right/left_finger",
            "right/right_finger",
        ],
        "pad_note_zh": "四块指垫按每步记录的完整仿射变换显示。finger_joint_sum_mm 是每台机械臂两个手指滑动关节的实测位置之和，不能据此判定指垫净间距或接触状态。",
        "stills": {},
        "videos": {},
        "method": "All views use the same committed meshes, recorded pad transforms and joint FK. Nearest recorded time samples include the final state. Cameras are smoothed independently of simulation.",
        "metrics": "Euclidean displacement of each paw sample centroid from the first frame in millimetres. Active strip contact bonds are counted separately. Neither quantity tests sleeve passage or geometric alignment.",
    }
    out.mkdir()
    path = out / "sequence.mp4"
    writer = (
        encoder(path, args.width, args.height, args.fps, args.crf)
        if indices
        else nullcontext()
    )
    with writer as pipe:
        for j, i in enumerate(steps, 1):
            studio.update(data, i)
            pic = plate.compose(i, data, studio, shots)
            if i in stills:
                name = f"sequence-{i:05d}.png"
                pic.save(out / name, compress_level=4)
                meta["stills"][name] = {
                    **state_info(data, i),
                    "paw_displacement_mm": shots.displacement[i].tolist(),
                }
            if repeats[i]:
                buf = pic.tobytes()
                for _ in range(repeats[i]):
                    pipe.write(buf)
            if j in (1, len(steps)) or not j % 100:
                print(
                    f"{j}/{len(steps)} states, {time.monotonic() - start:.1f} s",
                    flush=True,
                )
    if indices:
        meta["videos"][path.name] = inspect_video(
            path, len(indices), args.fps, args.width, args.height
        )
    if sha(args.run / "replay-frames.npz") != digest:
        raise RuntimeError("Replay changed while rendering")
    meta["elapsed_s"] = time.monotonic() - start
    (out / "render.json").write_text(
        json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--output", type=Path, help="New directory, defaults to RUN/film")
    cli.add_argument(
        "--frames", nargs="+", type=int, help="Still state indices, -1 is the last"
    )
    cli.add_argument(
        "--audit-overlay",
        action="store_true",
        help="Show audited paw passage, pad clearance and bond/registration counts",
    )
    cli.add_argument("--stills-only", action="store_true")
    cli.add_argument("--width", type=int, default=1920)
    cli.add_argument("--height", type=int, default=1080)
    cli.add_argument("--scale", type=float, choices=(1.0, 1.5, 2.0), default=1.5)
    cli.add_argument("--fps", type=int, default=30)
    cli.add_argument("--crf", type=int, default=17)
    a = cli.parse_args()
    if (
        a.width * 9 != a.height * 16
        or a.height < 360
        or a.height % 2
        or a.width % 2
        or a.fps <= 0
    ):
        cli.error("Use even 16:9 dimensions, height >= 360 and positive FPS")
    target = (a.output or a.run / "film").resolve()
    if target.exists():
        cli.error("Choose a new output directory")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "film"
        render(a, staged)
        staged.rename(target)
    print(target)
