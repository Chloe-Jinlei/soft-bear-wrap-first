"""Compare physical trials. A passing integrity check alone is not a pass here."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(folder, filename):
    return json.loads((folder / filename).read_text(encoding="utf-8"))


def analyze(folder):
    audit = folder / "audit"
    summary = read(audit, "summary.json")
    if (
        summary["quick"]
        or summary["omitted_checks"]
        or len(summary["checks"]) != 53
        or len(summary["strict_checks"]) != 9
    ):
        raise ValueError(f"Need the complete 53 + 9 checks in {folder}")
    with (folder / "replay-frames.npz").open("rb") as source:
        if (
            hashlib.file_digest(source, "sha256").hexdigest()
            != summary["archive_sha256"]
        ):
            raise ValueError(
                f"The audit does not match the saved trajectory in {folder}"
            )
    with (audit / "frames.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def col(name, kind=float):
        return np.asarray([kind(a[name]) for a in rows])

    def flags(name):
        return col(name, {"True": True, "False": False}.__getitem__)

    t = col("time_s")
    free = np.logical_and.accumulate(flags("all_pads_clear")[::-1])[::-1]
    both = flags("left_fully_out") & flags("right_fully_out")
    np.testing.assert_array_equal(both, flags("both_fully_out"))
    np.testing.assert_equal(int(free.sum()), summary["release"]["free_states"])
    with (
        np.load(audit / "alignment-100hz.npz") as reg,
        np.load(folder / "replay-frames.npz") as data,
    ):
        np.testing.assert_allclose(t, reg["time_s"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(t, data["time"], atol=1e-8, rtol=0)
        on = reg["active"].reshape(len(t), 68).astype(bool)
        aligned = reg["geometry_ok"].reshape(len(t), 68).astype(bool)
        np.testing.assert_array_equal(on.sum(1), data["bonds"])
        np.testing.assert_array_equal(on.sum(1), col("active_bonds", int))
        for key in ("bindings_count", "bear_aimed_count", "rim_aimed_count"):
            np.testing.assert_array_equal(data[key], 0)
        control = data["control"]
    if len(t) != summary["frames"] or len(t) != len(control):
        raise ValueError("Inconsistent trajectory lengths")
    joint = on & aligned

    def interval(mask):
        if not mask.any():
            return None
        left, right = np.flatnonzero(mask)[[0, -1]]
        return {
            "start_s": round(float(t[left]), 2),
            "end_s": round(float(t[right]), 2),
            "samples": int(mask.sum()),
            "both_fully_out_samples": int(both[mask].sum()),
            "minimum_active": int(on[mask].sum(1).min()),
            "minimum_aligned": int(aligned[mask].sum(1).min()),
            "minimum_active_and_aligned": int(joint[mask].sum(1).min()),
            "same_pairs_always_active_and_aligned": int(joint[mask].all(0).sum()),
            "minimum_paw_depth_mm": {
                k: float(col(k + "_paw_min_mm")[mask].min()) for k in ("left", "right")
            },
            "lowest_mean_depth_mm": {
                k: float(col(k + "_paw_mean_mm")[mask].min()) for k in ("left", "right")
            },
        }

    opening = np.flatnonzero(col("phase", str) == "open")
    if not len(opening):
        raise ValueError(f"No commanded opening in {folder}")
    during_open = np.arange(len(t)) >= opening[0]
    ok = bool(
        all(summary["checks"].values())
        and all(summary["strict_checks"].values())
        and free.sum() > 1
        and both[free].all()
        and joint[free].all()
    )
    return {
        "archive_sha256": summary["archive_sha256"],
        "physical_passes": sum(summary["checks"].values()),
        "physical_failures": summary["failed_checks"],
        "strict_passes": sum(summary["strict_checks"].values()),
        "strict_failures": summary["failed_strict_checks"],
        "time_s_both_fully_out": summary["both_out_intervals_s"],
        "from_open_command": interval(during_open),
        "after_last_contact": interval(free),
        "final": interval(np.arange(len(t)) == len(t) - 1),
        "pass": ok,
    }, control


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("main", type=Path)
    p.add_argument("repeat", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.main.resolve() == args.repeat.resolve():
        raise ValueError("Use distinct runs")
    first, a = analyze(args.main)
    repeat, b = analyze(args.repeat)
    if first["archive_sha256"] == repeat["archive_sha256"]:
        raise ValueError("Identical archives do not establish an independent repeat")
    for file, key in [("paw-plan.json", "waypoints"), ("seam-plan.json", None)]:
        x, y = read(args.main, file), read(args.repeat, file)
        if (x[key] if key else x) != (y[key] if key else y):
            raise ValueError(f"Different plans for {file}")
    if a.shape != b.shape:
        raise ValueError("Different control lengths")
    changed = np.flatnonzero(np.any(a != b, axis=(1, 2)))
    if len(changed) and (
        np.any(a[:, :, :7] != b[:, :, :7])
        or changed.min() < 1119
        or changed.max() > 1250
    ):
        raise ValueError("Differences outside the garment release commands")
    report = {
        "main": first,
        "repeat": repeat,
        "identical_joint_commands": not len(changed),
        "different_release_command_frames": changed.tolist(),
        "both_passed": first["pass"] and repeat["pass"],
    }
    result = json.dumps(report, indent=2, ensure_ascii=False)
    print(result)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    return 0 if report["both_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
