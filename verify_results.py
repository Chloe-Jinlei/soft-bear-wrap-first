"""Check integrity and provenance of an exported run without requiring a GPU.

A successful exit means that the files agree, not that every physical test passed.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def digest(path):
    s = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            s.update(block)
    return s.hexdigest()


def verify(run):
    def get(filename):
        return json.loads((run / filename).read_text())

    def require(value, field):
        if not value:
            raise ValueError(f"{run}: {field}")

    trajectory = run / "replay-frames.npz"
    audit = get("audit/summary.json")
    render = get("film/render.json")
    report = get("report.json")
    require(
        digest(trajectory) == audit["archive_sha256"] == render["archive_sha256"],
        "trajectory digest",
    )
    for group in [audit["source_sha256"], render["sources"]]:
        for path, checksum in group.items():
            require(digest(Path(__file__).parent / path) == checksum, path)
    for name, checksum in render.get("audit_overlay_sha256", {}).items():
        require(digest(run / "audit" / name) == checksum, name)
    for name, video in render["videos"].items():
        require(digest(run / "film" / name) == video["sha256"], name)
    with np.load(trajectory, allow_pickle=False) as d:
        times = d["time"]
        n = len(times)
        require(n == report["commits"] + 1 == audit["frames"], "committed frame count")
        require(
            np.allclose(times, np.arange(n) * 0.01, rtol=0, atol=1e-8), "timestamps"
        )
        require(
            render["state_indices"][-1] == n - 1 and render["state_indices"][0] == 0,
            "video range",
        )
        require(np.all(d["bonds"] == d["bond_mask"].sum(axis=-1)), "active bonds")
        for field in ["bindings_count", "bear_aimed_count", "rim_aimed_count"]:
            require(not np.any(d[field]), field)
        require(np.all(d["bear_fixed_count"] == 92), "fixed nodes")
        require(
            np.allclose(
                np.diff(d["cloth"], axis=0), 0.01 * d["velocity"][1:], atol=2e-8, rtol=0
            ),
            "cloth integration",
        )
        for field in [
            "bear",
            "cloth",
            "pads",
            "left_qpos",
            "right_qpos",
            "control",
            "load",
        ]:
            a = d[field]
            require(a.shape[0] == n and np.isfinite(a).all(), field)
        if (run / "release-profile.json").exists():
            from select_release import set_opening

            controls = d["control"][:, :, 7:]
            expected = controls.copy()
            set_opening(expected, get("release-profile.json"))
            require(np.array_equal(expected, controls), "finger release profile")
    print(
        run,
        "integrity OK",
        n,
        "states. Physical failures:",
        audit["failed_checks"],
        "Strict failures:",
        audit["failed_strict_checks"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    for path in p.parse_args().runs:
        verify(path)
