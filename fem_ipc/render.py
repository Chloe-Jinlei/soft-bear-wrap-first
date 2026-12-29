#!/usr/bin/env python3
"""Offline 1080p film of the FEM / IPC replay. Requires no dynamics engine.

    python -m fem_ipc.render --run runs/dressing --output runs/film
    python -m fem_ipc.render --run runs/dressing --output runs/stills --stills-only --frames 0 100

The cinematography and output stage build on the 2026-12-26 bear scene's
ModernGL renderer. The saved three-dimensional mesh states and joint angles
are read only. MuJoCo performs Panda forward kinematics, with no time steps.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET

import moderngl as gl
import mujoco as mj
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from .fingers import adjust
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[1]
PANDA_XML = ROOT / "vendor/genesis-assets/xml/franka_emika_panda/panda.xml"
SIDES = ("left", "right")


VERT = """#version 330
in vec3 pos, norm;
in vec2 uv;
uniform mat4 model, projection, light_vp;
out vec3 p, n, s;
out vec2 tex;
void main(){
    vec4 world = model * vec4(pos, 1);
    gl_Position = projection * world;
    p = world.xyz;
    n = mat3(model) * norm;
    s = (light_vp * world).xyz * .5 + .5;
    tex = uv;
}
"""
DEPTH = """#version 330
in vec3 pos;
uniform mat4 model, light_vp;
void main(){ gl_Position = light_vp * model * vec4(pos, 1); }
"""
FRAG = """#version 330
in vec3 p, n, s;
in vec2 tex;
uniform vec3 eye, tint, light;
uniform int material;
uniform sampler2D albedo;
uniform sampler2DShadow shadow_map;
out vec4 rgb;
float shadow(float nl) {
    if (any(lessThan(s, vec3(0))) || any(greaterThan(s, vec3(1)))) return 1.;
    float d = s.z - .00025 - .00055*(1.-nl);
    vec2 u=vec2(.00034,0.);
    float vis=0.;
    for(int i=0;i<16;++i){
        u=mat2(-.73737,.67549,-.67549,-.73737)*u;
        vis+=texture(shadow_map,vec3(s.xy+u*sqrt(1.+float(i)*2.), d));
    }
    return vis/16.;
}
void main() {
    vec3 V=normalize(eye-p);
    vec3 N=normalize(n);
    if(material==2 && dot(N,V)<0.) N=-N;
    vec3 base=tint;
    if(material==1 || material==2) base*=texture(albedo,tex).rgb;
    if(material==3) {
        float grain=sin(p.y*800.+1.7*sin(p.x*4.)+sin(p.y*149.));
        base*=1.+.012*grain;
    }
    float nl=max(dot(N,light),0.);
    float key=nl>0.?shadow(nl):0.;
    float sky=.5+.5*N.z;
    vec3 fill=mix(vec3(.28,.25,.23),vec3(.56,.63,.73),sky);
    float rim=max(dot(N,normalize(vec3(.7,.9,.68))),0.);
    vec3 direct=vec3(1.0,.92,.83)*key*nl*.93 + vec3(.42,.45,.52)*rim;
    float spec=pow(max(dot(normalize(light+V),N),0.),48.);
    vec3 c=pow(base,vec3(2.2))*(fill+direct)+(material==0 ? .10 : .015)*spec*key;
    if(material==1 || material==2){
        c+=vec3(.12,.085,.052)*pow(1.-max(dot(N,V),0.),3.);
    }
    if(material==4) c=mix(pow(vec3(.18,.23,.30),vec3(2.2)),c,1.-smoothstep(.55,3.2,length(p.xy)));
    vec3 high=max(c-vec3(.67),vec3(.0));
    c=min(c,vec3(.67))+.33*(1.-exp(-high/.33));
    rgb=vec4(pow(max(c,vec3(.0)),vec3(1./2.2)),1.);
}
"""
# Screen-space depth differences add soft corner shadows at contact lines.
POST = """#version 330
in vec2 tex;
uniform sampler2D source, depth;
uniform vec2 size;
uniform float focal;
out vec4 rgb;
float z(vec2 tc){
    return .06 / (1.-texture(depth,tc).r*(1.-.06/16.));
}
void main(){
    vec3 c=texture(source,tex).rgb;
    float d=z(tex);
    vec2 dir=vec2(0.,1.);
    float occlusion=0.;
    for(int i=0;i<12;i++){
        dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;
        float r=(.005+float(i)*.0027);
        vec2 off=dir*max(1.1,r*focal/d)/size;
        float a=d-z(tex+off), b=d-z(tex-off);
        float horizon=max(0.,a+b-.15*r);
        occlusion+=smoothstep(.0,r,horizon)*(1.-smoothstep(.05,.18,abs(a)+abs(b)));
    }
    rgb=vec4(c*(1.-.024*occlusion),1.);
}
"""
QUAD = """#version 330
out vec2 tex;
void main(){
    tex=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(2.*tex-1.,0.,1.);
}
"""


def matrix(m):
    return np.ascontiguousarray(m.T, dtype="f4").tobytes()


def view(eye, target, up=(0.0, 0.0, 1.0)):
    z = np.asarray(eye) - np.asarray(target)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    r = np.array([x, np.cross(z, x), z])
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, -r @ eye
    return out


def projection(aspect, fov):
    a, b = 0.06, 16.0
    f = 1 / np.tan(np.radians(fov) * 0.5)
    return np.array(
        [
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, -(b + a) / (b - a), -2 * a * b / (b - a)],
            [0, 0, -1, 0],
        ]
    )


def normals(vertices, faces):
    tri = vertices[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    result = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(result, faces[:, i], face_n)
    return result / np.maximum(1.0e-12, np.linalg.norm(result, axis=1, keepdims=True))


class Skin:
    """Use the IPC tetrahedral boundary itself, keeping the original cylindrical UV map.

    The second argument is accepted for compatibility with old comparison tools.
    No normal offsets, vertex shrinkage or smoothing are applied to the positions.
    """

    def __init__(self, bear, physical=True):
        self.faces = self.src = bear["surface_point_indices"][bear["surface_faces"]]
        v = bear["points"]
        self.uv = np.column_stack(
            [0.5 + np.arctan2(v[:, 0], -v[:, 1]) / (2 * np.pi), v[:, 2] / 0.48]
        )

    def __call__(self, x):
        return x


class Mesh:
    def __init__(self, renderer, vertices, normals, color, material=0, tex=None):
        self.ctx = renderer.ctx
        self.color, self.material = color, material
        self.transform = np.eye(4)
        self.data = np.zeros((len(vertices), 8), dtype="f4")
        self.data[:, :3], self.data[:, 3:6] = vertices, normals
        if tex is not None:
            self.data[:, 6:] = tex
        self.buf = self.ctx.buffer(self.data)
        self.vao = self.ctx.vertex_array(renderer.shader, [(self.buf, "3f 3f 2f", "pos", "norm", "uv")])
        self.zvao = self.ctx.vertex_array(renderer.depth_shader, [(self.buf, "3f 20x", "pos")])

    def deform(self, v, f):
        self.data[:, :3] = v[f].reshape(-1, 3)
        self.data[:, 3:6] = normals(v, f)[f].reshape(-1, 3)
        self.buf.write(self.data)


class Renderer:
    def __init__(self, cfg, physical, scale):
        self.cfg, self.scale = cfg, scale
        self.ctx = c = gl.create_standalone_context(backend="egl")
        self.shader = c.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.depth_shader = c.program(vertex_shader=DEPTH, fragment_shader="#version 330\nvoid main(){}")
        self.post = c.program(vertex_shader=QUAD, fragment_shader=POST)
        self.screen = c.vertex_array(self.post, [])
        self.post["source"], self.post["depth"] = 0, 1
        self.buffers = {}
        self.shader["albedo"], self.shader["shadow_map"] = 0, 1
        self.shadow = c.depth_texture((2048, 2048))
        self.shadow.repeat_x = self.shadow.repeat_y = False
        self.shadow_fbo = c.framebuffer(depth_attachment=self.shadow)
        light = np.array([-0.55, -0.75, 1.45])
        light /= np.linalg.norm(light)
        self.shader["light"] = tuple(light)
        center = np.array([0.0, 0.0, 0.92])
        light_vp = np.diag([0.79, 0.79, -0.33, 1.0]) @ view(center + light * 3, center)
        light_vp[2, 3] -= 0.99
        for shader in (self.shader, self.depth_shader):
            shader["light_vp"].write(matrix(light_vp))
        self.items, self.textures = [], {}
        for k, file in [(1, "bear_fur.png"), (2, "cotton_weave.png")]:
            with Image.open(ROOT / "assets" / file) as pic:
                tex = pic.convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                texture = c.texture(tex.size, 3, tex.tobytes())
                texture.build_mipmaps()
                texture.anisotropy = 4.0
                texture.repeat_y = False
                texture.repeat_x = k == 1
                self.textures[k] = texture

        def box(pos, size, color, material=0):
            mesh = trimesh.creation.box(extents=size)
            v = mesh.vertices[mesh.faces].reshape(-1, 3) + pos
            self.items.append(Mesh(self, v, np.repeat(mesh.face_normals, 3, axis=0), color, material))

        h = cfg["table"]["height"]
        sx, sy, sz = cfg["table"]["size"]
        box([0.0, 0.0, h - sz / 2], [sx, sy, sz], (0.63, 0.49, 0.37), 3)
        box([0.0, 0.0, -0.03], [20.0, 20.0, 0.06], (0.22, 0.28, 0.35), 4)
        for x in (-sx / 2 + 0.09, sx / 2 - 0.09):
            for y in (-sy / 2 + 0.09, sy / 2 - 0.09):
                box([x, y, (h - sz) / 2], [0.065, 0.065, h - sz], (0.22, 0.27, 0.34))
        self.model = m = mj.MjModel.from_xml_path(str(PANDA_XML))
        self.state = mj.MjData(m)
        self.links = {}
        self.geom_rot = Rotation.from_quat(m.geom_quat[:, [1, 2, 3, 0]]).as_matrix()
        for side in SIDES:
            x, y, z = cfg["robots"][side + "_base"]
            box([x, y, (h + z) / 2], [0.2, 0.2, z - h], (0.23, 0.29, 0.36))
            for g in np.flatnonzero(m.geom_group == 2):
                j = m.geom_dataid[g]
                a = m.mesh_faceadr[j]
                sl = slice(a, a + m.mesh_facenum[j])
                v = m.mesh_vert[m.mesh_vertadr[j] + m.mesh_face[sl].ravel()]
                n = m.mesh_normal[m.mesh_normaladr[j] + m.mesh_facenormal[sl].ravel()]
                if m.mesh(j).name in ("finger_0", "finger_1"):
                    # Adjust shell geometry once in link space, keeping the rigid link transform.
                    rotation, offset = self.geom_rot[g], m.geom_pos[g]
                    va = m.mesh_vertadr[j]
                    local = m.mesh_vert[va:va + m.mesh_vertnum[j]].astype(float) @ rotation.T + offset
                    refined = (adjust(m.mesh(j).name, local) - offset) @ rotation
                    faces = m.mesh_face[a: a + m.mesh_facenum[j]]
                    v = refined[faces.ravel()]
                    n = normals(refined, faces)[faces.ravel()]
                mesh = Mesh(self, v, n, tuple(m.mat_rgba[m.geom_matid[g], :3]))
                self.links[side, g] = mesh
                self.items.append(mesh)
        with np.load(ROOT / "assets/bear.npz", allow_pickle=False) as b:
            self.skin = Skin(b, physical)
        with np.load(ROOT / "assets/cotton.npz", allow_pickle=False) as cotton:
            self.faces, uv = cotton["faces"], cotton["uv"]

        def deformable(faces, uv, kind):
            tex = uv[faces].copy()
            if kind == 1:
                seam = np.ptp(tex[:, :, 0], axis=1) > 0.5
                tex[:, :, 0] += seam[:, None] & (tex[:, :, 0] < 0.5)
            zero = np.zeros((3 * len(faces), 3))
            mesh = Mesh(self, zero, zero, (1.0, 1.0, 1.0), kind, tex.reshape(-1, 2))
            self.items.append(mesh)
            return mesh

        self.bear = deformable(self.skin.faces, self.skin.uv, 1)
        self.cloth = deformable(self.faces, uv, 2)
        self.pad_mesh = None
        print("EGL", c.info["GL_RENDERER"], flush=True)

    def update_pads(self, frames, index):
        # Additional compliant pad surfaces use their recorded world transforms.
        self.draw_items = self.items
        if "pad_transforms" not in frames:
            return
        if self.pad_mesh is None:
            unit = trimesh.creation.box(extents=[2.0] * 3)
            self.pad_vertices = unit.vertices[unit.faces].reshape(-1, 3)
            # Separate vertices per triangle preserve the flat faces under
            # the full recorded affine deformation, including shear.
            zero = np.zeros((4 * len(self.pad_vertices), 3))
            self.pad_faces = np.arange(len(zero)).reshape(-1, 3)
            self.pad_mesh = Mesh(self, zero, zero, (0.26, 0.29, 0.31))
        actual = frames["pad_transforms"][index]
        local = self.pad_vertices * frames["pad_half"]
        world = local @ actual[:, :3, :3].swapaxes(1, 2) + actual[:, None, :3, 3]
        self.pad_mesh.deform(world.reshape(-1, 3), self.pad_faces)
        self.draw_items = [*self.items, self.pad_mesh]

    def update(self, frames, index):
        m, d = self.model, self.state
        for side in SIDES:
            d.qpos[:] = frames[side + "_qpos"][index]
            mj.mj_kinematics(m, d)
            base = self.cfg["robots"][side + "_base"]
            r = Rotation.from_euler("z", self.cfg["robots"][side + "_yaw"]).as_matrix()
            for g in np.flatnonzero(m.geom_group == 2):
                transform = self.links[side, g].transform
                body = m.geom_bodyid[g]
                body_R = d.xmat[body].reshape(3, 3)
                transform[:3, :3] = r @ body_R @ self.geom_rot[g]
                transform[:3, 3] = base + r @ (d.xpos[body] + body_R @ m.geom_pos[g])
        self.bear.deform(self.skin(frames["bear_positions"][index]), self.skin.faces)
        self.cloth.deform(frames["cloth_positions"][index], self.faces)
        self.update_pads(frames, index)
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        for item in self.draw_items:
            self.depth_shader["model"].write(matrix(item.transform))
            item.zvao.render()

    def draw(self, cam, w, h):
        eye, target, fov, up = cam
        if (w, h) not in self.buffers:
            size = (round(w * self.scale), round(h * self.scale))
            color = self.ctx.texture(size, 3)
            depth = self.ctx.depth_texture(size)
            depth.compare_func = ""
            depth.repeat_x = depth.repeat_y = color.repeat_x = color.repeat_y = False
            self.buffers[w, h] = (
                self.ctx.framebuffer([color], depth),
                self.ctx.simple_framebuffer((w, h), components=3),
            )
        source, out = self.buffers[w, h]
        self.ctx.enable_only(gl.DEPTH_TEST)
        source.use()
        source.clear(0.18, 0.23, 0.30, 1.0, depth=1.0)
        shader = self.shader
        shader["projection"].write(matrix(projection(w / h, fov) @ view(eye, target, up)))
        shader["eye"] = tuple(eye)
        self.shadow.use(1)
        self.textures[1].use(0)
        for item in self.draw_items:
            shader["model"].write(matrix(item.transform))
            shader["material"] = item.material
            shader["tint"] = item.color
            if item.material in self.textures:
                self.textures[item.material].use(0)
            item.vao.render()
        self.ctx.enable_only(0)
        out.use()
        source.color_attachments[0].use(0)
        source.depth_attachment.use(1)
        self.post["size"] = tuple(source.size)
        self.post["focal"] = 0.5 * source.height / np.tan(np.radians(fov) * 0.5)
        self.screen.render(vertices=3)
        return Image.frombytes("RGB", (w, h), out.read(components=3, alignment=1), "raw", "RGB", 0, -1)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_frames(run):
    archive = run / "replay-frames.npz"
    report_path = run / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    cfg = tomllib.loads((ROOT / "config.toml").read_text())
    cfg.update(report.get("config", {}))
    ipc = cfg.get("ipc", {})
    hashes = report.get("source_sha256", {})
    used = {}
    for name in ("bear.npz", "cotton.npz", "bear_fur.png", "cotton_weave.png"):
        used[name] = sha(ROOT / "assets" / name)
        expected = hashes.get(name, hashes.get("assets/" + name))
        if expected and expected != used[name]:
            raise ValueError(f"Wrong scene asset for this run: {name}")
    with np.load(archive, allow_pickle=False) as a:
        # Refuse legacy trajectory archives, even if two meshes happen to
        # have the same particle counts. IPC snapshots record force channels.
        identified = (
            "ipc" in report.get("config", {})
            or "ipc_health" in report
            or report.get("config", {}).get("material_profile") == "fem_ipc"
            or "uipc" in str(report.get("simulation", {}).get("deformables", "")).lower()
            or {"pad_transforms", "link_wrenches", "applied_wrenches"} <= set(a.files)
        )
        if not identified:
            raise ValueError("Expected the FEM/IPC run report or recorded IPC pad and wrench channels")
        keys = ("time_s", "phase", "bear_positions", "cloth_positions", "left_qpos", "right_qpos")
        data = {k: a[k] for k in keys}
        # Include the default-size ABD contact pads as well as custom liners.
        data["pad_transforms"] = a["pad_transforms"]
    t = data["time_s"]
    if not len(t) or t.ndim != 1 or not np.all(np.diff(t) > 0):
        raise ValueError("Expected increasing FEM capture times")
    shapes = dict(left_qpos=(9,), right_qpos=(9,), pad_transforms=(4, 4, 4), phase=(), time_s=())
    for key, asset in (("bear_positions", "bear"), ("cloth_positions", "cotton")):
        with np.load(ROOT / "assets" / f"{asset}.npz", allow_pickle=False) as a:
            shapes[key] = a["points"].shape
    for k, v in data.items():
        if v.shape != (len(t), *shapes[k]) or (k != "phase" and not np.isfinite(v).all()):
            raise ValueError(f"Replay channel {k} has missing or incompatible values")
    if "pad_transforms" in data:
        if __package__:
            from .pads import pad_box
        else:
            from pads import pad_box
        _, data["pad_half"] = pad_box(ET.parse(PANDA_XML), ipc)
    meta = dict(
        archive=archive.name,
        archive_sha256=sha(archive),
        assets_sha256=used,
        run_status=report.get("status", "unknown"),
        panda_xml_sha256=sha(PANDA_XML),
        report_sha256=sha(report_path) if report_path.exists() else None,
        script_sha256=sha(Path(__file__).resolve()),
    )
    return data, cfg, float(report.get("recordings", {}).get("fps", 15)), meta


def camera_path(data, aspect):
    """Polar camera spline anchored to the measured phase times, in metres."""
    t, phases = data["time_s"], data["phase"]

    def first(phase, fallback):
        hits = np.flatnonzero(phases == phase)
        return float(t[hits[0]]) if len(hits) else fallback

    # For an unfinished run, missing stages have future anchors only.
    lift = first("lift", 5.77)
    wrap = first("wrap", lift + 5.86)
    press = first("press", wrap + 12.22)
    right = first("regrasp_right", press + 8.9)
    pull_r = first("pull_right", right + 10.5)
    left = first("regrasp_left", pull_r + 6.3)
    pull_l = first("pull_left", left + 8.0)
    finish = first("thread_arms", pull_l + 15.0)
    # Time, look-at XYZ, azimuth from the front, elevation, distance.
    # The high arcs clear the forearms. A true overhead opening shot is
    # possible because the camera's up vector remains defined at 90 degrees.
    keys = [
        (0.0, 0.0, -0.285, 0.744, 0, 90, 0.965),
        (0.22 * lift, 0.0, -0.285, 0.744, 0, 90, 0.965),
        (0.58 * lift, 0.0, -0.225, 0.850, -7, 52, 1.66),
        (lift, 0.0, -0.049, 1.026, -12, 31, 2.30),
        (lift + 0.52 * (wrap - lift), 0.0, -0.006, 1.030, -7, 29, 2.26),
        (wrap, 0.0, 0.030, 1.010, 13, 33, 2.05),
        (wrap + 0.46 * (press - wrap), 0.0, 0.070, 0.990, 91, 64, 1.98),
        (press, 0.0, 0.120, 0.985, 171, 26, 1.17),
        (press + 0.55 * (right - press), 0.0, 0.156, 0.979, 181, 17, 0.98),
        (right, 0.0, 0.152, 0.978, 173, 21, 1.05),
        (right + 0.39 * (pull_r - right), 0.035, 0.064, 1.030, 106, 60, 1.91),
        (right + 0.85 * (pull_r - right), 0.074, 0.056, 0.982, 44, 20, 1.10),
        (left - 0.2, 0.080, 0.055, 0.980, 33, 19, 1.07),
        (left + 0.45 * (pull_l - left), 0.0, 0.051, 0.990, 0, 22, 1.56),
        (pull_l - 0.5, -0.091, 0.056, 0.969, -43, 19, 1.12),
        (pull_l + 0.28 * (finish - pull_l), -0.083, 0.062, 0.958, -39, 19, 1.08),
        (pull_l + 0.76 * (finish - pull_l), -0.031, 0.064, 0.985, -13, 18, 1.22),
        (finish, 0.0, 0.062, 0.993, 0, 17, 1.29),
        (finish + 1.0, 0.0, 0.062, 0.993, 0, 17, 1.29),
    ]
    ordered = [keys[0]]
    for row in keys[1:]:
        if row[0] > ordered[-1][0]:
            ordered.append(row)
    k = np.array(ordered)
    curve = PchipInterpolator(k[:, 0], k[:, 1:], axis=0)(np.clip(t, 0.0, k[-1, 0]))
    center = curve[:, :3]
    yaw, pitch = np.deg2rad(curve[:, 3:5]).T
    radius = curve[:, 5] * max(1.0, (16 / 9) / aspect)
    radial = np.column_stack((np.sin(yaw), -np.cos(yaw), np.zeros_like(yaw)))
    vertical = np.array([0.0, 0.0, 1.0])
    direction = radial * np.cos(pitch[:, None]) + vertical * np.sin(pitch[:, None])
    up = vertical * np.cos(pitch[:, None]) - radial * np.sin(pitch[:, None])
    return [
        (eye, target, 32.0, v)
        for eye, target, v in zip(center + direction * radius[:, None], center, up)
    ]


def cameras(data, aspect):
    # Stable rear reference for comparing elevations of the two fasteners.
    up = [0.0, 0.0, 1.0]
    rear = ([0.0, 1.73, 1.44], [0.0, 0.0, 0.98], 27.0, up)
    front = ([0.0, -1.85, 1.47], [0.0, -0.03, 0.97], 26.0, up)
    top = ([0.0, 0.045, 3.00], [0.0, 0.045, 0.74], 29.0, [0.0, 1.0, 0.0])
    overview = ([0.37, -2.62, 1.966], [0.0, -0.013, 1.073], 26.0, up)
    n = len(data["time_s"])
    return dict(
        cinematic=camera_path(data, aspect), rear=[rear] * n, front=[front] * n, top=[top] * n, overview=[overview] * n
    )


def sample_indices(t, fps):
    # Rendering an extra final checkpoint or an irregular diagnostic capture
    # should not stretch the rest of the action. Never blend recorded states.
    if len(t) == 1:
        return np.array([0])
    if np.max(np.abs((t - t[0]) - np.arange(len(t)) / fps)) <= 0.011:
        return np.arange(len(t))
    ticks = np.linspace(t[0], t[-1], max(2, 1 + round((t[-1] - t[0]) * fps)))
    hi = np.clip(np.searchsorted(t, ticks), 0, len(t) - 1)
    lo = np.maximum(0, hi - 1)
    return np.where(np.abs(ticks - t[lo]) < np.abs(ticks - t[hi]), lo, hi)


@contextmanager
def encoder(path, width, height, fps, crf):
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movie_timescale",
        "90000",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as p:
        yield p.stdin
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, command)


def inspect_video(path, count, fps, width, height):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-of",
            "json",
            "-show_entries",
            "stream=codec_name,codec_type,width,height,avg_frame_rate,nb_read_frames,duration",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(result.stdout)["streams"]
    if result.stderr.strip() or len(streams) != 1:
        raise ValueError(f"Decode error or unexpected track in {path}: {result.stderr}")
    v = streams[0]
    if (
        v["codec_name"] != "h264"
        or int(v["nb_read_frames"]) != count
        or [v["width"], v["height"]] != [width, height]
        or abs(float(Fraction(v["avg_frame_rate"])) - fps) > 0.0001
    ):
        raise ValueError(f"Unexpected recording format in {path}: {v}")
    return dict(stream=v, sha256=sha(path), bytes=path.stat().st_size)


def render(args, out):
    started = time.monotonic()
    data, cfg, capture_fps, meta = load_frames(args.run)
    t = data["time_s"]
    fps = capture_fps if args.fps is None else args.fps
    if not 0 < fps <= 100:
        raise ValueError("Expected a frame rate between 0 and 100")
    # With the native rate keep all source observations exactly once. The
    # task also captures its final observation between regular camera ticks.
    ids = np.arange(len(t)) if args.fps is None else sample_indices(t, fps)
    stills = {0, len(t) - 1}
    stills.update(int(i) for i in np.flatnonzero(data["phase"][:-1] != data["phase"][1:]))
    if args.frames is not None:
        stills = set(args.frames)
        if min(stills) < 0 or max(stills) >= len(t):
            raise ValueError(f"Choose preview frame indices in 0..{len(t) - 1}")
    if args.stills_only:
        ids = np.array([], dtype=int)
    source_indices = sorted(stills | set(ids.tolist()))
    views = ("front", "rear", "top") if args.view == "three" else (args.view,)
    cams = cameras(data, args.width / args.height)
    renderer = Renderer(cfg, args.physical_surface, args.scale)
    meta.update(
        source=args.run.name,
        resolution=[args.width, args.height],
        scale=args.scale,
        renderer=renderer.ctx.info["GL_RENDERER"],
        dynamics_steps=0,
        robot="Vendored Panda meshes and recorded joint angles via MuJoCo kinematics",
        bear="Textured tetrahedral surface, identical to IPC boundary",
        finger_geometry_sha256=sha(Path(__file__).with_name("fingers.py")),
        fixed_cameras={v: cams[v][0] for v in views if v != "cinematic"},
        cloth="FEM positions and recorded scene mesh",
        pad_transforms_used=("pad_half" in data),
        views=list(views),
        source_frames=len(t),
        capture_fps=capture_fps,
        frames_per_movie=len(ids),
        fps=fps,
        sampling=(
            "Every original observation once, including the terminal capture."
            if args.fps is None
            else "Nearest recorded sample at the requested FPS."
        ),
        pose_interpolation=False,
        video_source_indices=ids.tolist(),
        source_times_s=t[ids].tolist(),
        stills={},
        videos={},
    )
    out.mkdir()
    names = {v: ("reality" if v == "cinematic" else v) + ".mp4" for v in views}
    with ExitStack() as stack:
        movies = (
            {}
            if args.stills_only
            else {
                v: stack.enter_context(encoder(out / names[v], args.width, args.height, fps, args.crf))
                for v in views
            }
        )
        repeats = np.bincount(ids, minlength=len(t))
        for number, i in enumerate(source_indices, 1):
            renderer.update(data, i)
            for v in views:
                pic = renderer.draw(cams[v][i], args.width, args.height)
                if i in stills:
                    name = f"{v}-{i:05d}.png"
                    pic.save(out / name, compress_level=3)
                    meta["stills"][name] = dict(time_s=float(t[i]), phase=str(data["phase"][i]))
                if repeats[i]:
                    raw = pic.tobytes()
                    for _ in range(repeats[i]):
                        movies[v].write(raw)
            if number == 1 or number % 50 == 0 or number == len(source_indices):
                print(
                    f"{number}/{len(source_indices)} states, {time.monotonic() - started:.1f} s",
                    flush=True,
                )
    if not args.stills_only:
        for v in views:
            meta["videos"][names[v]] = inspect_video(
                out / names[v], len(ids), fps, args.width, args.height
            )
    if sha(args.run / "replay-frames.npz") != meta["archive_sha256"]:
        raise RuntimeError("Source archive changed while rendering")
    meta["elapsed_s"] = time.monotonic() - started
    (out / "render.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", required=True, type=Path, help="FEM/IPC run with replay-frames.npz")
    p.add_argument("--output", type=Path, help="New directory, default RUN/film")
    p.add_argument("--view", choices=("three", "cinematic", "rear", "front", "top", "overview"), default="three")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument(
        "--scale", type=float, choices=(1.0, 1.5, 2.0), default=2.0, help="Internal supersampling"
    )
    p.add_argument("--fps", type=float, help="Default is the recorded FPS")
    p.add_argument("--crf", type=int, default=17, help="H.264 constant rate factor")
    p.add_argument("--frames", type=int, nargs="+", help="Choose stills by zero-based replay index")
    p.add_argument("--stills-only", action="store_true", help="Save PNGs only")
    p.add_argument("--physical-surface", action="store_true", help="Show bear tetrahedral boundary")
    args = p.parse_args()
    if args.width % 2 or args.height % 2 or args.height < 270 or args.width / args.height < 1.5:
        p.error("Use even dimensions, at least 270 px high and aspect ratio >= 1.5")
    out = (args.output or (args.run / "film")).resolve()
    if out.exists():
        p.error(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "film"
        render(args, stage)
        stage.rename(out)
    print(out)


if __name__ == "__main__":
    main()
