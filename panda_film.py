#!/usr/bin/env python3
"""Dual Panda video from committed FEM/IPC, joint, pad and tool trajectories.

    python panda_film.py --run runs/panda
    python panda_film.py --run runs/panda --stills-only --frames 0 -1 --output build/proof

Timestamps in seconds, positions in metres, joint rotations in radians.
No frame blending or inverse kinematics. Optional boxes[T,B,4,4] are world
transforms acting on local cuboids with half extents box_half[B,3]. Optional
box_material[B] selects 0 for brushed metal and 1 for rubber.
"""

import argparse
import json
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from fem_ipc.pads import pad_box
from fem_ipc.render import (
    PANDA_XML,
    QUAD,
    SIDES,
    VERT,
    Mesh,
    Renderer,
    encoder,
    inspect_video,
    matrix,
    sample_indices,
    sha,
    view,
)
from rigid_film import POST, VIEWS, font, orbit, read_data

ROOT = Path(__file__).resolve().parent
LABELS = {
    "initial": "准备",
    "approach": "双臂接近",
    "grasp": "夹住衣片",
    "lift": "提起衣片",
    "align": "对准袖口",
    "thread": "穿过两侧袖口",
    "wrap": "包裹身体",
    "press": "压合魔术贴",
    "release": "松开夹爪",
    "reposition": "移向衣摆",
    "reseal": "补压下端魔术贴",
    "retreat": "双臂撤离",
    "settle": "静置观察",
    "hold": "保持",
}
CORNERS = np.array(list(product([-1.0, 1.0], repeat=3)))
FRAG = """#version 330
in vec3 p, n, s;
in vec2 tex;
uniform vec3 eye, light, tint;
uniform int material;
uniform sampler2D albedo, shadow_map;
uniform float table;
uniform vec2 size;
out vec4 rgb;
const mat2 rot = mat2(-.73737,.67549,-.67549,-.73737);
float shadow(float nl) {
    if(any(lessThan(s,vec3(0.))) || any(greaterThan(s,vec3(1.)))) return 1.;
    bool surface=material==3;
    float d=s.z-(.00038+.00077*(1.-nl));
    float radius=(surface ? .010 : .00155);
    float vis=0.;
    float phi=6.283*fract(52.982*fract(dot(floor(gl_FragCoord.xy),vec2(.06711056,.00583715))));
    vec2 u=vec2(cos(phi),sin(phi))*radius;
    for(int i=0;i<24;++i){
        u=rot*u;
        float r=sqrt((float(i)+.5)/24.);
        float z=texture(shadow_map,s.xy+u*r).r;
        float bias=.00025+.72*radius*r*(1.-nl);
        vis+=smoothstep(-.0008,.0008,z-d+bias);
    }
    return vis/24.;
}
float noise(vec2 v) {
    vec3 q=fract(vec3(v.xyx)*vec3(.1031,.1030,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
void main(){
    vec3 V=normalize(eye-p), N=normalize(n);
    vec2 screen=gl_FragCoord.xy/size;
    if(material==4){
        vec2 q=screen-vec2(.5,.34);
        rgb=vec4(mix(vec3(.18,.245,.305),vec3(.38,.48,.54),exp(-3.*dot(q,q))),1.);
        return;
    }
    if(material==3){
        // Matte worktop with a cool edge band. Dimensions are the original box.
        vec3 c=vec3(.636,.732,.745);
        float grain=sin(p.y*812.+1.7*sin(p.x*4.)+sin(p.y*149.));
        c*=1.+.008*grain;
        float soft=shadow(1.);
        float raw=texture(shadow_map,s.xy).r;
        float near=1.-smoothstep(.0,.024,(s.z-raw)*3.);
        float hard=1.-smoothstep(-.001,.0002,raw-s.z+.00035);
        c*=1.-(.234*vec3(.98,.96,.89)*(1.-soft)+.22*hard*near);
        vec2 a=(vec2(abs(p.x)-.061,p.y-.064))/vec2(.093,.103);
        c*=1.-.165*exp(-dot(a,a));
        if(N.z <.4) c=mix(vec3(.27,.347,.387),vec3(.465,.525,.55),smoothstep(-.012,-.005,p.z-table));
        rgb=vec4(c+.004*(noise(floor(gl_FragCoord.xy))-.5),1.);
        return;
    }
    if(dot(N,V)<0.) N=-N;
    vec3 base=tint;
    if(material==1 || material==2) base=texture(albedo,tex).rgb;
    if(material==2){
        // Surface pigment on the actual rectangular aperture edges.
        vec2 uv=(tex-.5)*vec2(.86,.20);
        vec2 delta=abs(vec2(abs(uv.x)-.220,uv.y+.050))-vec2(.029,.037606197);
        float d=length(max(delta,vec2(0.)));
        float aa=max(.00018,.50*fwidth(d));
        base=mix(vec3(.16,.405,.425),base,smoothstep(.0024-aa,.0024+aa,d));
        float stitch=(1.-smoothstep(.00022,.00022+aa,abs(d-.00385)));
        stitch*=smoothstep(-.6,.1,cos((uv.x+uv.y)*1275.));
        base=mix(base,vec3(.29,.43,.439),stitch*.9);
        float w=.5*(sin(uv.x*5600.)+sin(uv.y*7300.));
        base*=1.+.022*w*(1.-smoothstep(.0004,.0011,length(fwidth(uv))));
    } else if(material==1) {
        float nap=noise(floor(vec2(1850.,1460.)*tex));
        base*=1.+.077*(nap-.5)*(1.-smoothstep(.0006,.0018,length(fwidth(tex))));
    }
    float nl=max(dot(N,light),0.), key=nl>0. ? shadow(nl) : 0.;
    float sky=.52+.48*N.z;
    vec3 fill=mix(vec3(.32,.31,.30),vec3(.57,.635,.69),sky);
    float rim=max(dot(N,normalize(vec3(.54,.99,.65))),0.);
    vec3 direct=vec3(1.,.935,.855)*key*nl*.895 + vec3(.39,.42,.46)*rim;
    float gloss=pow(max(dot(normalize(light+V),N),0.),62.);
    float fresnel=pow(1.-clamp(dot(N,V),0.,1.),3.);
    vec3 c=pow(base,vec3(2.2))*(fill+direct);
    if(material==1 || material==2){
        c+=.009*gloss*key;
        c+=mix(vec3(.040,.056,.068),vec3(.172,.115,.068),float(material==1))
             *fresnel*(.55+.65*max(key*nl,rim));
        c*=.75+.25*smoothstep(.002,.043,p.z-table);
    }else{
        float metal=float(material==5);
        float matte=float(material==6);
        vec3 reflected=reflect(-V,N);
        float strip=pow(1.-abs(reflected.z-.24)*.75,14.);
        c+=(.09+metal*.2-matte*.07)*gloss*key;
        c+=vec3(.072,.099,.118)*(fresnel*(.63+metal)+strip*(.19+1.1*metal));
    }
    vec3 high=max(c-vec3(.68),vec3(.0));
    c=min(c,vec3(.68))+.32*(1.-exp(-high/.32));
    rgb=vec4(pow(max(c,vec3(0.)),vec3(1./2.2)),1.);
}
"""
# Far backdrop uses the same seamless gradient above and below the horizon.
FINISH = POST.replace(
    "float d=z(tex), occlusion=0.;",
    """float d=z(tex), occlusion=0.;
    if (d>4.55) {
        vec2 q=tex-vec2(.5,.34);
        rgb=vec4(mix(vec3(.18,.245,.305),vec3(.38,.48,.54),exp(-3.*dot(q,q))),1.);
        return;
    }""",
)


def load_panda(run):
    data, digest = read_data(run)
    cfg = tomllib.loads((ROOT / "config.toml").read_text())
    cfg.update(tomllib.loads((ROOT / "configs/fem_ipc.toml").read_text()))
    if (run / "report.json").exists():
        config = json.loads((run / "report.json").read_text()).get("config", {})
        for key in ("robots", "table", "ipc"):
            cfg[key].update(config.get(key, {}))
    data["cloth_positions"] = data["cloth"]
    data["bear_positions"] = data["bear"]
    default_half = pad_box(ET.parse(PANDA_XML), cfg["ipc"])[1]
    n = len(data["time"])
    with np.load(run / "replay-frames.npz", allow_pickle=False) as raw:
        for side in SIDES:
            data[side + "_qpos"] = raw[side + "_qpos"]
        pads = raw["pads"] if "pads" in raw else raw["pad_transforms"]
        pad_half = np.broadcast_to(raw.get("pad_half", default_half), (4, 3))
        boxes = raw.get("boxes", np.empty((n, 0, 4, 4)))
        count = boxes.shape[1]
        half = raw["box_half"] if count else np.empty((0, 3))
        materials = raw.get("box_material", np.zeros(count, dtype=int))
    for name, value, shape in [
        ("left_qpos", data["left_qpos"], (n, 9)),
        ("right_qpos", data["right_qpos"], (n, 9)),
        ("pads", pads, (n, 4, 4, 4)),
        ("pad_half", pad_half, (4, 3)),
        ("boxes", boxes, (n, count, 4, 4)),
        ("box_half", half, (count, 3)),
        ("box_material", materials, (count,)),
    ]:
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name} data. Expected {shape}, received {value.shape}")
    if np.any(pad_half <= 0) or np.any(half <= 0) or not np.isin(materials, [0, 1]).all():
        raise ValueError("Expected positive tool dimensions and material indices 0 or 1")
    data["tools"] = np.concatenate([pads, boxes], axis=1)
    data["tool_half"] = np.vstack([pad_half, half])
    data["tool_material"] = np.r_[np.ones(4, dtype=int), materials]
    if not np.allclose(data["tools"][:, :, 3, :], [0.0, 0.0, 0.0, 1.0]) or np.any(
        np.linalg.det(data["tools"][:, :, :3, :3]) <= 0
    ):
        raise ValueError("Tool poses must be positive, homogeneous 4x4 transforms")
    return data, cfg, digest


class Studio(Renderer):
    """Keep the reference mesh layouts, static finger fit and Panda FK."""

    def __init__(self, cfg, data, scale):
        super().__init__(cfg, True, scale)
        c = self.ctx
        self.device = c.info["GL_RENDERER"]
        # Reuse the original geometry buffers with richer material shading.
        self.shader = c.program(
            vertex_shader=VERT.replace(
                "mat3(model) * norm", "transpose(inverse(mat3(model))) * norm"
            ),
            fragment_shader=FRAG,
        )
        self.shader["albedo"], self.shader["shadow_map"] = 0, 1
        self.shader["table"] = cfg["table"]["height"]
        light = np.array([-0.54, -0.64, 1.32])
        light /= np.linalg.norm(light)
        self.shader["light"] = tuple(light)
        center = np.array([0.0, 0.02, 1.05])
        vp = np.diag([0.77, 0.77, -2.0 / 3.0, 1.0]) @ view(center + light * 3.0, center)
        vp[2, 3] -= 2.0
        for shader in (self.shader, self.depth_shader):
            shader["light_vp"].write(matrix(vp))
        self.shadow = c.depth_texture((3072, 3072))
        self.shadow.compare_func = ""
        self.shadow.repeat_x = self.shadow.repeat_y = False
        self.shadow_fbo = c.framebuffer(depth_attachment=self.shadow)
        self.post = c.program(vertex_shader=QUAD, fragment_shader=FINISH)
        self.post["source"], self.post["depth"] = 0, 1
        self.screen = c.vertex_array(self.post, [])
        for item in self.items:
            item.vao = c.vertex_array(self.shader, [(item.buf, "3f 3f 2f", "pos", "norm", "uv")])
        self.tools = []
        for half, kind in zip(data["tool_half"], data["tool_material"]):
            cube = trimesh.creation.box(extents=2.0 * half)
            pts = cube.vertices[cube.faces].reshape(-1, 3)
            normal = np.repeat(cube.face_normals, 3, axis=0)
            color = (0.15, 0.19, 0.216) if kind else (0.54, 0.62, 0.676)
            self.tools.append(Mesh(self, pts, normal, color, 6 if kind else 5))
        self.draw_items = [*self.items, *self.tools]

    def draw(self, cam, w, h):
        self.shader["size"] = (round(w * self.scale), round(h * self.scale))
        return super().draw(cam, w, h)

    def update_pads(self, frames, index):
        # Full affine transforms include the recorded ABD shear and scale.
        for tool, pose in zip(self.tools, frames["tools"][index]):
            tool.transform = pose

    def workspace(self, data):
        """Overbound every visual link with a box in its local body frame.

        Its eight transformed corners contain every projection extremum.
        Include exact tool corners, all cloth and bear states, and the worktop.
        """
        m, d = self.model, self.state
        bounds = {}
        for (side, g), mesh in self.links.items():
            if side != SIDES[0]:
                continue
            body = m.geom_bodyid[g]
            local = mesh.data[:, :3] @ self.geom_rot[g].T + m.geom_pos[g]
            bounds.setdefault(body, []).append(local)
        groups = np.array(list(bounds))
        blocks = []
        for body in groups:
            points = np.vstack(bounds[body])
            blocks.append((points.max(0) + points.min(0) + CORNERS * np.ptp(points, axis=0)) * 0.5)
        local = np.array(blocks)
        n = len(data["time"])
        clouds = []
        for side in SIDES:
            base = self.cfg["robots"][side + "_base"]
            R = Rotation.from_euler("z", self.cfg["robots"][side + "_yaw"]).as_matrix()
            pts = np.empty((n, len(groups), 8, 3))
            for i, q in enumerate(data[side + "_qpos"]):
                d.qpos[:] = q
                mj.mj_kinematics(m, d)
                pts[i] = (
                    local @ d.xmat[groups].reshape(-1, 3, 3).swapaxes(1, 2)
                    + d.xpos[groups, None, :]
                ) @ R.T + base
            clouds.append(pts.reshape(-1, 3))
        tools = data["tools"]
        delta = CORNERS * data["tool_half"][:, None, :]
        world = delta @ tools[:, :, :3, :3].swapaxes(-1, -2) + tools[:, :, None, :3, 3]
        tc = self.cfg["table"]
        table = np.column_stack(
            [CORNERS[:, :2] * np.asarray(tc["size"][:2]) * 0.5, np.full(8, tc["height"])]
        )
        clouds.extend([world.reshape(-1, 3), table, data["bear"][0]])
        x = data["cloth"]
        # Axis-aligned cloth bounds suffice for the non-rotating cameras.
        clouds.append(
            (
                (
                    x.max(1)[:, None, :]
                    + x.min(1)[:, None, :]
                    + CORNERS * np.ptp(x, axis=1)[:, None, :]
                )
                * 0.5
            ).reshape(-1, 3)
        )
        return np.vstack(clouds)


def fixed(points, aspect, yaw, pitch):
    eye, target, _, up = orbit(yaw, pitch, (0.0, 0.04, 1.08), 2.95, 30.0)
    basis = view(eye, target, up)[:3, :3]
    xy = (points - eye) @ basis[:2].T
    depth = (eye - points) @ basis[2]
    if depth.min() <= 0.06:
        raise ValueError("An object lies behind a fixed camera")
    for _ in range(4):
        p = xy / depth[:, None]
        offset = (p.min(0) + p.max(0)) * depth.mean() / 2
        xy -= offset
        eye += offset @ basis[:2]
        target += offset @ basis[:2]
    tangent = np.max(np.abs(xy / depth[:, None]) / [aspect * 0.92, 0.91])
    return eye, target, float(2 * np.degrees(np.arctan(tangent))), up


def closeups(data, aspect):
    # Only the camera moves between spline anchors. No resampling of bodies.
    t, phase = data["time"], data["phase"]
    plan = {
        "grasp": [(0, -6, 22, -0.062, 0.988, 1.745), (0.8, -6, 22, -0.062, 0.988, 1.745)],
        "lift": [(0, -6, 22, -0.062, 0.988, 1.745), (0.82, -3, 20, -0.026, 1.03, 1.765)],
        "align": [(0, -1, 18, -0.023, 1.033, 1.759), (0.90, 3, 14, 0.015, 1.027, 1.605)],
        "thread": [
            (0, 3, 13, 0.03, 1.019, 1.565),
            (0.35, 0, 10, 0.048, 0.994, 1.358),
            (0.69, -6, 13, 0.054, 0.984, 1.10),
            (1.0, -12, 16, 0.057, 0.983, 1.087),
        ],
        "wrap": [(0, 166, 14, 0.099, 1.0, 1.142), (0.90, 176, 10, 0.151, 0.965, 0.98)],
        "press": [(0, 178, 8, 0.163, 0.960, 0.95), (0.84, 185, 6, 0.179, 0.941, 0.845)],
        "reposition": [(0, 181, 13, 0.088, 0.981, 1.10), (0.95, 177, 3, 0.16, 0.93, 1.0)],
        "reseal": [(0, 176, 2, 0.162, 0.928, 0.99), (0.94, 176, 1, 0.17, 0.924, 0.89)],
        "retreat": [
            (0, 176, 1, 0.17, 0.924, 0.89),
            (0.6, 188, 13, 0.08, 0.98, 1.11),
            (1.0, 194, 12, 0.08, 1.0, 1.14),
        ],
        "settle": [(0, 194, 12, 0.08, 1.0, 1.14), (1.0, 185, 10, 0.08, 1.0, 1.14)],
        "release": [
            (0, 187, 7, 0.175, 0.945, 0.856),
            (0.78, 181, 13, 0.088, 0.981, 1.10),
            (1, 181, 13, 0.088, 0.981, 1.10),
        ],
    }
    # Cut to a rear close-up at wrap. A continuous side orbit would pass
    # directly behind moving Panda links during the critical closure.
    path = np.empty((len(t), 5))
    front = []
    rear = []
    for label in dict.fromkeys(phase.tolist()):
        ids = np.flatnonzero(phase == label)
        a, b = t[ids[0]], t[min(ids[-1] + 1, len(t) - 1)]
        back = label in ("wrap", "press", "release", "reposition", "reseal", "retreat", "settle")
        rows = rear if back else front
        fallback = (0, 180 if back else 0, 19, 0.08, 0.97, 1.3)
        for u, *values in plan.get(label, [fallback]):
            stamp = a + (b - a) * u
            if not rows or stamp > rows[-1][0]:
                rows.append([stamp, *values])
    cut = rear[0][0] if rear else np.inf
    for rows, mask in [(front, t < cut), (rear, t >= cut)]:
        if not np.any(mask):
            continue
        knots = np.array(rows)
        if len(knots) == 1:
            path[mask] = knots[0, 1:]
            continue
        path[mask] = PchipInterpolator(knots[:, 0], knots[:, 1:], axis=0)(
            np.clip(t[mask], knots[0, 0], knots[-1, 0])
        )
    return [
        orbit(yaw, pitch, (0.0, y, z), dist * max(1.0, 1.0 / aspect), 32.0)
        for yaw, pitch, y, z, dist in path
    ]


class Layout:
    def __init__(self, w, h, data):
        self.w, self.h = w, h
        self.data = data
        self.top = round(0.091 * h)
        self.gap = max(2, round(0.004 * h))
        self.subheight = (h - self.top - self.gap) // 2
        self.right = round(w * self.subheight / h)
        self.left = w - self.gap - self.right
        self.detail = (self.left, h - self.top)
        self.scale = h / 1080.0
        self.head = font("NotoSansCJK-Bold", self.u(43))
        self.note = font("NotoSansCJK-Medium", self.u(31))
        self.clock = font("NotoSansMono-Regular", self.u(33))
        self.num = font("NotoSansMono-Bold", self.u(35))
        self.order = list(dict.fromkeys(data["phase"].tolist()))

    def u(self, x):
        return max(1, round(self.scale * x))

    def compose(self, i, detail, images):
        t = self.data["time"][i]
        stage = self.data["phase"][i]
        n = self.order.index(stage) + 1
        w, h, top, u = self.w, self.h, self.top, self.u
        im = Image.new("RGB", (w, h), "#142b35")
        im.paste(detail, (0, top))
        for row, label in enumerate(("front", "top")):
            shot = images[label].resize((self.right, self.subheight), Image.Resampling.BILINEAR)
            im.paste(shot, (w - self.right, top + (self.subheight + self.gap) * row))
        p = ImageDraw.Draw(im)
        y = top // 2
        p.text((u(39), y), f"{n:02d}", font=self.num, anchor="lm", fill="#7ce0cf")
        p.line((u(107), y - u(19), u(107), y + u(19)), width=u(2), fill="#53878c")
        p.text((u(136), y), LABELS.get(stage, stage), font=self.head, anchor="lm", fill="#f3faf9")
        p.text((w - u(38), y), f"{t:05.2f} s", font=self.clock, anchor="rm", fill="#e9f3f1")
        if "bonds" in self.data:
            b = int(self.data["bonds"][i])
            p.line((w - u(230), y - u(17), w - u(230), y + u(17)), width=u(2), fill="#53878c")
            p.text(
                (w - u(262), y),
                f"有效粘合点  {b}",
                font=self.note,
                anchor="rm",
                fill="#7ce0cf" if b else "#b8cccf",
            )
        times = self.data["time"]
        r = (t - times[0]) / max(1.0e-7, times[-1] - times[0])
        p.line((0, top - u(2), round(w * r), top - u(2)), width=u(4), fill="#62c7bb")
        return im


def render(args, out):
    start = time.monotonic()
    w, h = args.width, args.height
    views = list(VIEWS) if args.view == "all" else [args.view]
    data, cfg, digest = load_panda(args.run)
    t = data["time"]
    indices = [] if args.stills_only else sample_indices(t, args.fps).tolist()
    stills = {0, len(t) - 1}
    for label in np.unique(data["phase"]):
        ix = np.flatnonzero(data["phase"] == label)
        stills.add(int(ix[len(ix) // 2]))
    if args.frames:
        stills = {int(np.arange(len(t))[i]) for i in args.frames}
    source = sorted(set(indices) | stills)
    repeats = np.bincount(indices, minlength=len(t))
    studio = Studio(cfg, data, args.scale)
    points = studio.workspace(data)
    cameras = {}
    layout = None
    static = set(views) - {"sequence"}
    if "sequence" in views:
        static.update(["front", "top"])
        layout = Layout(w, h, data)
        cameras["detail"] = closeups(data, layout.left / (h - layout.top))
    for name, (yaw, pitch) in {
        "front": (0.0, 16.0),
        "rear": (180.0, 18.0),
        "top": (0.0, 90.0),
    }.items():
        if name in static:
            cameras[name] = [fixed(points, w / h, yaw, pitch)]
    del points
    meta = {
        "archive_sha256": digest,
        "script_sha256": sha(Path(__file__)),
        "panda_xml_sha256": sha(PANDA_XML),
        "assets_sha256": {
            name: sha(ROOT / "assets" / name)
            for name in ("bear.npz", "cotton.npz", "bear_fur.png", "cotton_weave.png")
        },
        "device": studio.device,
        "scale": args.scale,
        "fps": args.fps,
        "state_indices": indices,
        "stills": {},
        "videos": {},
        "config": cfg,
        "visual_meshes_per_arm": len(studio.links) // 2,
        "tool_half": data["tool_half"].tolist(),
        "tool_material": data["tool_material"].tolist(),
        "method": "Each image uses one committed simulation state. Same-time detail, front and top in the sequence. Panda FK follows recorded joint angles. The four pads and any extensions use full recorded transforms.",
        "camera_convention": "eye_xyz_m, target_xyz_m, vertical_fov_deg, up_xyz",
        "cameras": {
            k: [[p.tolist(), q.tolist(), f, up.tolist()] for p, q, f, up in path]
            for k, path in cameras.items()
        },
    }
    out.mkdir()
    with ExitStack() as stack:
        handles = (
            {
                k: stack.enter_context(encoder(out / f"{k}.mp4", w, h, args.fps, args.crf))
                for k in views
            }
            if indices
            else {}
        )
        for j, i in enumerate(source):
            studio.update(data, i)
            pics = {k: studio.draw(cameras[k][0], w, h) for k in static}
            if layout:
                detail = studio.draw(cameras["detail"][i], *layout.detail)
                pics["sequence"] = layout.compose(i, detail, pics)
            for name in views:
                if i in stills:
                    file = f"{name}-{i:05d}.png"
                    pics[name].save(out / file, compress_level=3)
                    meta["stills"][file] = {
                        "state": i,
                        "time_s": float(t[i]),
                        "phase": str(data["phase"][i]),
                    }
                if repeats[i]:
                    buf = pics[name].tobytes()
                    for _ in range(repeats[i]):
                        handles[name].write(buf)
            if (j + 1) % 50 == 0 or j in (0, len(source) - 1):
                print(
                    f"{j + 1}/{len(source)} states, {time.monotonic() - start:.1f} s", flush=True
                )
    if indices:
        for k in views:
            name = f"{k}.mp4"
            meta["videos"][name] = inspect_video(out / name, len(indices), args.fps, w, h)
    if sha(args.run / "replay-frames.npz") != digest:
        raise RuntimeError("Source archive changed during render")
    meta["elapsed_s"] = time.monotonic() - start
    (out / "render.json").write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", type=Path, default=ROOT / "runs" / "panda")
    p.add_argument("--output", type=Path, help="New directory, default RUN/film")
    p.add_argument("--view", choices=("all", *VIEWS), default="all")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--scale", type=float, choices=(1.0, 1.5, 2.0), default=2.0)
    p.add_argument("--fps", type=int, default=50)
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--stills-only", action="store_true")
    p.add_argument("--frames", type=int, nargs="+", help="Still state indices, -1 is last")
    args = p.parse_args()
    if args.width % 2 or args.height % 2 or args.height < 270 or args.width / args.height < 1.5:
        p.error("Even dimensions, height >= 270 and aspect ratio >= 1.5 required")
    out = (args.output or (args.run / "film")).resolve()
    if out.exists():
        p.error(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "film"
        render(args, stage)
        stage.rename(out)
    print(out)
