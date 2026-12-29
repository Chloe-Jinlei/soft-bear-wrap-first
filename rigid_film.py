#!/usr/bin/env python3
"""Render only committed rigid-bear / FEM cloth frames, in SI units.

    python rigid_film.py --run runs/rigid --output runs/rigid/film
    python rigid_film.py --run runs/rigid --output build/stills --stills-only --frames 0 -1

Requires the repo environment, ffmpeg/ffprobe, EGL and (for Chinese captions)
fonts-noto-cjk. All four films use exactly the same source state indices.
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import time
import tomllib

import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

from fem_ipc.render import (
    VERT, DEPTH, QUAD, Mesh, Skin, encoder, inspect_video, matrix,
    projection, sample_indices, sha, view,
)

ROOT = Path(__file__).resolve().parent
VIEWS = ("front", "rear", "top", "sequence")
LABELS = dict(lift="提起衣片", align="对准袖口", thread="双臂穿袖",
              wrap="包裹身体", press="压合魔术贴", release="松开后观察")
NVIDIA = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
if NVIDIA.exists():
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(NVIDIA))
    os.environ.setdefault("GLCONTEXT_DEVICE_INDEX", "0")


# Use a wide penumbra on the floor. The textured surfaces retain sharper
# contact shadows, especially at the aperture boundaries. All dimensions in m.
FRAG = """#version 330
in vec3 p, n, s;
in vec2 tex;
uniform vec3 eye, light;
uniform int material;
uniform sampler2D albedo, shadow_map;
uniform float table;
uniform vec2 size;
out vec4 rgb;
const mat2 rot = mat2(-.73737,.67549,-.67549,-.73737);
float shadow(float nl) {
    if(any(lessThan(s,vec3(0.))) || any(greaterThan(s,vec3(1.)))) return 1.;
    float d=s.z-(.00055+.00105*(1.-nl));
    float sep=max(0.,(d-texture(shadow_map,s.xy).r)*1.6);
    float radius=(material==3 ? .024 : .005);
    vec2 u=vec2(radius,0.);
    float vis=0.;
    float phi=6.283*fract(52.982*fract(dot(floor(gl_FragCoord.xy),vec2(.06711056,.00583715))));
    u=vec2(cos(phi),sin(phi))*radius;
    // Integrate a soft source with receiver bias on the curved surfaces.
    for(int i=0;i<32;++i){
        u=rot*u;
        float r=sqrt((float(i)+.5)/32.);
        float z=texture(shadow_map,s.xy+u*r).r;
        float bias=.00025+.75*radius*r*(1.-nl);
        vis+=smoothstep(-.001,.001,z-d+bias);
    }
    float contact=smoothstep(.001,.008,sep);
    if(material==3) return vis/32.;
    return mix(1.,vis/32.,.78+.22*contact);
}
float noise(vec2 v) {
    vec3 q=fract(vec3(v.xyx)*vec3(.1031,.1030,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
void main(){
    vec3 V=normalize(eye-p), N=normalize(n);
    vec2 screen=gl_FragCoord.xy/size;
    if(material==3){
        // Continuous studio sweep. Plane height is the physical tabletop.
        float r=length(p.xy-vec2(0.,.055));
        float edge=1.-exp(-r*r*1.45);
        float warm=exp(-4.*dot(screen-vec2(.41,.34),screen-vec2(.41,.34)));
        vec3 c=mix(vec3(.80,.85,.855),vec3(.62,.736,.77),edge);
        c+=vec3(.093,.044,.016)*warm;
        c-=vec3(.04,.045,.04)*dot(screen-.5,screen-.5);
        if(r<1.) {
            float soft=shadow(1.);
            float raw=texture(shadow_map,s.xy).r;
            float near=1.-smoothstep(.0,.024,(s.z-raw)*1.6);
            float hard=1.-smoothstep(-.001,.0002,raw-s.z+.00035);
            c*=1.-(.225*vec3(.98,.96,.89)*(1.-soft)+.22*hard*near);
            // Fixed contact zone below both feet.
            vec2 a=(vec2(abs(p.x)-.061,p.y-.064))/vec2(.093,.103);
            c*=1.-.13*exp(-dot(a,a));
        }
        c=mix(c,vec3(.61,.726,.76),smoothstep(1.10,2.30,r));
        rgb=vec4(c+.004*(noise(floor(gl_FragCoord.xy))-.5),1.);
        return;
    }
    if(dot(N,V)<0.) N=-N;
    vec3 base=texture(albedo,tex).rgb;
    if(material==2){
        // Dye-only trim around the two true holes, in rest coordinates.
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
    } else {
        float nap=noise(floor(vec2(1850.,1460.)*tex));
        base*=1.+.077*(nap-.5)*(1.-smoothstep(.0006,.0018,length(fwidth(tex))));
    }
    float nl=max(dot(N,light),0.), key=nl>0. ? shadow(nl) : 0.;
    float sky=.52+.48*N.z;
    vec3 fill=mix(vec3(.29,.27,.26),vec3(.52,.61,.69),sky);
    float rim=max(dot(N,normalize(vec3(.54,.99,.65))),0.);
    vec3 direct=vec3(1.,.925,.830)*key*nl*.895 + vec3(.39,.42,.46)*rim;
    float gloss=pow(max(dot(normalize(light+V),N),0.),62.);
    float fresnel=pow(1.-clamp(dot(N,V),0.,1.),3.);
    vec3 c=pow(base,vec3(2.2))*(fill+direct)+.009*gloss*key;
    c+=mix(vec3(.040,.056,.068),vec3(.172,.115,.068),float(material==1))
         *fresnel*(.55+.65*max(key*nl,rim));
    c*=.75+.25*smoothstep(.002,.043,p.z-table);
    vec3 high=max(c-vec3(.68),vec3(.0));
    c=min(c,vec3(.68))+.32*(1.-exp(-high/.32));
    rgb=vec4(pow(max(c,vec3(0.)),vec3(1./2.2)),1.);
}
"""
POST = """#version 330
in vec2 tex;
uniform sampler2D source, depth;
uniform vec2 size;
uniform float focal;
out vec4 rgb;
float z(vec2 tc){
    // Mirror samples at the frame edge, preventing a dark border on the floor.
    vec2 q=1.-abs(1.-abs(tc));
    return .06/(1.-texture(depth,q).r*(1.-.06/16.));
}
void main(){
    vec3 c=texture(source,tex).rgb;
    float d=z(tex), occlusion=0.;
    vec2 dir=vec2(0.,1.);
    for(int i=0;i<18;++i){
        dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;
        float r=.0018+float(i)*.00125;
        vec2 off=dir*max(1.5,r*focal/d)/size;
        float a=d-z(tex+off), b=d-z(tex-off);
        float horizon=max(0.,a+b-.1*r);
        occlusion+=smoothstep(.0,r,horizon)*(1.-smoothstep(.024,.083,abs(a)+abs(b)));
    }
    vec2 e=min(tex,1.-tex);
    float fade=smoothstep(.0,.03,min(e.x,e.y));
    rgb=vec4(c*(1.-.018*occlusion*fade),1.);
}
"""


class Studio:
    def __init__(self, width, height, scale):
        self.size = (width, height)
        size = tuple(round(v * scale) for v in self.size)
        self.ctx = c = gl.create_standalone_context(backend="egl")
        self.device = c.info["GL_RENDERER"]
        print("EGL", self.device, flush=True)
        self.shader = c.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.depth_shader = c.program(vertex_shader=DEPTH, fragment_shader="#version 330\nvoid main(){}")
        self.post = c.program(vertex_shader=QUAD, fragment_shader=POST)
        self.screen = c.vertex_array(self.post, [])
        self.post["source"], self.post["depth"] = 0, 1
        self.post["size"] = size
        color = c.texture(size, 3)
        depth = c.depth_texture(size)
        depth.compare_func = ""
        depth.repeat_x = depth.repeat_y = color.repeat_x = color.repeat_y = False
        self.source = c.framebuffer([color], depth)
        self.out = c.simple_framebuffer(self.size, components=3)
        self.shader["albedo"], self.shader["shadow_map"] = 0, 1
        self.shadow = c.depth_texture((3072, 3072))
        self.shadow.compare_func = ""
        self.shadow.repeat_x = self.shadow.repeat_y = False
        self.shadow_fbo = c.framebuffer(depth_attachment=self.shadow)
        light = np.array([-.48, -.67, 1.19])
        light /= np.linalg.norm(light)
        h = tomllib.loads((ROOT / "config.toml").read_text())["table"]["height"]
        self.shader["light"], self.shader["table"], self.shader["size"] = tuple(light), h, size
        center = np.array([0., -.06, h+.195])
        light_vp = np.diag([1.42, 1.42, -1.25, 1.]) @ view(center + light * 1.6, center)
        light_vp[2, 3] -= 2.
        for shader in (self.shader, self.depth_shader):
            shader["light_vp"].write(matrix(light_vp))
            shader["model"].write(matrix(np.eye(4)))
        self.textures = {}
        for k, file in [(1, "bear_fur.png"), (2, "cotton_weave.png")]:
            with Image.open(ROOT / "assets" / file) as pic:
                tex = pic.convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                texture = c.texture(tex.size, 3, tex.tobytes())
                texture.build_mipmaps()
                texture.anisotropy = 8.
                texture.repeat_y, texture.repeat_x = False, k == 1
                self.textures[k] = texture
        with np.load(ROOT / "assets/bear.npz", allow_pickle=False) as bear:
            skin = Skin(bear)
        with np.load(ROOT / "assets/cotton.npz", allow_pickle=False) as cotton:
            self.faces, uv = cotton["faces"], cotton["uv"]
        self.surface = skin.faces

        def body(faces, uv, kind):
            tc = uv[faces].copy()
            if kind == 1:
                seam = np.ptp(tc[:, :, 0], axis=1) > .5
                tc[:, :, 0] += seam[:, None] & (tc[:, :, 0] < .5)
            zero = np.zeros((3 * len(faces), 3))
            return Mesh(self, zero, zero, (1., 1., 1.), kind, tc.reshape(-1, 2))

        self.bear = body(self.surface, skin.uv, 1)
        self.cloth = body(self.faces, uv, 2)
        plane = np.array([[-12, -12, h], [12, -12, h], [12, 12, h], [-12, 12, h]])
        tri = plane[[0, 1, 2, 0, 2, 3]]
        self.table = Mesh(self, tri, np.tile([0., 0., 1.], (6, 1)), (1., 1., 1.), 3)

    def update(self, bear, cloth):
        self.bear.deform(bear, self.surface)
        self.cloth.deform(cloth, self.faces)
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.)
        self.bear.zvao.render()
        self.cloth.zvao.render()

    def draw(self, cam):
        eye, target, fov, up = cam
        source, out = self.source, self.out
        self.ctx.enable_only(gl.DEPTH_TEST)
        source.use()
        source.clear(.61, .726, .76, 1., depth=1.)
        shader = self.shader
        shader["projection"].write(matrix(projection(out.width / out.height, fov) @ view(eye, target, up)))
        shader["eye"] = tuple(eye)
        self.shadow.use(1)
        for item in (self.bear, self.cloth, self.table):
            shader["material"] = item.material
            if item.material in self.textures:
                self.textures[item.material].use(0)
            item.vao.render()
        self.ctx.enable_only(0)
        out.use()
        source.color_attachments[0].use(0)
        source.depth_attachment.use(1)
        self.post["focal"] = .5 * source.height / np.tan(np.radians(fov) * .5)
        self.screen.render(vertices=3)
        return Image.frombytes("RGB", self.size, out.read(components=3, alignment=1), "raw", "RGB", 0, -1)


def read_data(run):
    archive = run / "replay-frames.npz"
    names = dict(bear="bear_positions", cloth="cloth_positions", time="time_s",
                 phase="phase", bonds="active_bonds")
    with np.load(archive, allow_pickle=False) as a:
        data = {key: a[key if key in a else alias] for key, alias in names.items()
                if key in a or alias in a}
    t = data["time"]
    if t.ndim != 1 or len(t) == 0 or not np.all(np.diff(t) > 0):
        raise ValueError("Expected increasing timestamps")
    if data["bear"].ndim == 2:
        data["bear"] = np.broadcast_to(data["bear"], (len(t), *data["bear"].shape))
    for key, shape in dict(bear=(1832, 3), cloth=(1160, 3), time=(), phase=(), bonds=()).items():
        if key == "bonds" and key not in data:
            continue
        value = data[key]
        if value.shape != (len(t), *shape) or (key != "phase" and not np.isfinite(value).all()):
            raise ValueError(f"Invalid replay channel {key}: {value.shape}")
    data["phase"] = data["phase"].astype(str)
    return data, sha(archive)


def orbit(yaw, pitch, center, distance, fov):
    a, b = np.radians([yaw, pitch])
    horizontal = np.array([np.sin(a), -np.cos(a), 0.])
    vertical = np.array([0., 0., 1.])
    target = np.array(center)
    up = vertical * np.cos(b) - horizontal * np.sin(b)
    eye = target + distance * (horizontal * np.cos(b) + vertical * np.sin(b))
    return eye, target, float(fov), up


def fixed_cam(data, aspect, yaw, pitch):
    """Centre the complete recording in a static camera. All extrema matter."""
    eye, target, _, up = orbit(yaw, pitch, (0., -.03, .962), 1.94, 30)
    R = view(eye, target, up)[:3, :3]
    points = np.vstack([data["cloth"].reshape(-1, 3), data["bear"][0]])
    xy = (points - eye) @ R[:2].T
    depth = (eye - points) @ R[2]
    for _ in range(4):
        p = xy / depth[:, None]
        shift = (p.min(0) + p.max(0)) * depth.mean() / 2
        xy -= shift
        eye += shift @ R[:2]
        target += shift @ R[:2]
    slope = np.max(np.abs(xy / depth[:, None]) / [aspect * .917, .875])
    return eye, target, float(2 * np.degrees(np.arctan(slope))), up


def traveling_cam(data, aspect):
    """Continuous orbit keyed to the actual simulation stage boundaries."""
    t, phase = data["time"], data["phase"]
    # Relative stage time, azimuth, elevation, target y and z, viewing distance.
    plan = {
        "lift": [(0., -6, 50, -.098, .895, 1.68), (.18, -6, 50, -.098, .895, 1.68),
                 (.89, -12, 28, -.124, .950, 1.35)],
        "align": [(0., -12, 26, -.098, .962, 1.30),
                  (.82, -12, 14, .023, .975, 1.10)],
        "thread": [(0., -10, 13, .037, .975, 1.065), (.76, 14, 11, .051, .974, 1.050)],
        "wrap": [(0., 27, 18, .060, .979, 1.080), (.44, 94, 56, .082, .966, 1.17),
                 (.90, 168, 24, .112, .965, .96)],
        "press": [(0., 176, 17, .148, .951, .82), (.85, 192, 10, .174, .947, .71)],
        "release": [(0., 193, 10, .175, .947, .71), (.30, 194, 10, .175, .947, .71),
                    (1., 194, 10, .175, .947, .71)],
    }
    rows = []
    for k, label in enumerate(LABELS):
        ids = np.flatnonzero(phase == label)
        if not len(ids):
            continue
        a, b = t[ids[0]], t[min(ids[-1]+1, len(t)-1)]
        for fraction, *params in plan[label]:
            stamp = a + (b-a)*fraction
            if not rows or stamp > rows[-1][0]:
                rows.append([stamp, *params])
    if len(rows) < 2:
        return [fixed_cam(data, aspect, -9., 22.)] * len(t)
    times, params = np.array(rows)[:, 0], np.array(rows)[:, 1:]
    path = PchipInterpolator(times, params, axis=0)(np.clip(t, times[0], times[-1]))
    return [orbit(yaw, pitch, (0., y, z), d*max(1., (16/9)/aspect), 32.)
            for yaw, pitch, y, z, d in path]


def font(name, size):
    if name.startswith("NotoSansCJK-"):
        return ImageFont.truetype(f"{name}.ttc", size, index=2)
    return ImageFont.truetype(f"{name}.ttf", size)


class Caption:
    """Small unobtrusive labels on the moving shot only."""
    def __init__(self, width, height, data):
        self.s = height/1080
        self.width, self.height = width, height
        self.data = data
        self.t0, self.t1 = data["time"][[0, -1]]
        self.head = font("NotoSansCJK-Bold", self.u(49))
        self.lab = font("NotoSansCJK-Medium", self.u(32))
        self.clock = font("NotoSansMono-Regular", self.u(33))
        self.num = font("NotoSansMono-Bold", self.u(36))
        self.order = list(dict.fromkeys(data["phase"].tolist()))
        self.markers = [data["time"][np.flatnonzero(data["phase"] == j)[0]]
                        for j in self.order[1:]]

    def u(self, v):
        return round(self.s*v)

    def apply(self, im, i):
        w, h, u = self.width, self.height, self.u
        t = self.data["time"][i]
        label = self.data["phase"][i]
        n = self.order.index(label) + 1
        x, y = u(66), u(79)
        ink, accent = "#152f38", "#00615e"
        p = ImageDraw.Draw(im)
        p.text((x, y), f"{n:02d}", fill=accent, font=self.num, anchor="lm")
        p.line((x+u(64), y-u(20), x+u(64), y+u(20)), fill=accent, width=u(3))
        p.text((x+u(88), y), ("撤去牵引" if label=="release" and t<12 else LABELS.get(label, label)), fill=ink, font=self.head, anchor="lm")
        p.text((w-x, y), f"{t:05.2f} s", fill=ink, font=self.clock, anchor="rm")
        if label in ("press", "release") and "bonds" in self.data:
            bonds = int(self.data["bonds"][i])
            p.line((w-x-u(182), y-u(17), w-x-u(182), y+u(17)), fill=accent, width=u(2))
            p.text((w-x-u(218), y), f"有效粘合点  {bonds}",
                   fill=accent if bonds else ink, font=self.lab, anchor="rm")
        # Keep the scale linear in physical time across all stages.
        y = h-u(36)
        r = max(0., min(1., (t-self.t0)/max(self.t1-self.t0, 1.e-6)))
        p.line((x, y, w-x, y), "#8dabad", width=u(4))
        p.line((x, y, round(x+(w-2*x)*r), y), accent, width=u(5))
        for first in self.markers:
            xx = x + (w-2*x)*(first-self.t0)/max(self.t1-self.t0, 1.e-6)
            p.line((xx, y-u(7), xx, y+u(7)), accent if t>=first else "#739396", width=u(3))
        return im


def render(args, out):
    start = time.monotonic()
    w, h = args.width, args.height
    views = list(VIEWS) if args.view == "all" else [args.view]
    data, digest = read_data(args.run)
    t = data["time"]
    selected = [] if args.stills_only else sample_indices(t, args.fps).tolist()
    stills = {0, len(t)-1}
    for label in np.unique(data["phase"]):
        at = np.flatnonzero(data["phase"] == label)
        stills.add(int(at[len(at)//2]))
    if args.frames:
        stills = {int(np.arange(len(t))[k]) for k in args.frames}
    source = sorted(set(selected) | stills)
    repeats = np.bincount(selected, minlength=len(t))
    cameras = {}
    orientations = {"front": (0., 12.), "rear": (180., 14.), "top": (0., 90.)}
    for name in views:
        if name == "sequence":
            cameras[name] = traveling_cam(data, w/h)
            caption = Caption(w, h, data)
        else:
            cameras[name] = [fixed_cam(data, w/h, *orientations[name])] * len(t)
    # The final inspection pairs same-time front and back crops in the master.
    # The original three independent videos keep their fixed cameras throughout.
    inspect_from = len(t)
    inspect_cams = []
    if "sequence" in views:
        release = np.flatnonzero(data["phase"] == "release")
        if len(release):
            inspect_from = int(release[min(len(release)-1, round(.32*len(release)))])
            inspect_cams = [orbit(yaw, 10, (0., .080, .984), 1.17, 32.) for yaw in (0., 180.)]
    renderer = Studio(w, h, args.scale)
    meta = dict(archive_sha256=digest, script_sha256=sha(Path(__file__)),
                assets_sha256={name: sha(ROOT / "assets" / name) for name in
                               ("bear.npz", "cotton.npz", "bear_fur.png", "cotton_weave.png")},
                device=renderer.device, scale=args.scale, fps=args.fps,
                state_indices=selected, stills={}, videos={},
                method="Committed surface positions only, no interpolation. UV trim around apertures. Studio sweep at table height. Sequence labels use the recorded phase and active bonds.",
                camera_convention="eye_xyz_m, target_xyz_m, vertical_fov_deg, up_xyz",
                sequence_side_by_side_from_state=inspect_from if inspect_cams else None,
                sequence_inspection_central_half_crops=[
                    [p.tolist(), q.tolist(), f, up.tolist()] for p,q,f,up in inspect_cams],
                cameras={k: [[p.tolist(), q.tolist(), f, up.tolist()]
                             for p, q, f, up in (v if k=="sequence" else v[:1])]
                         for k, v in cameras.items()})
    out.mkdir()
    with ExitStack() as stack:
        handles = {k: stack.enter_context(encoder(out/f"{k}.mp4", w, h, args.fps, args.crf))
                   for k in views} if selected else {}
        for j, i in enumerate(source):
            renderer.update(data["bear"][i], data["cloth"][i])
            for k in views:
                if k == "sequence" and i >= inspect_from:
                    pic = Image.new("RGB", (w, h))
                    for col, cam in enumerate(inspect_cams):
                        a = w//4
                        part = renderer.draw(cam).crop((a, 0, a+w//2, h))
                        pic.paste(part, (col*(w//2), 0))
                    ImageDraw.Draw(pic).line((w//2, 0, w//2, h), "#a0b6bc", width=1)
                else:
                    pic = renderer.draw(cameras[k][i])
                if k == "sequence":
                    caption.apply(pic, i)
                if i in stills:
                    name = f"{k}-{i:05d}.png"
                    pic.save(out/name, compress_level=3)
                    meta["stills"][name] = dict(state=i, time_s=float(t[i]), phase=str(data["phase"][i]))
                if repeats[i]:
                    buf = pic.tobytes()
                    for _ in range(repeats[i]):
                        handles[k].write(buf)
            if (j+1) % 50 == 0 or j in (0, len(source)-1):
                print(f"{j+1}/{len(source)} states, {time.monotonic()-start:.1f} s", flush=True)
    if selected:
        for k in views:
            name = f"{k}.mp4"
            meta["videos"][name] = inspect_video(out/name, len(selected), args.fps, w, h)
    if sha(args.run/"replay-frames.npz") != digest:
        raise RuntimeError("Source archive changed during render")
    meta["elapsed_s"] = time.monotonic()-start
    (out/"render.json").write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=ROOT/"runs"/"rigid")
    p.add_argument("--output", type=Path, help="New directory, default RUN/film")
    p.add_argument("--view", choices=("all", *VIEWS), default="all")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--scale", type=float, choices=(1., 1.5, 2.), default=2.)
    p.add_argument("--fps", type=int, default=50)
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--stills-only", action="store_true")
    p.add_argument("--frames", type=int, nargs="+", help="Still state indices, -1 is last")
    args = p.parse_args()
    if args.width % 2 or args.height % 2 or args.height < 270 or args.width/args.height < 1.5:
        p.error("Even dimensions, height >= 270 and aspect ratio >= 1.5 required")
    out = (args.output or (args.run/"film")).resolve()
    if out.exists():
        p.error(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"film"
        render(args, stage)
        stage.rename(out)
    print(out)
