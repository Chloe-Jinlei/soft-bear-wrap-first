#!/usr/bin/env python3
"""Create a self-contained, time-linked HTML viewer for two soft_audit reports.

python v2_metrics.py --run runs/a --repeat runs/b --output comparison.html

Only Python's standard library is needed. All classifications come directly
from the audit. No mesh, pose, physical threshold or simulation is changed.
"""

import argparse
import csv
import json
from pathlib import Path

PHASES = {
    "approach": "接近衣片",
    "grasp": "抓衣",
    "lift": "提起",
    "align": "移向胸前",
    "wrap": "包裹躯干",
    "press": "压合背部",
    "release": "松开衣片",
    "reposition": "移动夹爪",
    "reseal": "补压魔术贴",
    "retreat": "撤回夹爪",
    "settle": "观察衣片",
    "finish": "背部补压",
    "approach_paws": "移向袖口",
    "insert": "伸入袖口",
    "grip_paws": "夹取熊掌",
    "pull": "向外拉动",
    "seat": "向内上方推整衣片",
    "hold": "保持与调整",
    "open": "张开夹爪",
    "withdraw": "撤爪与观察",
    "regrasp": "换抓熊掌",
}
LABELS = {
    "reference_inputs_unchanged": "原始输入保持不变",
    "sampling_100hz": "以 100 Hz 采样",
    "original_soft_bear_properties": "沿用软体熊物性",
    "original_garment_and_contact": "沿用衣片与接触参数",
    "friction_grips_configured": "配置摩擦抓取",
    "bear_above_table": "熊在桌面以上",
    "cloth_above_table": "衣片在桌面以上",
    "original_hanging_pose": "熊臂初始自然下垂",
    "fixed_base_18mm": "仅固定底部 18 mm",
    "soft_body_deformed": "熊发生软体形变",
    "no_inverted_or_collapsed_tetrahedra": "四面体无翻转或塌缩",
    "no_gripper_bindings": "夹爪无绑定",
    "no_bear_position_drives": "熊无位置驱动",
    "no_cloth_fixed_nodes": "衣片无固定节点",
    "no_rim_position_drives": "袖口无位置驱动",
    "only_fastener_targets": "仅魔术贴有目标约束",
    "initially_unthreaded": "初始未穿袖",
    "geometric_wrap": "达到躯干包裹条件",
    "geometric_wrap_final": "末帧保持包裹",
    "both_sleeves_out_during_replay": "曾有双掌同时完全穿出",
    "all_paws_crossed_outwards": "双掌所有采样点均通过向外穿越核验",
    "wrap_before_first_bond": "包裹早于首次粘合",
    "bond_masks_and_counts_match": "粘合掩码与计数符合复核",
    "bond_targets_and_stiffness_match": "粘合目标与刚度符合复核",
    "bonded_through_end": "首次粘合后持续有激活点",
    "pads_follow_robot_fk": "指垫跟随机械臂正运动学",
    "lagged_feedback_consistent": "滞后反馈一致",
    "box_cloth_separated": "指垫与衣片无相交且帧间确认分离",
    "box_bear_separated": "指垫与熊无相交且帧间确认分离",
    "loaded_frictional_lift": "带载摩擦提起",
    "loaded_while_wrapping": "包裹时带载",
    "sustained_grip_until_first_bond": "抓持至首次粘合",
    "initial_horizontal_and_undistorted": "初始衣片平铺无变形",
    "initial_above_table_footprint": "衣片初始在桌面范围",
    "initially_ungrasped": "初始未夹住衣片",
    "table_support_before_grasp": "抓衣前有桌面支撑",
    "lifted_clear_in_both_grippers": "双爪提离桌面",
    "stays_clear_after_lift": "提起后保持离桌",
    "lift_before_wrap": "先提起再包裹",
    "robot_visual_shells_clear": "机械臂可视外壳无相交",
    "surface_and_gap": "表面相交与帧间间隙核验通过",
    "both_sleeves_out_final": "末帧双掌均完全穿出",
    "final_pads_clear_with_observation": "末段有持续脱离观测",
    "both_out_through_free_interval": "脱离后双掌持续完全穿出",
    "final_68_bonds": "末帧 68 个粘合点全激活",
    "final_68_pairs_in_tolerance": "末帧 68 对对应点全合格",
    "all_68_bonded_through_free_interval": "脱离后持续激活 68 个粘合点",
    "all_68_pairs_in_tolerance_through_free_interval": "脱离后 68 对对应点持续合格",
}
for side, label in (("left", "左"), ("right", "右")):
    for key, text in {
        "descends_from_above": "爪从上方接近",
        "closes_to_loaded_pinch": "爪闭合后带载",
        "grip_after_wrap": "掌在包裹后夹取",
        "pull_after_wrap": "掌在包裹后外拉",
        "complete_passage_after_wrap": "掌在包裹后完全穿出",
        "loaded_paw_pull": "掌带载拉出",
        "opening_fan_consistent": "袖口扇面方向始终一致",
    }.items():
        LABELS[f"{side}_{key}"] = label + text


def phase_name(value):
    for side, text in (("left", "左"), ("right", "右")):
        if value.startswith(side + "_") or value.endswith("_" + side):
            rest = value.removeprefix(side + "_").removesuffix("_" + side)
            return text + "侧 · " + PHASES.get(rest, rest)
    return PHASES.get(value, value)


def read_run(folder):
    audit = folder / "audit"
    summary = json.loads((audit / "summary.json").read_text(encoding="utf-8"))
    events = []

    def event(i, kind, label):
        i = int(i)
        if i < 0 or i + int(kind != "hit") >= summary["frames"]:
            raise ValueError(f"Event outside the saved time window in {folder}")
        events.append([i, kind, label])

    for surface, name in (("cloth", "衣片"), ("bear", "熊")):
        report = summary["pad_geometry"][surface]
        for key, kind in (
            ("intersection_frames", "hit"),
            ("interval_contacts", "sweep"),
            ("unresolved_intervals", "unknown"),
        ):
            for i, pad in report[key + "_and_boxes"]:
                event(i, kind, f"指垫 {pad} 与{name}")
    geometry = summary["geometry"]
    if geometry:
        for key, kind in (
            ("contact_intervals", "sweep"),
            ("unresolved_intervals", "unknown"),
        ):
            for i in geometry[key]:
                event(i, kind, "熊与衣片")
    fields = (
        "t",
        "phase",
        "leftMin",
        "rightMin",
        "leftMean",
        "rightMean",
        "leftOut",
        "rightOut",
        "leftPoints",
        "rightPoints",
        "leftPinch",
        "rightPinch",
        "both",
        "bonds",
        "pairs",
        "clear",
    )
    data = {k: [] for k in fields}
    with (
        (audit / "frames.csv").open(encoding="utf-8", newline="") as frames,
        (audit / "alignment-history.csv").open(
            encoding="utf-8", newline=""
        ) as alignment,
    ):
        for i, (f, a) in enumerate(
            zip(csv.DictReader(frames), csv.DictReader(alignment), strict=True)
        ):
            t = float(f["time_s"])
            if not (
                int(f["frame"]) == i == int(a["frame"])
                and t == float(a["time_s"])
                and f["phase"] == a["phase"]
                and f["active_bonds"] == a["active_bonds"]
                and (i == 0 or t > data["t"][-1])
            ):
                raise ValueError(f"Inconsistent audit files at frame {i} in {folder}")
            data["t"].append(t)
            data["phase"].append(f["phase"])
            data["bonds"].append(int(f["active_bonds"]))
            data["pairs"].append(int(a["pair_geometry_count"]))
            for side in ("left", "right"):
                for spec in ("min", "mean"):
                    data[side + spec.title()].append(
                        round(float(f[side + "_paw_" + spec + "_mm"]), 6)
                    )
                data[side + "Points"].append(int(f[side + "_paw_points_outside"]))
            for key, field in (
                ("both", "both_fully_out"),
                ("clear", "all_pads_clear"),
                ("leftOut", "left_fully_out"),
                ("rightOut", "right_fully_out"),
                ("leftPinch", "left_paw_pinch"),
                ("rightPinch", "right_paw_pinch"),
            ):
                data[key].append({"True": 1, "False": 0}[f[field]])
            if not summary["quick"]:
                for field, label in (
                    ("robot_bear_pairs", "机械臂外壳与熊"),
                    ("robot_cloth_pairs", "机械臂外壳与衣片"),
                    ("bear_cloth_intersection_pairs", "熊与衣片"),
                    ("bear_self_intersection_pairs", "熊自交"),
                    ("cloth_self_intersection_pairs", "衣片自交"),
                ):
                    if int(f[field]) > 0:
                        event(i, "hit", label + f"（{f[field]} 对）")
    if len(data["t"]) != summary["frames"] or not data["t"]:
        raise ValueError(f"Summary frame count mismatch in {folder}")
    return dict(
        **data,
        labels={p: phase_name(p) for p in sorted(set(data["phase"]))},
        leftTotal=summary["sleeves"]["left"]["paw_samples"],
        rightTotal=summary["sleeves"]["right"]["paw_samples"],
        total=summary["velcro"]["possible_source_nodes"],
        wrap=summary["wrap"]["first_majority_s"],
        bond=summary["velcro"]["first_bonded_state_s"],
        intervals=summary["both_out_intervals_s"],
        free=summary["release"]["free_start_s"],
        freeDuration=summary["release"]["free_duration_s"],
        observation=summary["registration_free"],
        events=sorted(events),
        status=summary["status"],
        groups=[summary["checks"], summary["strict_checks"]],
        omitted=summary["omitted_checks"],
        sha=summary["archive_sha256"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--repeat", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".html", ".htm"}:
        parser.error("--output must be an HTML file")
    payload = {"runs": [read_run(args.run), read_run(args.repeat)], "names": LABELS}
    encoded = json.dumps(
        payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        PAGE.replace("__PAYLOAD__", encoded.replace("<", r"\u003c")), encoding="utf-8"
    )
    print(args.output)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>软体熊穿袖核验 · 两次运行对照</title>
<style>
*{box-sizing:border-box}
:root{--ink:#142d42;--soft:#51697c;--edge:#dce5eb;--mint:#00796b;--sky:#255eaf;--amber:#bd5107;--violet:#7541b8;--red:#b52937}
body{margin:0;font:14px/1.55 "Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;background:#f2f6f8;color:var(--ink)}
main,header>div{width:min(1440px,95%);margin:auto}
header{background:#102b40;color:white;border-bottom:3px solid #4bc3ab}
header>div,.line,.row,.tools,.tags,.pills{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header>div,.line{justify-content:space-between}
header>div{padding:20px 0}
header small{color:#bdd5e4;letter-spacing:1px}
h1,h2,h3,p{margin:0}
h1{font-size:25px;letter-spacing:1px}
h2{font-size:18px}h3{font-size:14px}
small,.sub,.key{color:var(--soft);font-size:12px}
section,article{background:white;border-radius:14px;border:1px solid var(--edge);min-width:0}
section{margin:16px 0;padding:16px 20px}
article{overflow:hidden}
.bar,.block{padding:14px 18px}
.block{border-top:1px solid var(--edge)}
.grid,.duo{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.duo{gap:10px;margin:10px 0}
button,input,select{font:inherit;accent-color:var(--mint);color:var(--ink);cursor:pointer}
button,select,input[type=number]{background:white;border:1px solid #cedce5;border-radius:7px;padding:5px 11px}
button:hover,button:focus-visible,select:hover{border-color:var(--mint);color:var(--mint)}
button[aria-pressed=true],#play{background:#164058;color:white;border-color:#164058}
button:disabled{opacity:.45;cursor:default}
.hitjump button{padding:2px 7px;color:var(--red);border-color:#f1cbc8;background:#fff5f4;font-size:12px}
.bgline{display:inline-block;width:16px;border-top:1px dashed #586a77;vertical-align:3px}
input[type=number]{width:84px;cursor:text}
input[type=range]{margin:0;min-width:150px;width:100%;height:24px}
.range{display:grid;grid-template-columns:auto 1fr auto;gap:14px;align-items:center;margin:10px 0 7px}
#time{font:bold 24px/1.3 monospace;color:var(--mint);min-width:101px}
.tools{gap:7px}.row{gap:6px}
.tags,.pills{gap:6px;margin-top:8px}
.tags button,.pills button{font-size:12px;padding:4px 8px}
.pills button{background:#e2f7ef;border-color:#b8e7d8;color:#006655}
.badge,.id{font-size:12px;font-weight:bold;padding:3px 8px;border-radius:6px;display:inline-block}
.id{background:#193c53;color:white;font-size:14px}
.bad{background:#fff0ef;color:var(--red)}
.good{background:#e1f6ee;color:#006455}
.muted{background:#ebf0f4;color:var(--soft)}
.sub{margin-top:6px}
.metric{background:#f5f8fa;padding:9px 11px;border-radius:9px}
.num{font:bold 23px/1.5 monospace;letter-spacing:-.4px}
.left{color:var(--mint)}.right{color:var(--amber)}.bonds{color:var(--sky)}.pairs{color:var(--violet)}
canvas{width:100%;height:168px;display:block;cursor:crosshair;touch-action:none}
canvas.fastener{height:117px;margin-top:4px}
.strip{position:relative}
.cursor{position:absolute;top:0;bottom:24px;width:1px;background:#143148;pointer-events:none}
.cursor:before{content:"";position:absolute;width:7px;height:7px;left:-3px;top:0;background:#143148;border-radius:50%}
.key{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.key span:before{content:"";display:inline-block;background:var(--k);width:11px;height:11px;margin-right:5px;vertical-align:-1px;border-radius:2px}
.key .dashed:before{height:0;border-top:2px dashed #3668a8;vertical-align:3px}
.key .dotted:before{height:0;border-top:2px dotted #74678e;vertical-align:3px}
aside{background:#f2f7fc;border-radius:8px;padding:9px 12px;margin-top:10px}
.events{max-height:170px;overflow:auto}
.events button{color:var(--red);text-align:left}
ul{margin:7px 0 0;padding:0;list-style:none}
li{padding:3px 0}li.bad{background:none}
li:before{content:"×";margin-right:7px;font-weight:bold}
details{margin-top:10px}
summary{cursor:pointer;color:var(--soft);font-size:13px}
code{font:11px monospace;color:var(--soft);overflow-wrap:anywhere}
details p{margin-top:4px;font-size:13px}
footer{font-size:13px;color:var(--soft);margin:16px 0 28px}
footer p{margin-top:6px}
#duplicate{padding:8px;border-radius:6px;margin-top:12px}
@supports(grid-template-rows:subgrid){
  @media(min-width:961px){article{display:grid;grid-row:span 5;grid-template-rows:subgrid;row-gap:0}.grid{row-gap:0}}
}
@media(max-width:960px){.grid{grid-template-columns:1fr}header>div{gap:3px}section{padding:12px}.bar,.block{padding:12px}.key{gap:10px}}
@media(max-width:520px){h1{font-size:20px}.num{font-size:19px}.metric{padding:7px}.range{gap:6px}.tools{gap:5px}.key{gap:5px}}
</style></head>
<body>
<header><div><h1>软体熊穿袖核验</h1><small>GENESIS　/　FEM–IPC　　双机械臂 · 两次运行对照</small></div></header>
<main>
<div class="bad" id="duplicate" hidden>两份轨迹的 SHA-256 相同，请核对是否来自两次独立运行。</div>
<section>
<div class="line">
<div class="tools"><output id="time"></output>
<button id="play">播放</button><select aria-label="播放速度" id="speed"><option value=".25">0.25×</option><option value=".5" selected>0.5×</option><option value="1">1×</option></select>
<button id="prev" title="上一采样帧（←）">←</button><button id="next" title="下一采样帧（→）">→</button>
<label>帧 <input type="number" min="0" step="1" id="frame"></label></div>
<div class="tools"><div class="row"><button id="all">全程</button><button id="pull">穿袖与松手</button></div>
<div class="row"><button id="min">最小深度</button><button id="mean">平均深度</button></div></div></div>
<div class="range"><small id="start"></small><input type="range" id="seek" aria-label="同步浏览时间轴" step="1"><small id="end"></small></div>
<div class="line">
<div class="key"><span style="--k:#a5e4cc">双掌完全穿出</span><span class="dotted">开始张爪</span><span class="dashed">持续脱离起点</span><span style="--k:#c33945">相交或待查</span><small><i class="bgline"></i> 深度阈值 <b id="limit"></b></small></div>
<small>点击或拖动曲线同步定位 · 方向键逐帧</small></div>
</section>
<div class="grid"><article id="A"></article><article id="B"></article></div>
<footer>
<h3>如何读图</h3>
<p>深度是掌部采样点到变形袖口拟合平面的有符号距离，向外为正。衣片尚未包裹时，正值也可能很大。完全穿出要求最小值 &gt; 3 mm、平均值 &gt; 30 mm，还须满足臂根与臂端方向、平面内穿越、三维扇面单次穿越和两处边缘余量 &gt; 2 mm 等条件。双掌绿色区间沿用核验结果，端点均计入。显示数字经四舍五入。</p>
<p>张爪是机械臂动作。持续脱离指末段四个指垫始终在熊和衣片的 IPC 接触范围之外，且有多于一帧的观察记录。魔术贴激活数来自粘合记录，对应点合格数来自相同材料位置的距离、法向角和相向条件检查。两者分别计数。</p>
<p>几何事件区分采样帧相交、相邻帧直线路径进入容差或相交、帧间未判定。普通抓持接触单独记录。自交与机械臂可视外壳仅核验采样帧。图中帧号从 0 开始，使用核验数据的采样帧，与视频帧号不同。</p>
<p>数据来源为各次运行的 <code>audit/summary.json</code>、<code>frames.csv</code> 与 <code>alignment-history.csv</code>。页面内嵌数据，可直接离线浏览。</p>
</footer>
</main>
<script type="application/json" id="data">__PAYLOAD__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {runs,names}=JSON.parse($('data').textContent);
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const sec=t=>t.toFixed(2)+' s';
const code=k=>esc(names[k]||k);
const badge=(text,cls)=>`<span class="badge ${cls}">${esc(text)}</span>`;
const jump=(t,text)=>t==null?'':`<button data-time="${t}">${esc(text)}</button>`;
const count=g=>`${Object.values(g).filter(Boolean).length} / ${Object.keys(g).length}`;
const eventNames={hit:'帧相交',sweep:'帧间进入容差或相交',unknown:'帧间未判定'};
const times=[...new Set(runs.flatMap(d=>d.t.map(t=>Math.round(t*1e8))))].sort((a,b)=>a-b).map(t=>t/1e8);
function locate(t){
  let lo=0,hi=times.length-1;
  while(lo<hi){const mid=(lo+hi)>>1; if(times[mid]<t)lo=mid+1;else hi=mid}
  return lo && t-times[lo-1]<times[lo]-t ? lo-1 : lo;
}
const last=times.length-1;
let at=last,view=0,metric='Min',timer=null;
$('duplicate').hidden=runs[0].sha!==runs[1].sha;
function panel(d,n){
  const id=n?'B':'A', title=n?'复算':'主运行';
  d.id=id;
  d.index=new Map(d.t.map((t,i)=>[locate(t),i]));
  d.open=d.t[d.phase.findIndex(p=>p.split('_').includes('open'))];
  d.pull=d.t[d.phase.findIndex(p=>p.includes('grip_paws')||p.includes('pull'))];
  const status={failed:['未通过','bad'],passed:['通过','good'],partial:['未完整核验','muted']};
  const end=d.t.at(-1),o=d.observation;
  const fails=d.groups.map(g=>Object.keys(g).filter(k=>!g[k]));
  const descriptions=['物理与时序','严格条件'];
  const checks=fails.map((list,i)=>list.length?`<div class="sub">${descriptions[i]} · ${list.length} 项未通过</div><ul>${list.map(k=>`<li class="bad" title="${esc(k)}">${code(k)}</li>`).join('')}</ul>`:'').join('');
  const audit=d.groups.map((g,i)=>`<h3>${descriptions[i]}</h3>${Object.entries(g).map(([k,v])=>`<p>${badge(v?'通过':'未通过',v?'good':'bad')} ${code(k)} <code>${esc(k)}</code></p>`).join('')}`).join('');
  const intervals=d.intervals.map(([a,b])=>jump(a,sec(a)+' – '+sec(b))+jump(b,'至区间末帧')).join('');
  const faults=d.events.map(([i,k,s])=>jump(d.t[i],`${d.t[i].toFixed(2)}${k==='hit'?'':'–'+d.t[i+1].toFixed(2)} s · ${eventNames[k]} · ${s}`)).join('');
  const marks=[[d.wrap,'包裹达标'],[d.bond,'首次粘合记录'],[d.pull,'夹掌或外拉起点'],[d.open,'开始张爪'],[d.free,'持续脱离'],[end,'末帧']];
  const final=`末帧双掌${d.both.at(-1)?'均完全穿出':'未同时完全穿出'}　激活 ${d.bonds.at(-1)}/${d.total}　对应合格 ${d.pairs.at(-1)}/${d.total}`;
  $(id).innerHTML=`
    <div class="bar">
      <div class="line"><div class="row"><span class="id">${id}</span><h2>${title}</h2>${badge(...status[d.status])}</div>
      <div class="row"><small>物理与时序</small><b>${count(d.groups[0])}</b>　<small>严格</small><b>${count(d.groups[1])}</b></div></div>
      <div class="sub">${d.t.length} 帧 · ${sec(end)}　${final}</div>
      ${d.events.length?`<div class="hitjump sub">${jump(d.t[d.events[0][0]],'定位首条几何事件 · '+sec(d.t[d.events[0][0]]))}　共 ${d.events.length} 条</div>`:''}
    </div>
    <div class="block">
      <div id="${id}state" class="line"></div>
      <div id="${id}paws" class="duo"></div>
      <div class="strip"><canvas id="${id}depth" aria-label="${title}左右掌穿出深度"></canvas><div class="cursor"></div></div>
      <div id="${id}velcro" class="line"></div>
      <div class="strip"><canvas class="fastener" id="${id}bond" aria-label="${title}魔术贴计数"></canvas><div class="cursor"></div></div>
      <div id="${id}event"></div>
      <div class="tags">${marks.filter(([t])=>t!=null).map(([t,s])=>jump(t,s+' '+sec(t))).join('')}</div>
    </div>
    <div class="block">
      <h3>双掌完全穿出区间</h3>
      <div class="pills">${intervals||'未出现双掌同时完全穿出的采样帧'}</div>
      <aside>${d.free==null?'末段无持续脱离观测':`持续脱离　${sec(d.free)} – ${sec(end)}　共 ${sec(d.freeDuration)}
        <div class="sub">期间最低激活 ${o.minimum_active_sites}/${d.total}　最低对应合格 ${o.minimum_corresponding_pairs_in_tolerance}/${d.total}　双掌${d.groups[1].both_out_through_free_interval?'持续完全穿出':'未持续完全穿出'}</div>`}</aside>
    </div>
    <div class="block"><div class="line"><h3>相交与帧间检查</h3>
      ${badge(d.events.length+' 条事件',d.events.length?'bad':'muted')}</div>
      <div class="events tags">${faults||'<small>已核验部分无几何事件</small>'}</div>
      ${d.omitted.length?`<div class="bad">未检查　${d.omitted.map(code).join('、')}</div>`:''}
    </div>
    <div class="block"><h3>未通过的核验项</h3>${checks||'<div class="sub">已核验部分均通过</div>'}
    <details><summary>查看全部核验项与轨迹指纹</summary>${audit}
    <div class="sub">轨迹 SHA-256</div><code>${esc(d.sha)}</code></details></div>`;
}
runs.forEach(panel);
const candidates=runs.map(d=>d.pull).filter(t=>t!=null);
const focus=candidates.length?locate(Math.min(...candidates)-.65):0;
$('pull').disabled=!focus;
function scale(){
  const limit=metric==='Min'?3:30;
  let lo=0,hi=limit;
  for(const d of runs){
    for(let i=0;i<d.t.length;i++){
      if(d.t[i]<times[view]-1e-7) continue;
      for(const s of ['left','right']){
        const val=d[s+metric][i];lo=Math.min(lo,val);hi=Math.max(hi,val);
      }
    }
  }
  const size=(hi-lo)/4;
  const tick=[1,2,5,10,20,25,50,100,200,500,1000].find(x=>x>=size)||1000;
  return {lo:Math.floor(lo/tick)*tick,hi:Math.ceil(hi/tick)*tick,tick,limit};
}
const pad=41,tail=13;
const pos=(t,w)=>pad+(w-pad-tail)*(t-times[view])/(times[last]-times[view]||1);
function draw(d,depth,yScale){
  const c=$(d.id+(depth?'depth':'bond')),w=c.clientWidth,h=c.clientHeight,r=window.devicePixelRatio||1;
  c.width=Math.round(w*r);c.height=Math.round(h*r);
  const ctx=c.getContext('2d');ctx.scale(r,r);
  const top=10,bottom=h-24;
  const x=t=>pos(t,w);
  const {lo,hi,tick,limit}=depth?yScale:{lo:0,hi:d.total,tick:d.total/2};
  const y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
  function line(x1,y1,x2,y2,color,width=1,dash=[]){
    ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke();
  }
  ctx.font='11px monospace';ctx.fillStyle='#526779';ctx.textAlign='right';
  for(let a=lo;a<=hi;a+=tick){
    line(pad,y(a),w-tail,y(a),a===0?'#9db1c1':'#e3eaee');
    ctx.fillText(String(a),pad-7,y(a)+4);
  }
  const steps=w<450?4:6;
  for(let i=0;i<=steps;i++){
    const t=times[view]+(times[last]-times[view])*i/steps;
    ctx.textAlign=i===steps?'right':'center';
    ctx.fillText(t.toFixed(2)+(i===steps?' s':''),x(t)+(i===steps?tail:0),bottom+17);
  }
  ctx.save();ctx.beginPath();ctx.rect(pad,top-3,w-pad-tail,bottom-top+6);ctx.clip();
  if(d.t.at(-1)<times[last]-1e-7){
    ctx.fillStyle='#eef2f5';ctx.fillRect(x(d.t.at(-1)),top,w,bottom-top);
  }
  for(const [a,b] of d.intervals){
    ctx.fillStyle='rgba(76,200,149,.23)';ctx.fillRect(x(a),top,Math.max(x(b)-x(a),1),bottom-top);
  }
  if(depth)line(pad,y(limit),w-tail,y(limit),'#586a77',1,[4,4]);
  if(d.open!=null)line(x(d.open),top,x(d.open),bottom,'#74678e',1.7,[2,3]);
  if(d.free!=null)line(x(d.free),top,x(d.free),bottom,'#3668a8',1.7,[6,3]);
  const series=depth?[[d['left'+metric],'#00796b'],[d['right'+metric],'#bd5107']]:[[d.bonds,'#255eaf'],[d.pairs,'#7541b8']];
  series.forEach(([values,color],j)=>{
    ctx.beginPath();
    values.forEach((v,i)=>{
      if(!depth&&i)ctx.lineTo(x(d.t[i]),y(values[i-1]));
      ctx.lineTo(x(d.t[i]),y(v));
    });
    ctx.setLineDash(!depth&&j?[5,3]:[]);ctx.strokeStyle=color;ctx.lineWidth=depth?2:2.2;ctx.stroke();
  });
  for(const [i,k] of d.events){
    const xx=x(d.t[i]);ctx.fillStyle='#c33945';
    ctx.fillRect(xx-1,top-2,k==='hit'?3:Math.max(3,x(d.t[i+1])-xx),7);
  }
  ctx.restore();
}
function update(d){
  const id=d.id,i=d.index.get(at),present=i!=null;
  const stamp=present?`帧 ${i}　${esc(d.labels[d.phase[i]])}`:'该时刻无采样帧';
  const state=present?badge(d.both[i]?'双掌完全穿出':'双掌未同时完全穿出',d.both[i]?'good':'muted')+
    ' '+badge(d.free!=null&&d.t[i]>=d.free?'持续脱离':d.clear[i]?'本帧指垫分离':'指垫在接触范围','muted'):'';
  $(id+'state').innerHTML=`<b>${stamp}</b><span>${state}</span>`;
  $(id+'paws').innerHTML=['left','right'].map((s,n)=>{
    const value=present?d[s+metric][i].toFixed(2):'—';
    const info=present?`外侧 ${d[s+'Points'][i]}/${d[s+'Total']} · ${d[s+'Pinch'][i]?'带载夹掌':'未检出带载夹掌'}`:'无数据';
    return `<div class="metric"><div class="line"><b class="${s}">${n?'右':'左'}掌 · ${metric==='Min'?'最小':'平均'}</b>
    ${present?badge(d[s+'Out'][i]?'完全穿出':'未完全穿出',d[s+'Out'][i]?'good':'muted'):''}</div>
    <span class="num ${s}">${value}</span> <small>mm</small>
    <div class="key">${info}</div></div>`;
  }).join('');
  $(id+'velcro').innerHTML=`<b>魔术贴</b><div class="row"><b class="bonds">━ 激活 ${present?d.bonds[i]:'—'}/${d.total}</b>　<b class="pairs">┄ 对应合格 ${present?d.pairs[i]:'—'}/${d.total}</b></div>`;
  $(id+'event').innerHTML=d.events.filter(([f])=>f===i).map(([,k,s])=>badge(eventNames[k]+' · '+s,'bad')).join(' ');
  $(id).querySelectorAll('.cursor').forEach(el=>el.style.left=pos(times[at],el.parentNode.clientWidth)+'px');
}
function show(index){
  at=Math.max(0,Math.min(last,index));
  if(at<view){setView(0);return}
  $('seek').value=at;$('frame').value=at;$('time').textContent=sec(times[at]);
  $('prev').disabled=!at;$('next').disabled=at===last;
  runs.forEach(update);
}
function paint(){
  const bounds=scale();
  $('limit').textContent=bounds.limit+' mm';
  for(const d of runs){draw(d,true,bounds);draw(d,false,bounds);update(d)}
}
function setView(start){
  view=start;
  $('seek').min=view;$('seek').max=last;$('frame').max=last;
  $('start').textContent=sec(times[view]);$('end').textContent=sec(times[last]);
  for(const [id,active] of Object.entries({all:!view,pull:!!view,min:metric==='Min',mean:metric==='Mean'})){
    $(id).setAttribute('aria-pressed',String(active));
  }
  show(Math.max(at,view));paint();
}
function stop(){cancelAnimationFrame(timer);timer=null;$('play').textContent='播放'}
function step(i){stop();show(i)}
$('play').onclick=()=>{
  if(timer!=null){stop();return}
  if(at===last)show(view);
  $('play').textContent='暂停';
  const start=performance.now(),t=times[at],speed=Number($('speed').value);
  function tick(now){
    const n=locate(t+(now-start)*speed/1000);
    if(n!==at)show(n);
    if(at===last)stop();else timer=requestAnimationFrame(tick);
  }
  timer=requestAnimationFrame(tick);
};
$('speed').onchange=()=>{if(timer!=null){stop();$('play').click()}};
$('seek').oninput=e=>step(+e.target.value);
$('frame').onchange=e=>step(Math.round(+e.target.value));
$('prev').onclick=()=>step(at-1);$('next').onclick=()=>step(at+1);
$('all').onclick=()=>{stop();setView(0)};
$('pull').onclick=()=>{stop();setView(focus)};
$('min').onclick=()=>{metric='Min';setView(view)};
$('mean').onclick=()=>{metric='Mean';setView(view)};
document.addEventListener('click',e=>{
  const t=e.target.dataset.time;
  if(t!=null){step(locate(+t));$('time').scrollIntoView({block:'center',behavior:'smooth'})}
});
document.addEventListener('keydown',e=>{
  if(['INPUT','SELECT'].includes(e.target.tagName))return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(at+(e.key==='ArrowRight'?1:-1))}
});
document.querySelectorAll('canvas').forEach(c=>{
  function scrub(e){
    const r=c.getBoundingClientRect();
    const f=Math.max(0,Math.min(1,(e.clientX-r.left-pad)/(r.width-pad-tail)));
    step(locate(times[view]+f*(times[last]-times[view])));
  }
  c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);scrub(e)};
  c.onpointermove=e=>{if(c.hasPointerCapture(e.pointerId))scrub(e)};
});
window.addEventListener('resize',paint);
setView(focus);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
