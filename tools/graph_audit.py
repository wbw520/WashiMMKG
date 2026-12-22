"""Human audit of WashiMMKG: a self-contained annotation page, and scoring of its results.

The graph was built with LLM assistance, so its quality has to be measured by people
against the sources, not by another model. Four samples, drawn with a fixed seed:

  triples   100 random triples, judged against the document they were extracted from
  aliases    50 random entities that carry aliases: does every alias name the same thing?
  pairs      50 pairs of distinct entities with near-identical names: should they have
             been merged? (targets missed merges, which random sampling would rarely hit)
  images     50 random images: does the picture show the entity it is attached to, and
             is its caption right?

    python tools/graph_audit.py make  --out-dir ../../outputs/graph_audit
    python tools/graph_audit.py score results_A.json [results_B.json]

`make` writes audit.html (one file: open it in a browser, no network needed) and a
sources/ folder holding compressed copies of the PDFs the sampled triples cite. Labels are
kept in the browser as the annotator works; "导出结果" saves a JSON file, which `score`
reads. With two result files `score` also reports agreement (Cohen's kappa).
"""
from __future__ import annotations

import argparse
import base64
import difflib
import glob
import io
import json
import math
import pathlib
import random
import re
import unicodedata

BASE = pathlib.Path(__file__).resolve().parents[1]
SEED = 20260924
VERSION = "washimmkg-audit-v1"
N = lambda s: unicodedata.normalize("NFC", s)

LABELS = {
    "triples": ["correct", "partially correct", "incorrect", "cannot verify"],
    "aliases": ["all aliases correct", "contains a wrong alias"],
    "pairs": ["same thing (should be merged)", "different things"],
    "images": ["shows the entity", "related, not the entity", "unrelated"],
    "captions": ["accurate", "partly accurate", "inaccurate"],
}
LABELS_ZH = {
    "correct": "正确", "partially correct": "部分正确", "incorrect": "错误", "cannot verify": "无法核实",
    "all aliases correct": "别名全部正确", "contains a wrong alias": "含有错误别名",
    "same thing (should be merged)": "是同一事物（应合并）", "different things": "不同事物",
    "shows the entity": "表现了该实体", "related, not the entity": "相关但不是该实体", "unrelated": "无关",
    "accurate": "准确", "partly accurate": "部分准确", "inaccurate": "不准确",
}


# ------------------------------------------------------------------ data
def load_graph():
    g = json.loads((BASE / "output" / "graph.v2.json").read_text())
    return g["entities"], g["triples"]


def md_sources():
    out = {}
    for p in glob.glob(str(BASE / "raw" / "*.md")):
        text = pathlib.Path(p).read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"https?://[^\s)\"'<>]+", text[:800])
        out[N(pathlib.Path(p).name)] = (text, m.group(0).rstrip(".,;") if m else "")
    return out


def excerpt(text: str, names: list[str], limit: int = 480) -> str:
    """Lines of the source note that mention the head or the tail (or an alias)."""
    keys = [n.lower() for n in names if n and len(n) > 2]
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    both = [l for l in lines if sum(k in l.lower() for k in keys) >= 2]
    one = [l for l in lines if any(k in l.lower() for k in keys)]
    s = " … ".join((both or one)[:3])
    return s[:limit] + ("…" if len(s) > limit else "")


def find_file(rel: str) -> str | None:
    """Image paths may use a different Unicode normal form from the files on disk."""
    p = BASE / rel
    if p.exists():
        return str(p)
    name = N(p.name)
    for q in glob.glob(str(p.parent.parent / "*" / "*")):
        if N(q).endswith(N(str(pathlib.Path(rel).relative_to("output/extracted_images")))) or \
           (N(pathlib.Path(q).name) == name and N(pathlib.Path(q).parent.name) == N(p.parent.name)):
            return q
    return None


def thumb_b64(path: str, box=(420, 320)) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB"); im.thumbnail(box)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def sample():
    E, T = load_graph()
    md = md_sources()
    rng = random.Random(SEED)
    names_of = lambda e: [e] + list((E.get(e) or {}).get("aliases") or [])
    desc = lambda e: ((E.get(e) or {}).get("attributes", {}).get("text") or [""])[0]
    items = {"triples": [], "aliases": [], "pairs": [], "images": []}
    pdfs = set()

    for k, i in enumerate(rng.sample(range(len(T)), 100), 1):
        t = T[i]; srcs = [N(s) for s in t["sources"]]
        url, ex, pdf = "", "", ""
        for s in srcs:
            if s in md:
                text, url = md[s]; ex = excerpt(text, names_of(t["h"]) + names_of(t["u"])); break
        for s in srcs:
            if s.lower().endswith(".pdf"):
                pdf = s; pdfs.add(s); break
        items["triples"].append({"id": f"T{k:03d}", "head": t["h"], "rel": t["r"].replace("_", " "),
                                 "tail": t["u"], "sources": srcs, "url": url, "excerpt": ex, "pdf": pdf,
                                 "head_desc": desc(t["h"])[:260], "tail_desc": desc(t["u"])[:260]})

    with_alias = sorted(n for n, e in E.items() if e.get("aliases"))
    for k, n in enumerate(rng.sample(with_alias, 50), 1):
        e = E[n]
        items["aliases"].append({"id": f"A{k:03d}", "entity": n, "type": e.get("type", ""),
                                 "aliases": e["aliases"], "desc": desc(n)[:320]})

    def key(s):
        return re.sub(r"[\s\-_'’.()]+", "", unicodedata.normalize("NFKC", s).lower())
    groups = {}
    for n in sorted(E):
        groups.setdefault(key(n)[:2], []).append(n)
    cand = []
    for g in groups.values():
        for a_i, a in enumerate(g):
            for b in g[a_i + 1:]:
                r = difflib.SequenceMatcher(None, key(a), key(b)).ratio()
                if r >= 0.85:
                    cand.append((r, a, b))
    cand.sort(reverse=True)
    for k, (r, a, b) in enumerate(rng.sample(cand[:300], min(50, len(cand))), 1):
        items["pairs"].append({"id": f"P{k:03d}", "a": a, "b": b, "sim": round(r, 2),
                               "desc_a": desc(a)[:260], "desc_b": desc(b)[:260],
                               "type_a": E[a].get("type", ""), "type_b": E[b].get("type", "")})

    imgs = [(n, i) for n, e in E.items() for i in e.get("attributes", {}).get("img", [])]
    for k, (n, im) in enumerate(rng.sample(imgs, 50), 1):
        f = find_file(im["path"])
        items["images"].append({"id": f"I{k:03d}", "entity": n, "caption": im.get("caption", ""),
                                "source": im.get("source", ""), "desc": desc(n)[:260],
                                "img": thumb_b64(f) if f else ""})
    return items, sorted(pdfs), len(cand)


# ------------------------------------------------------------------ make
def compress_pdf(src: str, dst: pathlib.Path, dpi: int = 130) -> None:
    """Page images only: small enough to send, sharp enough to read the newsletter text."""
    import pymupdf
    s = pymupdf.open(src); d = pymupdf.open()
    for pg in s:
        pix = pg.get_pixmap(dpi=dpi)
        img = pix.tobytes("jpeg", jpg_quality=70)
        page = d.new_page(width=pg.rect.width, height=pg.rect.height)
        page.insert_image(page.rect, stream=img)
    d.save(dst, deflate=True, garbage=3)


def make(out_dir: pathlib.Path) -> None:
    items, pdfs, n_cand = sample()
    out_dir.mkdir(parents=True, exist_ok=True)
    srcdir = out_dir / "sources"; srcdir.mkdir(exist_ok=True)
    files = {N(pathlib.Path(p).name): p for p in glob.glob(str(BASE / "raw" / "*.pdf"))}
    for name in pdfs:
        if name in files and not (srcdir / name).exists():
            compress_pdf(files[name], srcdir / name)
    payload = {"version": VERSION, "seed": SEED, "labels": LABELS, "labels_zh": LABELS_ZH,
               "items": items}
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    (out_dir / "audit.html").write_text(html, encoding="utf-8")
    size = sum(p.stat().st_size for p in srcdir.iterdir()) / 1e6
    print(f"wrote {out_dir/'audit.html'} ({(out_dir/'audit.html').stat().st_size/1e6:.1f} MB) "
          f"and {len(pdfs)} source PDFs ({size:.1f} MB); pair candidates: {n_cand}")


# ------------------------------------------------------------------ score
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def kappa(a: list, b: list, labels: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(paths: list[str]) -> None:
    runs = [json.loads(pathlib.Path(p).read_text()) for p in paths]
    for r in runs:
        assert r.get("version") == VERSION, f"{r.get('annotator')}: result file is from another audit"
    first = runs[0]
    rows = []
    for task, field, labels in [("triples", "label", LABELS["triples"]), ("aliases", "label", LABELS["aliases"]),
                                ("pairs", "label", LABELS["pairs"]), ("images", "label", LABELS["images"]),
                                ("images", "caption", LABELS["captions"])]:
        name = "captions" if field == "caption" else task
        vals = [v.get(field) for v in first["answers"].get(task, {}).values()]
        done = [v for v in vals if v in labels]
        print(f"\n{name} ({first.get('annotator')}): {len(done)} labelled")
        for lab in labels:
            k = done.count(lab); p, lo, hi = wilson(k, len(done))
            print(f"  {lab:32s} {k:4d}  {p:6.1%}  (95% CI {lo:.1%}–{hi:.1%})")
            rows.append((name, lab, k, len(done), p, lo, hi))
        if len(runs) > 1:
            A, B = first["answers"].get(task, {}), runs[1]["answers"].get(task, {})
            both = [i for i in A if A[i].get(field) in labels and B.get(i, {}).get(field) in labels]
            k = kappa([A[i][field] for i in both], [B[i][field] for i in both], labels)
            agree = sum(A[i][field] == B[i][field] for i in both) / max(len(both), 1)
            print(f"  agreement with {runs[1].get('annotator')}: {agree:.1%} on {len(both)} items, kappa {k:.2f}")
    print("\nLaTeX rows:")
    for name, lab, k, n, p, lo, hi in rows:
        print(f"{name} & {lab} & {k}/{n} & {p*100:.0f}\\% [{lo*100:.0f}, {hi*100:.0f}] \\\\")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--out-dir", required=True)
    s = sub.add_parser("score"); s.add_argument("results", nargs="+")
    a = ap.parse_args()
    if a.cmd == "make":
        make(pathlib.Path(a.out_dir).resolve())
    else:
        score(a.results)


TEMPLATE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WashiMMKG 图谱质量审计</title>
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e0d8;--acc:#0f4d92;--ok:#2e7d32;--warn:#b26a00;--bad:#b64342;--pick:#e8f0fb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,"Segoe UI","Hiragino Sans","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 20px;display:flex;flex-wrap:wrap;gap:12px;align-items:center}
header h1{font-size:17px;margin:0 12px 0 0}
header input{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;width:160px}
.bar{flex:1;min-width:160px;height:8px;background:var(--line);border-radius:4px;overflow:hidden}
.bar>i{display:block;height:100%;background:var(--acc);width:0}
button{font:inherit;cursor:pointer;border:1px solid var(--line);background:var(--card);border-radius:6px;padding:6px 12px}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
nav{display:flex;gap:4px;padding:10px 20px 0;flex-wrap:wrap}
nav button{border-radius:6px 6px 0 0;border-bottom:none}
nav button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
main{padding:0 20px 40px;display:grid;grid-template-columns:200px 1fr;gap:16px}
@media (max-width:760px){main{grid-template-columns:1fr}.side{display:none}}
.side{background:var(--card);border:1px solid var(--line);border-radius:0 8px 8px 8px;padding:10px;max-height:calc(100vh - 150px);overflow:auto;position:sticky;top:110px}
.side a{display:inline-block;width:52px;margin:2px;padding:3px 0;text-align:center;border-radius:5px;font-size:12px;color:var(--ink);text-decoration:none;border:1px solid var(--line)}
.side a.done{background:#dcefdc;border-color:#b9ddb9}
.side a.cur{outline:2px solid var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:18px 20px;margin-top:10px}
.id{color:var(--mute);font-size:13px}
.triple{font-size:19px;margin:8px 0 14px}
.triple b{background:#f1efe8;padding:2px 8px;border-radius:5px}
.triple .rel{color:var(--acc);font-style:italic;margin:0 8px}
.kv{display:grid;grid-template-columns:110px 1fr;gap:6px 12px;font-size:14px;margin:8px 0}
.kv dt{color:var(--mute)}
.kv dd{margin:0;word-break:break-word}
.ex{background:#faf8f2;border-left:3px solid #d9c9a3;padding:8px 12px;font-size:14px;margin:10px 0}
.chips span{display:inline-block;background:#f1efe8;border-radius:5px;padding:2px 8px;margin:2px 4px 2px 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media (max-width:760px){.pair{grid-template-columns:1fr}}
.pair>div{background:#faf8f2;border-radius:6px;padding:10px 12px}
.img{max-width:100%;max-height:340px;border-radius:6px;border:1px solid var(--line)}
.q{margin-top:16px;font-weight:600}
.opts{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.opts button{padding:8px 14px}
.opts button.sel{background:var(--pick);border-color:var(--acc);color:var(--acc);font-weight:600}
.opts kbd{font:12px monospace;color:var(--mute);margin-right:6px}
textarea{width:100%;font:inherit;margin-top:12px;padding:8px;border:1px solid var(--line);border-radius:6px;min-height:56px}
.nav2{display:flex;justify-content:space-between;margin-top:14px}
.help{background:var(--card);border:1px solid var(--line);border-radius:0 8px 8px 8px;padding:18px 22px;grid-column:1/-1}
.help li{margin:4px 0}
table{border-collapse:collapse;margin:8px 0 18px}
td,th{border:1px solid var(--line);padding:5px 10px;text-align:left}
.muted{color:var(--mute);font-size:13px}
.toast{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);background:#1d1d1b;color:#fff;padding:8px 14px;border-radius:6px;opacity:0;transition:.3s}
.toast.on{opacity:.92}
</style>
</head>
<body>
<header>
  <h1>WashiMMKG 图谱质量审计</h1>
  <label>评审人 <input id="who" placeholder="请输入姓名"></label>
  <div class="bar" title="总进度"><i id="prog"></i></div>
  <span id="progtxt" class="muted"></span>
  <button id="exp" class="primary">导出结果</button>
  <button id="imp">导入结果</button>
  <input id="impfile" type="file" accept=".json" hidden>
</header>
<nav id="tabs"></nav>
<main id="main"></main>
<div class="toast" id="toast"></div>
<script type="application/json" id="data">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const KEY = D.version;
const TASKS = [
  {k:'help', name:'说明'},
  {k:'triples', name:'三元组'},
  {k:'aliases', name:'别名'},
  {k:'pairs', name:'相似实体'},
  {k:'images', name:'图片'},
  {k:'summary', name:'汇总'},
];
let S = load();
let tab = S.tab || 'help', idx = S.idx || {};

function load(){ try { return JSON.parse(localStorage.getItem(KEY)) || {answers:{}}; } catch(e){ return {answers:{}}; } }
function save(){ S.tab = tab; S.idx = idx; S.who = who.value; try { localStorage.setItem(KEY, JSON.stringify(S)); } catch(e){} }
const who = document.getElementById('who'); who.value = S.who || '';
who.oninput = save;
function ans(task,id){ S.answers[task] = S.answers[task] || {}; return S.answers[task][id] = S.answers[task][id] || {}; }
function isDone(task,id){ const a=(S.answers[task]||{})[id]; if(!a) return false; return task==='images' ? !!(a.label && a.caption) : !!a.label; }
function esc(s){ return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function toast(t){ const e=document.getElementById('toast'); e.textContent=t; e.classList.add('on'); setTimeout(()=>e.classList.remove('on'),1600); }

function progress(){
  let n=0, d=0;
  for (const t of ['triples','aliases','pairs','images']) for (const it of D.items[t]) { n++; if (isDone(t,it.id)) d++; }
  document.getElementById('prog').style.width = (100*d/n)+'%';
  document.getElementById('progtxt').textContent = `${d} / ${n}`;
}

function tabs(){
  const nav = document.getElementById('tabs'); nav.innerHTML='';
  for (const t of TASKS){
    const b=document.createElement('button'); b.className = t.k===tab?'on':'';
    let extra='';
    if (D.items[t.k]) { const done=D.items[t.k].filter(it=>isDone(t.k,it.id)).length; extra=` ${done}/${D.items[t.k].length}`; }
    b.textContent = t.name + extra; b.onclick=()=>{ tab=t.k; save(); render(); }; nav.appendChild(b);
  }
}

function optButtons(task, field, labels, it){
  const cur = ans(task,it.id)[field];
  return `<div class="opts" data-field="${field}">` + labels.map((l,i)=>
    `<button class="${cur===l?'sel':''}" data-v="${esc(l)}"><kbd>${field==='caption'?String.fromCharCode(97+i):i+1}</kbd>${esc(D.labels_zh[l]||l)}</button>`).join('') + `</div>`;
}

function body(task, it){
  if (task==='triples'){
    const src = it.sources.map(s => s.toLowerCase().endsWith('.pdf') ? `<a href="sources/${encodeURIComponent(s)}" target="_blank">${esc(s)}</a>` : esc(s)).join('；');
    return `<div class="triple"><b>${esc(it.head)}</b><span class="rel">${esc(it.rel)}</span><b>${esc(it.tail)}</b></div>
      <dl class="kv"><dt>出处</dt><dd>${src}</dd>
      ${it.url?`<dt>原网页</dt><dd><a href="${esc(it.url)}" target="_blank">${esc(it.url)}</a></dd>`:''}
      <dt>${esc(it.head)}</dt><dd class="muted">${esc(it.head_desc)}</dd>
      <dt>${esc(it.tail)}</dt><dd class="muted">${esc(it.tail_desc)}</dd></dl>
      ${it.excerpt?`<div class="ex"><div class="muted">出处笔记中的相关句子（仅供参考，以原网页为准）</div>${esc(it.excerpt)}</div>`:''}
      ${it.pdf?`<div class="ex">出处为 PDF：请点击上面的文件名打开，在文中查找这条事实。</div>`:''}
      <div class="q">这条三元组是否被出处支持？</div>${optButtons(task,'label',D.labels.triples,it)}`;
  }
  if (task==='aliases'){
    return `<div class="triple"><b>${esc(it.entity)}</b> <span class="muted">${esc(it.type)}</span></div>
      <dl class="kv"><dt>别名</dt><dd class="chips">${it.aliases.map(a=>`<span>${esc(a)}</span>`).join('')}</dd>
      <dt>描述</dt><dd class="muted">${esc(it.desc)}</dd></dl>
      <div class="q">这些别名是否都指同一个事物？</div>${optButtons(task,'label',D.labels.aliases,it)}
      <input class="wrong" placeholder="如有错误别名，写在这里" style="margin-top:10px;width:100%;padding:7px;border:1px solid var(--line);border-radius:6px" value="${esc(ans(task,it.id).wrong||'')}">`;
  }
  if (task==='pairs'){
    return `<div class="pair"><div><div class="triple"><b>${esc(it.a)}</b></div><div class="muted">${esc(it.type_a)}</div><p>${esc(it.desc_a)}</p></div>
      <div><div class="triple"><b>${esc(it.b)}</b></div><div class="muted">${esc(it.type_b)}</div><p>${esc(it.desc_b)}</p></div></div>
      <div class="q">这两个实体其实是不是同一个事物？</div>${optButtons(task,'label',D.labels.pairs,it)}`;
  }
  if (task==='images'){
    return `${it.img?`<img class="img" src="${it.img}" alt="">`:'<p class="muted">（图片缺失）</p>'}
      <dl class="kv"><dt>挂接实体</dt><dd><b>${esc(it.entity)}</b> <span class="muted">${esc(it.desc)}</span></dd>
      <dt>图注</dt><dd>${esc(it.caption)}</dd><dt>来源</dt><dd class="muted">${esc(it.source)}</dd></dl>
      <div class="q">图片是否表现了所挂接的实体？（按 1–3）</div>${optButtons(task,'label',D.labels.images,it)}
      <div class="q">图注是否准确？（按 a–c）</div>${optButtons(task,'caption',D.labels.captions,it)}`;
  }
}

function renderTask(task){
  const list = D.items[task]; let i = Math.min(idx[task]||0, list.length-1); const it = list[i];
  const side = `<div class="side">${list.map((x,j)=>`<a href="#" data-j="${j}" class="${isDone(task,x.id)?'done':''} ${j===i?'cur':''}">${x.id}</a>`).join('')}</div>`;
  const card = `<div><div class="card"><div class="id">${it.id} · 第 ${i+1} / ${list.length} 条</div>${body(task,it)}
      <textarea placeholder="备注（可选）">${esc(ans(task,it.id).note||'')}</textarea>
      <div class="nav2"><button id="prev">← 上一条</button><button id="next" class="primary">下一条 →</button></div></div>
      <p class="muted">快捷键：数字键选择标签，图片的图注用 a/b/c；← → 翻页。每次选择都会自动保存在本浏览器中。</p></div>`;
  document.getElementById('main').innerHTML = side + card;
  document.querySelectorAll('.side a').forEach(a=>a.onclick=e=>{e.preventDefault(); idx[task]=+a.dataset.j; save(); render();});
  document.querySelectorAll('.opts').forEach(g=>g.querySelectorAll('button').forEach(b=>b.onclick=()=>{ ans(task,it.id)[g.dataset.field]=b.dataset.v; save(); render(); }));
  document.querySelector('textarea').oninput=e=>{ ans(task,it.id).note=e.target.value; save(); };
  const w=document.querySelector('.wrong'); if(w) w.oninput=e=>{ ans(task,it.id).wrong=e.target.value; save(); };
  document.getElementById('prev').onclick=()=>{ idx[task]=Math.max(0,i-1); save(); render(); };
  document.getElementById('next').onclick=()=>{ idx[task]=Math.min(list.length-1,i+1); save(); render(); };
}

function renderHelp(){
  document.getElementById('main').innerHTML = `<div class="help">
  <h2>说明</h2>
  <p>WashiMMKG 图谱是在大模型辅助下构建的。这次审计请您对照原始资料，衡量它的质量。</p>
  <ol>
   <li><b>三元组（100 条）</b>：判断每条事实是否被出处支持。
     <br>正确 = 出处明确支持；部分正确 = 大体对，但关系或某一端不准确；错误 = 出处不支持或说反了；无法核实 = 找不到出处或看不懂。
     <br>出处是网页笔记的，页面给出了原网页链接和笔记里的相关句子，判断以原网页为准。出处是 PDF 的（多为《和紙だより》），点文件名打开，在文中查找。</li>
   <li><b>别名（50 个实体）</b>：该实体的所有别名是否都指同一个事物。如有错误别名，请写出来。</li>
   <li><b>相似实体（50 对）</b>：两个名字很像、但在图谱里是两个实体。它们其实是不是同一个事物（本应合并）？</li>
   <li><b>图片（50 张）</b>：图片是否表现了所挂接的实体，以及图注是否准确。</li>
  </ol>
  <p>每次点选都会自动保存在本浏览器里，关掉再打开可以接着做（请用同一台电脑、同一个浏览器）。全部做完后，点右上角<b>“导出结果”</b>，把下载的 JSON 文件发回即可。换电脑时，先在旧电脑导出，再在新电脑点“导入结果”。</p>
  <p class="muted">审计版本 ${D.version} · 抽样种子 ${D.seed}</p></div>`;
}

function renderSummary(){
  let h = '<div class="help"><h2>汇总</h2>';
  const parts = [['triples','label','三元组'],['aliases','label','别名'],['pairs','label','相似实体'],['images','label','图片与实体'],['images','caption','图注']];
  for (const [t,f,nm] of parts){
    const labels = f==='caption' ? D.labels.captions : D.labels[t];
    const vals = D.items[t].map(it => (S.answers[t]||{})[it.id]?.[f]).filter(Boolean);
    h += `<h3>${nm}（已标 ${vals.length} / ${D.items[t].length}）</h3><table><tr><th>标签</th><th>数量</th><th>比例</th></tr>`;
    for (const l of labels){ const k = vals.filter(v=>v===l).length; h += `<tr><td>${esc(D.labels_zh[l]||l)}</td><td>${k}</td><td>${vals.length?(100*k/vals.length).toFixed(1)+'%':'–'}</td></tr>`; }
    h += '</table>';
  }
  document.getElementById('main').innerHTML = h + '</div>';
}

function render(){ tabs(); progress(); if (tab==='help') renderHelp(); else if (tab==='summary') renderSummary(); else renderTask(tab); window.scrollTo(0,0); }

document.addEventListener('keydown', e => {
  if (!D.items[tab] || /INPUT|TEXTAREA/.test(document.activeElement.tagName)) return;
  const it = D.items[tab][Math.min(idx[tab]||0, D.items[tab].length-1)];
  const labels = D.labels[tab];
  if (/^[1-9]$/.test(e.key) && +e.key <= labels.length){ ans(tab,it.id).label = labels[+e.key-1]; save(); render(); }
  else if (tab==='images' && /^[a-c]$/.test(e.key)){ ans(tab,it.id).caption = D.labels.captions[e.key.charCodeAt(0)-97]; save(); render(); }
  else if (e.key==='ArrowRight'){ idx[tab]=Math.min(D.items[tab].length-1,(idx[tab]||0)+1); save(); render(); }
  else if (e.key==='ArrowLeft'){ idx[tab]=Math.max(0,(idx[tab]||0)-1); save(); render(); }
});

document.getElementById('exp').onclick = () => {
  if (!who.value.trim()){ toast('请先填写评审人姓名'); who.focus(); return; }
  const out = {version:D.version, seed:D.seed, annotator:who.value.trim(), answers:S.answers};
  const blob = new Blob([JSON.stringify(out,null,1)], {type:'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = `washimmkg_audit_${who.value.trim().replace(/\s+/g,'_')}.json`; a.click();
  toast('已导出');
};
document.getElementById('imp').onclick = () => document.getElementById('impfile').click();
document.getElementById('impfile').onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  f.text().then(t => { const r = JSON.parse(t); if (r.version!==D.version){ toast('这个文件不属于本次审计'); return; }
    S.answers = r.answers || {}; who.value = r.annotator || who.value; save(); render(); toast('已导入'); });
};
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
