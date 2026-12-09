"""Live progress page for the Qwen4-35B trellis45 run (docs/qwen4moe-trellis425.md section 6).

    D:\\venvs\\r4dx-rocm10\\Scripts\\python.exe tools\\qwen4moe\\progress35.py      -> http://127.0.0.1:8735

Reads only the run's files under --root (default E:\\models\\r4dx\\q4abl): the capture / merge / oracle-queue logs, the
queue's .done markers, then the allocation, the converted container and the gate reports. Stdlib only, read-only.
"""
import argparse
import ast
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LAYERS = 40
KS = (4, 5)
CHUNKS = 8  # 256 experts / 32 per oracle chunk
POST = {"alloc": 300, "convert": 1500, "gate": 2700}  # estimated seconds of the steps after the oracle

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=Path(r"E:\models\r4dx\q4abl"))
ap.add_argument("--container", type=Path, default=Path(r"E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx"))
ap.add_argument("--port", type=int, default=8735)
args = ap.parse_args()
R = args.root


def lines(p: Path):
    try:
        return p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def age(p: Path):
    try:
        return time.time() - p.stat().st_mtime
    except OSError:
        return None


def capture():
    ranks = []
    for r in (0, 1):
        log = R / f"cap.r{r}.log"
        secs, last = [], -1
        for ln in lines(log):
            m = re.match(rf"\[cap35 r{r}\] layer\s+(\d+) \S+\s+([\d.]+)s", ln)
            if m:
                last, s = int(m.group(1)), float(m.group(2))
                secs.append(s)
        done = last + 1
        recent = secs[-6:] or [55.0]
        avg = sum(recent) / len(recent)
        err = [l for l in lines(R / f"cap.r{r}.err") if "Error" in l or "Traceback" in l]
        ranks.append({"rank": r, "gpu": r, "done": done, "total": LAYERS, "avg_s": round(avg, 1),
                      "eta_s": max(0, LAYERS - done) * avg, "idle_s": age(log), "error": err[-1] if err else None})
    return ranks


def merge():
    done, last = 0, None
    for ln in lines(R / "merge.log"):
        if ln.startswith("[merge35] {"):
            try:
                last = ast.literal_eval(ln[len("[merge35] "):])
                done = max(done, int(last["layer"]) + 1)
            except (ValueError, SyntaxError, KeyError):
                pass
    if (R / "cap" / "hessian" / "hessian.json").exists():
        done = max(done, LAYERS)
    return {"done": done, "total": LAYERS, "last": last, "idle_s": age(R / "merge.log")}


def oracle():
    q = R / "queue"
    jobs, durations = [], []
    for g in (0, 1):
        for ln in lines(R / f"oq.gpu{g}.log"):
            m = re.match(r"\[oq gpu\d\] L\d+ K\d done in (\d+)s", ln)
            if m:
                durations.append(int(m.group(1)))
    workers = {}
    for g in (0, 1):
        for ln in lines(R / f"oq.gpu{g}.log"):
            m = re.match(r"\[oq gpu\d\] (L\d+) (K\d) start", ln)
            if m:
                workers[f"{m.group(1)}.{m.group(2)}"] = g
    avg_job = (sum(durations[-8:]) / len(durations[-8:])) if durations else 390.0
    units_left, running, failed = 0.0, [], []
    n_done = 0
    for L in range(LAYERS):
        for K in KS:
            name = f"L{L:02d}.K{K}"
            if (q / f"{name}.done").exists():
                n_done += 1
                jobs.append({"job": name, "state": "done", "frac": 1.0})
                continue
            log = q / f"{name}.log"
            chunks = sum(1 for ln in lines(log) if " chunk e" in ln and " done in " in ln)
            if (q / f"{name}.lock").exists() or (log.exists() and chunks < CHUNKS):
                frac = min(chunks / CHUNKS, 0.99)
                state = "running" if (q / f"{name}.lock").exists() else "partial"
                bad = [ln for ln in lines(log) if "Traceback" in ln or "Error" in ln]
                if bad and state != "running":
                    state = "failed"
                    failed.append(name)
                jobs.append({"job": name, "state": state, "frac": frac, "gpu": workers.get(name)})
                if state == "running":
                    running.append({"job": name, "gpu": workers.get(name), "chunks": chunks, "idle_s": age(log)})
                units_left += 1 - frac
            else:
                jobs.append({"job": name, "state": "pending", "frac": 0.0})
                units_left += 1
    return {"done": n_done, "total": LAYERS * len(KS), "jobs": jobs, "running": running, "failed": failed,
            "avg_job_s": round(avg_job), "eta_s": units_left * avg_job / 2}


def later():
    mix = R / "mix45"
    alloc = None
    if (mix / "allocation.json").exists():
        try:
            a = json.loads((mix / "allocation.json").read_text(encoding="utf-8"))
            alloc = {k: a[k] for k in ("avg_k", "avg_bits", "k5_fraction") if k in a} or {"done": True}
        except (OSError, ValueError):
            alloc = {"done": True}
    c = args.container
    conv = None
    if c.exists():
        conv = {"gib": round(c.stat().st_size / 2**30, 2), "idle_s": age(c)}
    gate = {}
    gdir = R / "gate"
    if gdir.exists():
        for rep in sorted(gdir.glob("*/kl_*.json")):
            if not rep.parent.name.startswith(args.container.stem):
                continue  # baselines (e.g. the all-MXFP8 floor) are not this run's gate
            try:
                d = json.loads(rep.read_text(encoding="utf-8"))
                o = d.get("overall") or {}
                kl, t1 = o.get("mean_kl"), o.get("top1_agreement_pct")
                gate[f"{rep.parent.name}/{rep.stem}"] = {
                    "kl": None if kl is None else round(kl, 5), "top1": None if t1 is None else round(t1, 2)}
            except (OSError, ValueError):
                gate[f"{rep.parent.name}/{rep.stem}"] = {}
    return {"alloc": alloc, "convert": conv, "gate": gate}


def status():
    cap, mer, orc, lat = capture(), merge(), oracle(), later()
    eta = orc["eta_s"]
    if lat["alloc"] is None:
        eta += POST["alloc"]
    if lat["convert"] is None:
        eta += POST["convert"]
    if not lat["gate"]:
        eta += POST["gate"]
    ref32 = [l for l in lines(R / "ref-fp32.log") if l.startswith("[stream35]")]
    return {"now": time.time(), "capture": cap, "merge": mer, "oracle": orc, "later": lat, "eta_total_s": eta,
            "pipeline": lines(R / "pipeline35.log")[-10:], "ref32": ref32[-1] if ref32 else None}


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Qwen4-35B trellis45 progress</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e3e3e0;--done:#2f7d4f;--run:#2563eb;--pend:#e3e3e0;--bad:#c2410c}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--card:#1c1c1f;--ink:#ececee;--mute:#9a9aa2;--line:#2c2c31;--done:#4ca373;--run:#5b8def;--pend:#2c2c31;--bad:#f08a4b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,Segoe UI,sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 20px}h1{font-size:20px;margin:0 0 4px}.sub{color:var(--mute);margin-bottom:20px}
.top{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;min-width:170px}
.kpi b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mute);font-size:12px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:12px}
h2{font-size:14px;margin:0 0 10px;display:flex;justify-content:space-between}h2 small{color:var(--mute);font-weight:400}
.bar{height:8px;background:var(--pend);border-radius:4px;overflow:hidden;margin:6px 0}.bar i{display:block;height:100%;background:var(--run)}
.bar.ok i{background:var(--done)}.row{display:grid;grid-template-columns:120px 1fr 190px;gap:10px;align-items:center;font-variant-numeric:tabular-nums}
.row .m{color:var(--mute);text-align:right}.grid{display:grid;grid-template-columns:repeat(40,1fr);gap:2px;margin-top:6px}
.cell{height:14px;border-radius:2px;background:var(--pend);position:relative;overflow:hidden}.cell.done{background:var(--done)}
.cell.failed{background:var(--bad)}.cell i{position:absolute;left:0;top:0;bottom:0;background:var(--run)}
.lbl{color:var(--mute);font-size:12px;margin-top:8px}.warn{color:var(--bad)}.stage{display:flex;gap:8px;align-items:center;margin:4px 0}
.dot{width:9px;height:9px;border-radius:50%;background:var(--pend)}.dot.ok{background:var(--done)}.dot.run{background:var(--run)}
</style></head><body><main>
<h1>Qwen4-35B-A3B abliterated → trellis 4.5 bpw</h1><div class="sub" id="sub">loading…</div>
<div class="top" id="kpis"></div>
<section id="cap"></section><section id="mer"></section><section id="orc"></section><section id="post"></section><section id="pipe"></section>
</main><script>
const f=s=>{if(s==null)return"–";s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h} h ${m} min`:m?`${m} min`:`${s} s`};
const bar=(x,ok)=>`<div class="bar ${ok?'ok':''}"><i style="width:${(x*100).toFixed(1)}%"></i></div>`;
const stale=s=>s!=null&&s>900?` <span class="warn">· no log update for ${f(s)}</span>`:"";
async function tick(){let d;try{d=await (await fetch('/status')).json()}catch(e){document.getElementById('sub').textContent='server not reachable';return}
const o=d.oracle,c=d.capture,m=d.merge,l=d.later;const done=new Date(Date.now()+d.eta_total_s*1000);
document.getElementById('sub').textContent=`updated ${new Date(d.now*1000).toLocaleTimeString()} · refreshes every 5 s`;
document.getElementById('kpis').innerHTML=[[f(d.eta_total_s),'estimated time left'],[done.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}),'estimated finish'],
[`${o.done}/${o.total}`,'oracle jobs done'],[`${Math.min(...c.map(r=>r.done))}/${c[0].total}`,'capture layers (slowest rank)']].map(([a,b])=>`<div class="kpi"><b>${a}</b><span>${b}</span></div>`).join('');
const cd=c.every(r=>r.done>=r.total);
document.getElementById('cap').innerHTML=`<h2>1 · Hessian capture <small>${cd?'done':'ETA '+f(Math.max(...c.map(r=>r.eta_s)))}</small></h2>`+
c.map(r=>`<div class="row"><span>rank ${r.rank} · GPU ${r.gpu}</span>${bar(r.done/r.total,r.done>=r.total)}<span class="m">${r.done}/${r.total} · ${r.avg_s} s/layer</span></div>`+
(r.error?`<div class="lbl warn">${r.error}</div>`:'')+(r.done<r.total?`<div class="lbl">${stale(r.idle_s)}</div>`:'')).join('');
document.getElementById('mer').innerHTML=`<h2>2 · Hessian merge (CPU) <small>${m.done>=m.total?'done':''}</small></h2><div class="row"><span>layers</span>${bar(m.done/m.total,m.done>=m.total)}<span class="m">${m.done}/${m.total}</span></div>`+
(m.last?`<div class="lbl">last: layer ${m.last.layer} · ${m.last.tokens} tokens · fallback gate_up ${m.last.fallback.gate_up}, down ${m.last.fallback.down}</div>`:'');
const cells=k=>o.jobs.filter(j=>j.job.endsWith('K'+k)).map(j=>`<div class="cell ${j.state}" title="${j.job} ${j.state}">${j.state!='done'&&j.frac>0?`<i style="width:${j.frac*100}%"></i>`:''}</div>`).join('');
document.getElementById('orc').innerHTML=`<h2>3 · Quantization search (K4 / K5 per layer) <small>${o.done>=o.total?'done':'ETA '+f(o.eta_s)+' · '+f(o.avg_job_s)+' per job, 2 GPUs'}</small></h2>`+
`<div class="row"><span>all jobs</span>${bar(o.done/o.total,o.done>=o.total)}<span class="m">${o.done}/${o.total}</span></div>`+
`<div class="lbl">K4 · layers 0–39</div><div class="grid">${cells(4)}</div><div class="lbl">K5 · layers 0–39</div><div class="grid">${cells(5)}</div>`+
o.running.map(r=>`<div class="lbl">running on GPU ${r.gpu??'?'}: ${r.job} · chunk ${r.chunks}/8${stale(r.idle_s)}</div>`).join('')+
(o.failed.length?`<div class="lbl warn">failed: ${o.failed.join(', ')}</div>`:'');
const st=(ok,run,t,x)=>`<div class="stage"><span class="dot ${ok?'ok':run?'run':''}"></span><span>${t}</span><span class="lbl" style="margin:0">${x||''}</span></div>`;
const g=Object.entries(l.gate);const od=o.done>=o.total;
document.getElementById('post').innerHTML=`<h2>4 · Mix, convert, gates</h2>`+
st(!!l.alloc,od&&!l.alloc,'4.5 bpw allocation',l.alloc?JSON.stringify(l.alloc):'~5 min after the search')+
st(!!l.convert&&l.convert.idle_s>120,!!l.convert&&l.convert.idle_s<=120,'convert → qwen4-35b-a3b-abl-trellis45.r4dx',l.convert?`${l.convert.gib} GiB`:'~25 min')+
st(g.length>0,false,'gates: KL ≤ 0.012, top-1 ≥ 97 %, raw KL < 0.042, refusal probe, TP1/TP2, bench',g.length?g.map(([k,v])=>`${k}: KL ${v.kl??'?'} top-1 ${v.top1??'?'}`).join(' · '):'~45 min');
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
document.getElementById('pipe').innerHTML=`<h2>Background pipeline <small>pipeline35.log</small></h2>`+
`<div class="lbl">fp32 reference (noise check): ${d.ref32?esc(d.ref32):'not started'}</div>`+
`<pre style="font:12px/1.5 ui-monospace,Consolas,monospace;white-space:pre-wrap;margin:8px 0 0;color:var(--mute)">${esc((d.pipeline||[]).join('\n'))||'not started'}</pre>`;
}tick();setInterval(tick,5000);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/status"):
            body, ctype = json.dumps(status()).encode(), "application/json"
        else:
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"[progress35] http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
