"""Live progress page for the Qwen4-35B 3.25 bpw build (tools/qwen4moe/pipeline325.ps1).

    D:\\venvs\\r4dx-rocm10\\Scripts\\python.exe tools\\qwen4moe\\progress325.py      -> http://127.0.0.1:8736

Read-only, stdlib only. Reads <root>\\pipeline325.log, the K3 oracle queue (queue\\L*.K3.{log,lock,done}),
oracle325.gpu*.log, mix325\\allocation_report.md and the gate reports.
"""
import argparse
import html
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LAYERS, CHUNKS = 40, 8

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=Path(r"E:\models\r4dx\q4abl"))
ap.add_argument("--container", type=Path, default=Path(r"E:\models\r4dx\qwen4-35b-a3b-abl-trellis325.r4dx"))
ap.add_argument("--port", type=int, default=8736)
args = ap.parse_args()
R = args.root
STEPS = [("oracle K3", "oracle K3"), ("manifest K3", "manifest K3"), ("alloc35", "allocation"), ("r4dx-convert", "convert"),
         ("gate35 TP1", "gate TP1"), ("gate35 TP2", "gate TP2"), ("smoke35", "smoke")]
EST = {"manifest K3": 60, "alloc35": 30, "r4dx-convert": 1200, "gate35 TP1": 240, "gate35 TP2": 240, "smoke35": 120}
CHUNK_RE = re.compile(r"chunk e(\d+) done in ([\d.]+)s")


def text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def fmt(sec) -> str:
    if sec is None:
        return "-"
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


def oracle():
    q = R / "queue"
    rows, times = [], []
    for L in range(LAYERS):
        stem = f"L{L:02d}.K3"
        done = (q / f"{stem}.done").exists()
        chunks = CHUNK_RE.findall(text(q / f"{stem}.log"))
        times += [float(s) for _, s in chunks]
        n = CHUNKS if done else len({c for c, _ in chunks})
        state = "done" if done else ("run" if (q / f"{stem}.lock").exists() else "wait")
        rows.append((L, state, n))
    mean = sum(times[-32:]) / len(times[-32:]) if times else 52.0
    left = sum(CHUNKS - n for _, _, n in rows)
    running = max(1, sum(1 for _, s, _ in rows if s == "run"))
    return rows, mean, left * mean / (running if left > CHUNKS else 1)


def log_steps():
    lg = text(R / "pipeline325.log")
    st = {}
    for line in lg.splitlines():
        m = re.match(r"\[(\d\d:\d\d:\d\d)\] (START|DONE|FAIL) (.+?)(?: in ([\d,]+) s)?(?: \(exit.*)?$", line)
        if m:
            for key, _ in STEPS:
                if m.group(3).startswith(key):
                    st[key] = (m.group(2), m.group(1), m.group(4))
    return lg, st


def gate_rows():
    out = []
    for name, d in (("trellis45 (shipped)", "lt2-tp1"), ("trellis45 TP2", "lt2-tp2"),
                    ("trellis325 TP1", f"{args.container.stem}-tp1"), ("trellis325 TP2", f"{args.container.stem}-tp2")):
        vals = []
        for n in ("kl_chat", "kl_raw"):
            try:
                o = json.loads(text(R / "gate" / d / f"{n}.json"))["overall"]
                vals.append(f"{o['mean_kl']:.4f} / {o['top1_agreement_pct']:.2f}%")
            except (ValueError, KeyError, TypeError):
                vals.append("-")
        out.append((name, *vals))
    return out


def page() -> str:
    rows, mean, oracle_left = oracle()
    lg, st = log_steps()
    done_layers = sum(1 for _, s, _ in rows if s == "done")
    chunks_done = sum(n for _, _, n in rows)
    pct = 100.0 * chunks_done / (LAYERS * CHUNKS)
    rest = sum(v for k, v in EST.items() if st.get(k, ("",))[0] != "DONE")
    total_left = (oracle_left if st.get("oracle K3", ("",))[0] != "DONE" else 0) + rest
    failed = [k for k, v in st.items() if v[0] == "FAIL"] or (["pipeline"] if "pipeline325 stopped" in lg else [])
    finished = "pipeline325 finished" in lg
    status = ("FAILED: " + ", ".join(failed)) if failed else ("FINISHED" if finished else "running")
    cells = []
    for L, s, n in rows:
        cells.append(f'<div class="cell {s}" title="L{L:02d}: {n}/{CHUNKS} chunks"><b>L{L:02d}</b>'
                     f'<span class="bar"><i style="width:{100 * n / CHUNKS:.0f}%"></i></span></div>')
    step_html = []
    for key, label in STEPS:
        s = st.get(key)
        cls, info = ("wait", "pending")
        if s:
            cls = {"START": "run", "DONE": "done", "FAIL": "fail"}[s[0]]
            info = f"started {s[1]}" if s[0] == "START" else (f"done {s[1]}" + (f" ({fmt(int(s[2].replace(',', '')))})" if s[2] else "")
                                                              if s[0] == "DONE" else f"failed {s[1]}")
        step_html.append(f'<li class="{cls}"><span>{label}</span><em>{info}</em></li>')
    workers = []
    for g in (1, 0):
        last = [l for l in text(R / f"oracle325.gpu{g}.log").splitlines() if l.strip()][-1:] or ["(not started)"]
        workers.append(f"<div><b>GPU {g}</b> {html.escape(last[0])}</div>")
    alloc = html.escape(text(R / "mix325" / "allocation_report.md")[:900]) or "not yet"
    grows = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in gate_rows())
    tail = html.escape("\n".join(lg.splitlines()[-14:]))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<title>3.25 bpw build: {pct:.0f}%</title><style>
body{{font:14px/1.45 system-ui,Segoe UI,sans-serif;margin:24px;background:#f6f7f9;color:#1d2330}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:#5b6475;margin-bottom:18px}}
.card{{background:#fff;border:1px solid #e1e4ea;border-radius:10px;padding:16px 18px;margin-bottom:16px}}
.kpis{{display:flex;gap:28px;flex-wrap:wrap}} .kpi b{{display:block;font-size:24px}} .kpi span{{color:#5b6475;font-size:12px}}
.big{{height:10px;background:#e8ebf0;border-radius:5px;overflow:hidden;margin-top:12px}} .big i{{display:block;height:100%;background:#3b6fd8}}
.grid{{display:grid;grid-template-columns:repeat(10,1fr);gap:6px}}
.cell{{border:1px solid #e1e4ea;border-radius:6px;padding:4px 6px;font-size:12px;background:#fafbfc}}
.cell.done{{background:#e9f6ee;border-color:#bfe3cb}} .cell.run{{background:#eef3fd;border-color:#9db8ee}}
.bar{{display:block;height:4px;background:#e8ebf0;border-radius:2px;margin-top:3px}} .bar i{{display:block;height:100%;background:#3b6fd8;border-radius:2px}}
.cell.done .bar i{{background:#2e9b5a}}
ol{{list-style:none;padding:0;margin:0}} li{{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #f0f1f4}}
li em{{color:#5b6475;font-style:normal}} li.done span::before{{content:"✓ ";color:#2e9b5a}} li.run span::before{{content:"▶ ";color:#3b6fd8}}
li.fail span::before{{content:"✗ ";color:#c43d3d}} li.wait span{{color:#8a93a3}}
table{{border-collapse:collapse;width:100%}} td,th{{text-align:left;padding:5px 8px;border-bottom:1px solid #f0f1f4}} th{{color:#5b6475;font-weight:600}}
pre{{background:#1d2330;color:#dfe5ee;padding:10px;border-radius:8px;font-size:12px;overflow:auto;white-space:pre-wrap}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} .status{{font-weight:600;color:{'#c43d3d' if failed else '#2e9b5a' if finished else '#3b6fd8'}}}
</style></head><body>
<h1>Qwen4-35B-A3B-abliterated: 3.25 bpw trellis build</h1>
<div class="sub">status <span class="status">{status}</span> · updated {time.strftime('%H:%M:%S')} · refreshes every 10 s</div>
<div class="card"><div class="kpis">
<div class="kpi"><b>{done_layers}/{LAYERS}</b><span>K3 oracle layers done</span></div>
<div class="kpi"><b>{pct:.1f}%</b><span>oracle chunks ({chunks_done}/{LAYERS * CHUNKS})</span></div>
<div class="kpi"><b>{mean:.0f} s</b><span>per 32-expert chunk</span></div>
<div class="kpi"><b>{fmt(total_left) if not finished else '0m'}</b><span>estimated time left</span></div>
<div class="kpi"><b>{time.strftime('%H:%M', time.localtime(time.time() + total_left)) if not finished else '-'}</b><span>estimated finish</span></div>
</div><div class="big"><i style="width:{pct:.1f}%"></i></div></div>
<div class="cols"><div class="card"><h3 style="margin-top:0">Pipeline</h3><ol>{''.join(step_html)}</ol></div>
<div class="card"><h3 style="margin-top:0">Quality vs fp32 (chat KL / top-1, raw KL / top-1)</h3>
<table><tr><th>model</th><th>chat</th><th>raw</th></tr>{grows}</table>
<p style="color:#5b6475;font-size:12px">4.5 limit: chat KL ≤ 0.0345, top-1 ≥ 93.36%, raw KL ≤ 0.0504</p></div></div>
<div class="card"><h3 style="margin-top:0">K3 oracle by layer</h3><div class="grid">{''.join(cells)}</div>
<div style="margin-top:10px;font-size:12px;color:#5b6475">{''.join(workers)}</div></div>
<div class="cols"><div class="card"><h3 style="margin-top:0">Allocation</h3><pre>{alloc}</pre></div>
<div class="card"><h3 style="margin-top:0">pipeline325.log</h3><pre>{tail}</pre></div></div>
</body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = page().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
