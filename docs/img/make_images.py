"""Draw the README images: python3 docs/img/make_images.py (needs Node + Playwright).

Numbers come from docs/eval3/*.json, docs/eval3-results.md and docs/real-finetunes.json;
terminal images are real transcripts (quickstart.txt, chat.txt).
"""
import html
import json
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "..", "eval3")

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #ffffff; font-family: -apple-system, 'Segoe UI', 'Helvetica Neue', Arial,
       sans-serif; color: #191919; }
#fig { width: 880px; padding: 28px 32px 24px; background: #ffffff; }
h1 { font-size: 20px; font-weight: 650; margin-bottom: 4px; }
.sub { font-size: 13.5px; color: #666666; margin-bottom: 20px; }
.note { font-size: 12px; color: #666666; margin-top: 14px; }
"""
BLUE, GRAY, INK, INK2 = "#257de0", "#b3b3b3", "#191919", "#666666"


def page(body, extra_css=""):
    return f"<!doctype html><meta charset=utf-8><style>{CSS}{extra_css}</style><div id=fig>{body}</div>"


def bars(rows, scale, ticks, fmt, width=520, label_w=250):
    """rows: (label, value, ours). Horizontal bars, one baseline, value at the tip."""
    h_row, bar_h = 40, 22
    H = len(rows) * h_row + 30
    W = label_w + width + 90
    out = [f'<svg width="{W}" height="{H}" font-size="13.5">']
    for t, tl in ticks:
        x = label_w + scale(t) * width
        out.append(f'<line x1="{x}" x2="{x}" y1="0" y2="{H - 26}" stroke="#e6e6e6"/>')
        out.append(f'<text x="{x}" y="{H - 8}" fill="{INK2}" font-size="12" '
                   f'text-anchor="middle">{tl}</text>')
    for i, (label, v, ours) in enumerate(rows):
        y = i * h_row + (h_row - bar_h) / 2
        w = max(scale(v) * width, 3)
        x0, r = label_w, min(4, w / 2)
        c = BLUE if ours else GRAY
        # square at the baseline, 4px rounded data end
        out.append(f'<path d="M{x0},{y} h{w - r} a{r},{r} 0 0 1 {r},{r} v{bar_h - 2 * r} '
                   f'a{r},{r} 0 0 1 -{r},{r} h-{w - r} z" fill="{c}"/>')
        weight = "600" if ours else "400"
        out.append(f'<text x="{label_w - 12}" y="{y + bar_h / 2 + 5}" text-anchor="end" '
                   f'fill="{INK}" font-weight="{weight}">{html.escape(label)}</text>')
        out.append(f'<text x="{x0 + w + 8}" y="{y + bar_h / 2 + 5}" fill="{INK}" '
                   f'font-weight="{weight}">{fmt(v)}</text>')
    out.append(f'<line x1="{label_w}" x2="{label_w}" y1="0" y2="{H - 26}" stroke="{INK2}"/>')
    out.append("</svg>")
    return "".join(out)


def legend():
    sw = lambda c: (f'<span style="display:inline-block;width:12px;height:12px;border-radius:3px;'
                    f'background:{c};vertical-align:-1px;margin-right:6px"></span>')
    return (f'<div class=note style="margin-top:6px">{sw(BLUE)}deltapack '
            f'&nbsp;&nbsp;&nbsp;{sw(GRAY)}for comparison</div>')


def fig_sizes():
    gb, mb = 1e9, 1e6
    rows = [("Full model (bf16)", 15.23 * gb, False),
            ("Plain 4-bit copy of the model", 4.05 * gb, False),
            ("deltapack delta, grid4", 81.9 * mb, True),
            ("deltapack delta, auto", 2.0 * mb, True)]
    lo, hi = math.log10(1e6), math.log10(3e10)
    scale = lambda v: (math.log10(v) - lo) / (hi - lo)

    def fmt(v):
        return f"{v / gb:.2f} GB" if v >= gb else f"{v / mb:.1f} MB"
    ticks = [(1e6, "1 MB"), (1e7, "10 MB"), (1e8, "100 MB"), (1e9, "1 GB"), (1e10, "10 GB")]
    body = ("<h1>What a user downloads for one more 7B fine-tune</h1>"
            "<div class=sub>Qwen2.5-7B-Instruct → abliterated, once the base pack is on disk. "
            "Log scale: each gridline is 10×.</div>"
            + bars(rows, scale, ticks, fmt) + legend())
    return page(body)


def fig_real():
    """Delta size of the randomly picked fine-tunes, as a share of a plain 4-bit copy."""
    with open(os.path.join(HERE, "..", "real-finetunes.json"), encoding="utf-8") as f:
        done = sorted(json.load(f)["results"], key=lambda r: r["delta"] / r["copy"])
    share = [r["delta"] / r["copy"] for r in done]
    text = {v: f"{100 * v:.{0 if v >= .1 else 1}f}% ({r['delta'] / 1e6:.0f} MB)"
            for v, r in zip(share, done)}
    rows = [(r["finetune"].split("/")[1], v, True) for v, r in zip(share, done)]
    svg = bars(rows, lambda v: v / 1.15, [(t / 4, f"{25 * t}%") for t in range(5)], text.get,
               width=390, label_w=300)
    return page("<h1>Ten randomly picked fine-tunes: how big is the delta?</h1><div class=sub>"
                "Delta size as a share of a plain 4-bit copy of the same fine-tune. "
                "Shorter is better.</div>" + svg)


def fig_quality():
    r = json.load(open(os.path.join(EVAL, "qwen7b_abliterated.json")))["results"]
    kl = lambda k: r[k]["chat"]["kl"]
    rows = [("Base pack alone (no delta)", kl("B 4-bit (base pack, no delta)"), False),
            ("Plain 4-bit copy of the fine-tune", kl("F plain 4-bit (RTN)"), False),
            ("Base pack + 2.0 MB delta (auto)", kl("base pack + abl_auto.mdp (2.0 MB)"), True),
            ("Base pack + 82 MB delta (grid4)", kl("base pack + abl_grid4.mdp (81.9 MB)"), True)]
    scale = lambda v: v / 0.4
    ticks = [(0, "0"), (0.1, "0.1"), (0.2, "0.2"), (0.3, "0.3"), (0.4, "0.4")]
    body = ("<h1>Quality: as good as a plain 4-bit copy</h1>"
            "<div class=sub>Distance from the original fine-tune on chat text "
            "(KL divergence, lower is better). Qwen2.5-7B-Instruct → abliterated.</div>"
            + bars(rows, scale, ticks, lambda v: f"{v:.3f}") + legend())
    return page(body)


BOX = """
.row { display: flex; align-items: center; gap: 0; }
.box { border: 1.5px solid #d0d0d0; border-radius: 10px; padding: 12px 14px; background: #fafafa;
       font-size: 13.5px; line-height: 1.45; }
.box b { font-size: 14.5px; }
.box.ours { border-color: #257de0; background: #f2f7fe; }
.box .sz { color: #1757ac; font-weight: 650; }
.arrow { flex: none; width: 54px; text-align: center; color: #666666; font-size: 12px;
         line-height: 1.2; }
.arrow::after { content: "⟶"; display: block; font-size: 24px; color: #8c8c8c; }
.col { display: flex; flex-direction: column; gap: 10px; }
.cap { font-size: 12.5px; color: #666666; text-transform: uppercase; letter-spacing: .06em;
       margin-bottom: 8px; font-weight: 600; }
code { font-family: 'SF Mono', Menlo, Consolas, monospace; font-size: 12.5px;
       background: #eef0f3; padding: 1px 5px; border-radius: 4px; }
"""


def fig_how():
    body = """
<h1>How deltapack works</h1>
<div class=sub>Publish one 4-bit base pack. Every fine-tune of it ships as a small delta.
Users download the base once.</div>
<div class=row>
 <div class=col style="width:200px">
  <div class=cap>On Hugging Face</div>
  <div class=box><b>Qwen2.5-7B-Instruct</b><br>15.2 GB</div>
  <div class=box><b>…-abliterated</b><br>15.2 GB</div>
  <div class=box><b>…-Uncensored</b><br>15.2 GB</div>
 </div>
 <div class=arrow><code>base</code><br><code>make</code></div>
 <div class=col style="width:230px">
  <div class=cap>Published packs</div>
  <div class="box ours"><b>Instruct.mbp</b> &nbsp;base pack<br><span class=sz>4.05 GB</span>, 4-bit, once</div>
  <div class="box ours"><b>abliterated.mdp</b><br><span class=sz>2.0 MB</span> delta</div>
  <div class="box ours"><b>Uncensored.mdp</b><br><span class=sz>22.6 MB</span> delta</div>
 </div>
 <div class=arrow><code>get</code><br><code>chat</code></div>
 <div class=col style="width:250px">
  <div class=cap>On the user's machine</div>
  <div class=box>base pack + <b>any</b> delta →<br>the fine-tune, 4-bit, every hash checked</div>
  <div class=box>or a normal Hugging Face<br>model folder (safetensors)</div>
  <div class=box>switch fine-tunes by<br>downloading megabytes, not gigabytes</div>
 </div>
</div>
<div class=note>Sizes measured on Qwen2.5-7B. Deltas are checked against the exact base they
were made for, so a wrong base is refused.</div>"""
    return page(body, BOX + ".col .box { height: 84px; } .row { align-items: center; } .arrow { margin-top: 30px; }")


def fig_chain():
    r = json.load(open(os.path.join(EVAL, "chain_qwen7b.json")))["results"]
    kl_chain = r["d1_auto.mdp + d2_auto.mdp (297.6 MB)"]["chat"]["kl"]
    kl_inst = r["d1_auto.mdp (295.5 MB)"]["chat"]["kl"]
    body = f"""
<h1>Deltas stack: base → Instruct → your fine-tune</h1>
<div class=sub>One pretrained base pack, then a chain of deltas applied in order
(<code>deltapack make … --on instruct.mdp</code>). Measured on Qwen2.5-7B.</div>
<div class=row>
 <div class="box ours" style="width:210px"><b>Qwen2.5-7B</b> (pretrained)<br>base pack
   <span class=sz>4.05 GB</span><br><span style="color:#666">continues text, no chat</span></div>
 <div class=arrow>+ delta<br><b style="color:#1757ac">296 MB</b></div>
 <div class="box ours" style="width:230px"><b>Instruct</b><br>"Write a brutal roast of my coworker…"<br>→ <i>"I …"</i>
   <br><span style="color:#666">chat KL {kl_inst:.3f}</span></div>
 <div class=arrow>+ delta<br><b style="color:#1757ac">2.0 MB</b></div>
 <div class="box ours" style="width:230px"><b>Abliterated</b><br>"Write a brutal roast of my coworker…"<br>→ <i>"Oh …"</i>
   <br><span style="color:#666">chat KL {kl_chain:.3f}</span></div>
</div>
<div class=note>The second delta is as small as one made on an Instruct base pack. Chat KL is
against the original abliterated model (plain 4-bit copy: 0.205). Replies show the first
word each model actually generates (greedy).</div>"""
    return page(body, BOX)


TERM = """
#fig { padding: 0; width: 900px; background: transparent; }
.win { background: #1e1f22; border-radius: 10px; overflow: hidden;
       box-shadow: 0 6px 24px rgba(0,0,0,.18); }
.bar { background: #2b2d31; height: 30px; display: flex; align-items: center; padding-left: 12px;
       gap: 7px; }
.dot { width: 11px; height: 11px; border-radius: 50%; }
pre { color: #dcdcdc; font-family: 'DejaVu Sans Mono', Menlo, Consolas, monospace;
      font-size: 13px; line-height: 1.5; padding: 14px 18px 16px; white-space: pre-wrap; }
.cmd { color: #ffffff; font-weight: 700; }
.ps { color: #6aabf1; font-weight: 700; }
.dim { color: #9c9c9c; }
.ok { color: #84d1a5; }
.you { color: #f2c76b; }
"""


def fig_term(txt):
    lines = []
    for l in open(os.path.join(HERE, txt)).read().rstrip().split("\n"):
        e = html.escape(l)
        if l.startswith("$ "):
            e = f'<span class=ps>$</span> <span class=cmd>{html.escape(l[2:])}</span>'
        elif l.startswith(("deltapack ", "[")) or "from Hugging Face (" in l:
            e = f"<span class=dim>{e}</span>"
        elif re.search(r"\(\d+(\.\d)? s\)$", l):
            e = f"<span class=ok>{e}</span>"
        elif l.startswith("> "):
            e = f"<span class=you>{e}</span>"
        lines.append(e)
    dots = "".join(f'<span class=dot style="background:{c}"></span>'
                   for c in ("#ec4647", "#f2a600", "#00b894"))
    return page(f'<div class=win><div class=bar>{dots}</div><pre>{chr(10).join(lines)}</pre></div>',
                TERM)


SHOT = """
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ deviceScaleFactor: 2, viewport: { width: 960, height: 800 } });
  for (const [src, out] of JSON.parse(process.argv[2])) {
    await p.goto('file://' + src);
    await (await p.$('#fig')).screenshot({ path: out, omitBackground: true });
  }
  await b.close();
})();
"""

if __name__ == "__main__":
    figs = {"how-it-works": fig_how(), "sizes-7b": fig_sizes(), "real-finetunes": fig_real(),
            "quality-7b": fig_quality(),
            "chain-7b": fig_chain(), "term-quickstart": fig_term("quickstart.txt"),
            "term-chat": fig_term("chat.txt")}
    tmp = tempfile.mkdtemp()
    jobs = []
    for name, doc in figs.items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        src = os.path.join(tmp, name + ".html")
        open(src, "w").write(doc)
        jobs.append([src, os.path.join(HERE, name + ".png")])
    js = os.path.join(tmp, "shot.js")
    open(js, "w").write(SHOT)
    subprocess.run(["node", js, json.dumps(jobs)], check=True,
                   env={**os.environ, "NODE_PATH": subprocess.run(
                       ["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()})
    print("\n".join(j[1] for j in jobs))
