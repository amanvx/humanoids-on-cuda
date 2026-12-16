"""Write a dependency-free SVG summary from the real trainer and evaluation logs."""
import json
import re
from pathlib import Path
from statistics import fmean

out = Path(__file__).parent / "out"
pattern = re.compile(r"it\s+(\d+)\s+(\d+) samples/s.*reward (\S+)\s+episode\s+([\d.]+)s\s+pose (\S+)")
rows = [tuple(map(float,m.groups())) for m in pattern.finditer((out/"oj_policy.log").read_text())]
tests = {}
for path in [out/"early.json", *out.glob("eval*.json"), out/"comparison.json"]:
    if path.exists():
        for trial in json.loads(path.read_text()):
            tests[trial["iteration"]] = trial
h = 600 + len(tests)*42
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{h}" font-family="Segoe UI, sans-serif"><rect width="100%" height="100%" fill="#10161f"/>']
white, gray, mint, orange = "#ebf1fb", "#b5c2d2", "#74e1c6", "#ffae6a"


def text(x,y,value,size=16,color=white,weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{value}</text>')


text(45,54,"Orange Justice   /   Training results",34,white,650)
text(45,90,"Unitree G1     •     1,024 parallel environments     •     RTX 3050 Laptop GPU     •     20-iteration moving averages",18,gray)
for x,idx,name,color in [(45,2,"Training reward",orange),(575,3,"Mean training episode (s)",mint)]:
    data = [fmean(r[idx] for r in rows[max(0,i-19):i+1]) for i in range(len(rows))]
    text(x,145,name,21,color,600)
    top = max(data)*1.08
    for j in range(5):
        y = 183+j*48
        text(x,y+6,f"{top*(1-j/4):.2f}",14,gray)
        svg.append(f'<path d="M{x+45} {y}h420" stroke="#334354"/>')
    points = " ".join(f"{x+45+420*i/(len(data)-1):.1f},{375-192*v/top:.1f}" for i,v in enumerate(data))
    svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.8"/>')
    for frac in [0,.25,.5,.75,1]:
        text(x+42+413*frac,400,str(max(1,round(frac*len(data)))),14,gray)
text(45,456,"Playback without resets   /   6.30 s dance",23,white,600)
for x,title in zip([45,220,460,690,886],["Iteration","From first pose","Random mean","Random median","Full cycles"]):
    text(x,496,title,16,gray)
for i,(it,trial) in enumerate(sorted(tests.items())):
    y = 536+42*i
    vals = [f"{it:,}", f"{trial['start_failure_s'] or 6.3:.2f} s", f"{trial['random_mean_s']:.2f} s", f"{trial['random_median_s']:.2f} s", f"{trial['random_survivors']} / {trial['random_starts']}"]
    for x,value in zip([45,220,460,690,886],vals):
        text(x,y,value,19,mint if it==max(tests) else white,600)
text(45,h-43,"All checkpoints used the same 128 random starting phases. Time is capped at one cycle.",16,gray)
text(45,h-19,"A trial ends on a fall, excessive tilt or drift. Completing a cycle measures stability, not dance accuracy.",15,gray)
svg.append("</svg>")
(out/"progress.svg").write_text("".join(svg),encoding="utf-8")
