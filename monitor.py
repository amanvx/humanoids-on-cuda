"""Read the trainer's log without importing CUDA or changing the training process."""
from pathlib import Path
import json
import subprocess
import tkinter as tk
import re
import time
import statistics
from datetime import datetime, timedelta

root = Path(__file__).resolve().parent
log = root / "g1/out/oj_policy.log"
window = tk.Tk()
window.title("Orange Justice   |   Live PPO training")
window.resizable(False, False)
bg, card, white, dim, orange, mint = "#0f141c", "#19222f", "#f4f7fb", "#aabacc", "#ff9756", "#66e4c0"
c = tk.Canvas(window, width=800, height=526, bg=bg, highlightthickness=0)
c.pack()
pattern = re.compile(r"it\s+(\d+)\s+(\d+) samples/s.*reward (\S+)\s+episode\s+([\d.]+)s\s+pose (\S+)")
gpu = ""
last = 0

def label(x, y, s, size=11, color=white, weight="normal", anchor="nw"):
    c.create_text(x, y, text=s, fill=color, font=("Segoe UI", size, weight), anchor=anchor)

def rect(x, y, w, h, color=card):
    c.create_rectangle(x,y,x+w,y+h,fill=color,outline="")

def plot(x, title, values, color):
    rect(x, 252, 366, 163)
    label(x+14,262,title,10,dim)
    smooth = [statistics.fmean(values[max(0,i-19):i+1]) for i in range(len(values))]
    lo, hi = min(smooth), max(smooth)
    for k in range(3):
        y = 296+45*k
        rect(x+55,y,296,1,"#303c4c")
        label(x+10,y-8,f"{hi-(hi-lo)*k/2:.2f}",9,dim)
    points = [(x+55+i*296/max(1,len(smooth)-1), 386-90*(v-lo)/max(hi-lo,1e-6)) for i,v in enumerate(smooth)]
    if len(points)>1:
        c.create_line(*points,fill=color,width=2)
    label(x+55,389,"1",9,dim)
    label(x+350,389,f"{len(values):,}",9,dim,anchor="ne")

def refresh():
    global gpu, last
    rows = [tuple(map(float,m.groups())) for m in pattern.finditer(log.read_text())] if log.exists() else []
    if not rows:
        c.delete("all")
        label(24,24,"Waiting for g1/out/oj_policy.log",16)
        window.after(1000,refresh)
        return
    try:
        config = json.loads(log.with_suffix(".json").read_text())
    except (OSError, ValueError):
        config = {"target":1100, "worlds":1024, "horizon":24}
    target, worlds = config["target"], config["worlds"]
    idx, rate, reward, duration, pose = rows[-1]
    current = int(idx)+1
    stale = time.time()-log.stat().st_mtime > 15
    complete = current >= target
    if time.time()-last > 5:
        last = time.time()
        try:
            raw = subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,temperature.gpu","--format=csv,noheader,nounits"], creationflags=subprocess.CREATE_NO_WINDOW, timeout=2, text=True)
            util, mem, temp = raw.strip().split(", ")
            gpu = f"{util}% GPU    /    {mem} MiB    /    {temp} °C"
        except (OSError, ValueError, subprocess.SubprocessError):
            gpu = "GPU telemetry unavailable"
    c.delete("all")
    label(24,15,"Orange Justice",21,white,"bold")
    label(26,56,f"Unitree G1    /    Newton XPBD    /    PPO    /    {worlds:,} environments",11,dim)
    label(774,22,"TARGET REACHED" if complete else "NO NEW DATA" if stale else "LIVE   •   CUDA",11,orange if stale and not complete else mint,"bold","ne")
    label(774,55,gpu,9,dim,anchor="ne")
    label(24,92,f"Iteration {current:,} of {target:,}",14,white,"bold")
    remaining = int(max(0,target-current)*statistics.fmean(worlds*config["horizon"]/max(1,r[1]) for r in rows[-60:]))
    eta = datetime.now()+timedelta(seconds=remaining)
    status = "Run complete" if complete else "Waiting for trainer" if stale else f"~{remaining//60}m {remaining%60:02}s left    /    ETA {eta:%H:%M}"
    label(774,96,status,11,orange,"bold","ne")
    rect(24,130,752,7)
    rect(24,130,752*min(1,current/target),7,orange)
    for i,(name,value) in enumerate([("Reward",f"{reward:.3f}"),("Mean episode",f"{duration:.2f} s"),("Pose score",f"{pose:.2f}"),("Samples / s",f"{rate:,.0f}")]):
        x=24+i*191
        rect(x,155,179,79)
        label(x+12,162,name,10,dim)
        label(x+12,184,value,19,white,"bold")
    plot(24,"Reward   /   20-iteration mean",[r[2] for r in rows],orange)
    plot(410,"Episode seconds   /   20-iteration mean",[r[3] for r in rows],mint)
    label(24,432,"g1/orange_justice.py    →    g1/out/oj_policy.log",11,white,"bold")
    label(24,462,str(root),9,dim)
    label(24,493,"Updates every 2 seconds. Closing this window leaves training running.",10,dim)
    window.after(2000,refresh)

refresh()
window.mainloop()
