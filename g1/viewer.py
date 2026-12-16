"""Interactive policy playback. Run with the project's Python from Windows."""
import argparse
import math
import os
import sys
import subprocess
import threading
import time
from pathlib import Path

import glfw as g
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scene import Scene

OUT = Path(__file__).resolve().parent / "out"
COUNTS = (1, 4, 9, 16, 64, 256, 1024)
SPEEDS = (.25, .5, 1., 1.5, 2.)
ORANGE, WHITE, SUB = '#ffa159', '#f1f6fd', '#acbfd4'


class Dance:
    def __init__(self):
        import orange_justice as oj
        self.oj = oj
        self.file, motion = oj.playback_files()
        self.stamp = 0
        self.gpu = 'CUDA'
        self.load()
        self.env = oj.DanceEnv(1024,spacing=1.9,max_seconds=60,auto_reset=False,fixed_phase=0.,motion=motion)
        self.steps = round(self.env.period/oj.CTRL_DT)
        self.show(9)
        self.reset()
        self.advance()
        self.reset()
        threading.Thread(target=self.stats,daemon=True).start()

    def stats(self):
        while True:
            try:
                line = subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,temperature.gpu',
                    '--format=csv,noheader,nounits'],creationflags=subprocess.CREATE_NO_WINDOW,
                    timeout=3,text=True)
                usage,temp = line.strip().split(', ')
                self.gpu = f'GPU {usage}%    {temp}°C'
            except (ValueError,OSError,subprocess.SubprocessError):
                pass
            time.sleep(3)

    def load(self):
        stamp = self.file.stat().st_mtime_ns
        if self.stamp != stamp:
            self.torch,self.dev,self.policy,self.iteration = self.oj._load_policy(self.file)
            self.stamp = stamp
            print('Loaded iteration',self.iteration,flush=True)

    def show(self,count):
        self.count = count
        n = math.isqrt(count)
        start = (32-n)//2
        self.index = np.arange(1024).reshape(32,32)[start:start+n,start:start+n].flatten()
        self.offset = ((start+(n-1)/2)-15.5)*1.9

    def reset(self):
        self.load()
        self.obs = self.env.reset_all()
        self.tick = 0
        self.reward = 0.
        self.falls = np.zeros(1024,bool)

    def advance(self):
        if self.tick >= self.steps:
            self.reset()
        with self.torch.inference_mode():
            obs = self.torch.from_numpy(self.obs).to(self.dev)
            action = self.policy.actor(self.policy.normalize(obs)).cpu().numpy()
        self.obs, reward, done, _ = self.env.step(action)
        self.reward = float(reward.mean())
        self.falls |= done==1
        self.tick += 1

    def transforms(self):
        raw = self.env.body_q().reshape(1024,30,7)[self.index]
        result = np.zeros((self.count,30,8),dtype='f4')
        result[:,:,:3] = raw[:,:,:3]
        result[:,:,:2] -= self.offset
        result[:,:,4:] = raw[:,:,3:]
        return result


class Viewer:
    def __init__(self, dance, test):
        self.d = dance
        self.test = test
        self.paused = False
        self.speed = 1.
        self.drag = None
        self.buttons = []
        self.dirty = True
        self.fonts = {}
        self.fit(True)
        if not g.init():
            raise RuntimeError("GLFW initialization failed")
        g.window_hint(g.CONTEXT_VERSION_MAJOR,3)
        g.window_hint(g.CONTEXT_VERSION_MINOR,3)
        g.window_hint(g.OPENGL_PROFILE,g.OPENGL_CORE_PROFILE)
        g.window_hint(g.SAMPLES, 2)
        g.window_hint(g.VISIBLE, g.FALSE if test else g.TRUE)
        x,y,w,h = g.get_monitor_workarea(g.get_primary_monitor())
        width,height = min(w-50,1360), min(h-80,820)
        self.win = g.create_window(width,height,"Orange Justice   /   Unitree G1   •   Live 3D",None,None)
        if not self.win:
            raise RuntimeError("OpenGL 3.3 window unavailable")
        g.set_window_pos(self.win,x+(w-width)//2,y+(h-height)//2)
        g.set_window_size_limits(self.win,880,520,g.DONT_CARE,g.DONT_CARE)
        g.make_context_current(self.win)
        g.swap_interval(0 if test else 1)
        self.scene = Scene(dance.env.visual)
        g.set_key_callback(self.win,self.key)
        g.set_cursor_pos_callback(self.win,self.move)
        g.set_mouse_button_callback(self.win,self.mouse)
        g.set_scroll_callback(self.win,self.zoom)
        if not test:
            g.focus_window(self.win)

    def fit(self,close=False):
        side = math.isqrt(self.d.count)
        half = .95*(side-1)
        self.az = .24
        self.el = .15 if close else min(.74,.18+.07*side)
        self.dist = 3.65 if close else max(3.65,side*(3.85 if side>=8 else 3.35))
        self.center = np.array([half if close else .31*half,0. if side%2 or not close else -.95,.70])
        self.dirty = True

    def click(self,action):
        if action=='pause':
            self.paused = not self.paused
        elif action=='reset':
            self.d.reset()
        elif action=='fit':
            self.fit()
        elif action=='closeup':
            self.fit(True)
        elif isinstance(action,tuple):
            if action[0]=='count':
                self.d.show(action[1])
                self.fit()
            else:
                self.speed = action[1]
        self.dirty = True

    def key(self,win,key,scan,action,mods):
        if action!=g.PRESS:
            return
        if key==g.KEY_ESCAPE:
            g.set_window_should_close(win,True)
        elif key in [g.KEY_SPACE,g.KEY_R,g.KEY_F,g.KEY_C]:
            self.click({g.KEY_SPACE:'pause',g.KEY_R:'reset',g.KEY_F:'fit',g.KEY_C:'closeup'}[key])
        elif g.KEY_1<=key<=g.KEY_7:
            self.click(('count',COUNTS[key-g.KEY_1]))
        elif key in [g.KEY_LEFT,g.KEY_RIGHT]:
            self.click(('speed',SPEEDS[max(0,min(4,SPEEDS.index(self.speed)+(1 if key==g.KEY_RIGHT else -1)))]))

    def mouse(self,win,button,action,mods):
        if action==g.RELEASE:
            self.drag = None
            return
        x,y = g.get_cursor_pos(win)
        for x1,y1,x2,y2,cmd in self.buttons:
            if x1<=x<=x2 and y1<=y<=y2:
                self.click(cmd)
                return
        self.drag = (x,y,button)

    def move(self,win,x,y):
        if not self.drag:
            return
        px,py,b = self.drag
        if b==g.MOUSE_BUTTON_LEFT:
            self.az -= (x-px)*.007
            self.el = max(.025,min(1.54,self.el+(y-py)*.006))
        else:
            right = np.array([-math.sin(self.az),math.cos(self.az),0])
            self.center += ((px-x)*right + np.array([0,0,y-py]))*self.dist*.001
        self.drag = (x,y,b)

    def zoom(self,win,dx,dy):
        self.dist = max(.7,min(170,self.dist*math.exp(-dy*.13)))

    def overlay(self,w,h,fps):
        im = Image.new('RGBA',(w,h))
        ui = ImageDraw.Draw(im)
        def text(x,y,s,size=14,fill=WHITE,bold=False,anchor='lm'):
            key = (size,bold)
            if key not in self.fonts:
                self.fonts[key] = ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib' if bold else 'segoeui')+'.ttf',size)
            ui.text((x,y),s,font=self.fonts[key],fill=fill,anchor=anchor)
        self.buttons.clear()
        def button(x,y,wide,label,cmd,active=False):
            box = (x,y,x+wide,y+32)
            ui.rounded_rectangle(box,radius=7,fill=ORANGE if active else '#243449')
            text(x+wide/2,y+15,label,14,'#111a28' if active else WHITE,True,'mm')
            self.buttons.append((*box,cmd))
        ui.rectangle((0,0,w,78),fill=(10,17,28,239))
        ui.rounded_rectangle((22,18,27,60),2,fill=ORANGE)
        text(40,29,'Orange Justice',23,WHITE,True)
        text(40,56,f'UNITREE G1    /    PPO   {self.d.iteration:,}    /    NEWTON',12,SUB,True)
        text(w-24,27,f'{fps:.0f} FPS      {self.d.gpu}      Reward  {self.d.reward:.3f}',16,WHITE,True,'rm')
        status = 'PAUSED' if self.paused else 'LIVE  •  CUDA'
        text(w-24,55,f'{status}      {self.d.count:,} visible   /   1,024 simulated',14,'#75e9c6',True,'rm')
        ui.rectangle((0,h-112,w,h),fill=(10,17,28,243))
        ui.rectangle((0,h-114,w*self.d.tick/self.d.steps,h-111),fill=ORANGE)
        y = h-96
        button(20,y,82,'Resume' if self.paused else 'Pause','pause',True)
        button(109,y,72,'Restart','reset')
        text(197,y+15,f'{self.d.tick*.02:.2f} / {self.d.env.period:.2f} s',14,SUB)
        for i,s in enumerate(SPEEDS):
            button(319+57*i,y,52,f'{s:g}×',('speed',s),s==self.speed)
        button(w-230,y,98,'Close-up','closeup')
        button(w-124,y,104,'Fit crowd','fit')
        y += 48
        text(20,y+15,'ROBOTS',12,SUB,True)
        for i,n in enumerate(COUNTS):
            button(88+i*60,y,54,f'{n:,}',('count',n),n==self.d.count)
        text(w-21,y+15,'Drag to orbit    /    Right drag to pan    /    Scroll to zoom',13,SUB,False,'rm')
        self.dirty = False
        return im.tobytes()

    def run(self):
        last = clock = time.perf_counter()
        refresh = 0
        size = None
        frames = fps = total = debt = 0
        poses = self.d.transforms()
        print("Ready",flush=True)
        started = last
        while not g.window_should_close(self.win):
            g.poll_events()
            now = time.perf_counter()
            dt,last = min(.12,now-last),now
            wh = g.get_framebuffer_size(self.win)
            if min(wh)==0 or g.get_window_attrib(self.win,g.ICONIFIED):
                g.wait_events_timeout(.2)
                last = time.perf_counter()
                continue
            if not self.paused:
                debt = min(.08,debt+dt*self.speed)
                while debt>=.02:
                    self.d.advance()
                    debt -= .02
            if self.dirty or not self.paused:
                poses = self.d.transforms()
            if now-clock>=1:
                fps = frames/(now-clock)
                frames,clock = 0,now
            hud = None
            if now>=refresh or size!=wh or self.dirty:
                size,refresh = wh,now+.14
                hud = self.overlay(*size,fps)
            self.scene.draw(size,(self.az,self.el,self.dist,self.center),poses,hud)
            if self.test and total in (16,38,58):
                pic = Image.frombytes('RGB',wh,self.scene.ctx.screen.read(components=3))
                pic.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((800,round(800*wh[1]/wh[0]))).save(OUT/f'view{total}.png')
            g.swap_buffers(self.win)
            frames += 1
            total += 1
            if self.test:
                if total==17:
                    self.click('fit')
                if total==39:
                    self.click(('count',1024))
                if total==59:
                    self.click('pause')
                    tick = self.d.tick
                if total==62:
                    assert self.d.tick==tick and tick>0
                    self.click('reset')
                    assert self.d.tick==0
                    print('Passed',flush=True)
                    break
            if total%300==0:
                print(f'{fps:.1f} FPS, tick {self.d.tick}, {self.d.count} visible, {self.d.falls.sum()} failed, {now-started:.1f}s elapsed',flush=True)
            if self.paused:
                g.wait_events_timeout(.03)
            else:
                time.sleep(max(0,1/60-(time.perf_counter()-now)))
        g.terminate()


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if sys.stdout is None:
        sys.stdout = sys.stderr = (OUT / 'viewer.log').open('w', encoding='utf8', buffering=1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    Viewer(Dance(),parser.parse_args().test).run()
