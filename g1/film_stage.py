"""Headless OpenGL stage for the Newton trajectories."""
from pathlib import Path
import math
import numpy as np
import moderngl as gl
from scene import VERT,GROUND
from view_mesh import geometry

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'out' / 'film'

LIGHT = """#version 330
in vec3 N; in vec3 P; flat in int material;
uniform vec3 eye; uniform bool shadow;
uniform float hit;
out vec4 color;
void main(){
    if(shadow){color=vec4(.022,.031,.055,1);return;}
    vec3 n=normalize(N), v=normalize(eye-P), l=normalize(vec3(.48,-.48,.92));
    vec3 base=material==0?vec3(.85,.88,.91):(material==1?vec3(.1,.125,.16):vec3(1.,.29,.025));
    float diff=max(0.,dot(n,l)), spec=pow(max(0.,dot(n,normalize(l+v))),48.);
    float rim=pow(1.-clamp(abs(dot(v,n)),0.,1.),3.);
    vec3 lit=base*(.36+.74*diff+.14*n.z)+vec3(.68)*spec;
    lit+=vec3(.48,.78,1.)*rim*.68+vec3(.21,.39,.6)*max(0.,n.y)*.45;
    lit+=vec3(1.,.33,.06)*pow(max(0.,dot(n,normalize(vec3(-.82,-.62,.42)))),3.)*(.64+.22*hit);
    color=vec4(mix(lit,vec3(.18,.27,.38),smoothstep(12.,195.,length(eye-P))*.48),1.);
}"""
FLOOR = """#version 330
in vec2 uv; out vec4 color;
uniform vec3 eye; uniform float span, hit;
uniform bool crowd;
void main(){
    float d=length(uv), far=length(eye.xy-uv);
    vec2 xy=uv/(crowd?1.8:1.);
    vec2 grid=abs(fract(xy+.5)-.5)/max(fwidth(xy),vec2(.0001));
    float lines=1.-min(min(grid.x,grid.y),1.);
    float pool=exp(-d*d/(span*span*1.5));
    vec3 base=mix(vec3(.026,.045,.075),vec3(.18,.25,.315),pool);
    base+=lines*vec3(.046,.062,.075);
    float r=crowd?max(abs(uv.x),abs(uv.y)):d;
    float ring=abs(r-(crowd?29.2:1.45));
    float edge=max(.001,fwidth(r));
    float line=1.-smoothstep(.004,.005+edge,ring);
    float glow=exp(-ring/(crowd?.35:.085));
    base+=vec3(1.,.36,.07)*(.78*line+.15*glow)*(.84+.16*hit);
    if(!crowd){
      float a=atan(uv.y,uv.x);
      base+=vec3(.59,.77,1.)*(1.-smoothstep(.003,.003+edge,abs(r-1.55)))*step(.8,cos(a*100.));
    }
    vec3 bg=vec3(.025,.047,.083)+vec3(.1,.16,.225)*exp(-abs(far-7.)/4.);
    color=vec4(mix(base,bg,smoothstep(span*1.55,span*3.5+4.,far)),1.);
}"""


class Stage:
    def __init__(self,w,h):
        self.w,self.h = w,h
        c = self.ctx = gl.create_standalone_context(require=330)
        print(c.info['GL_RENDERER'],flush=True)
        self.fbo = c.simple_framebuffer((w,h),components=3,samples=4)
        self.resolved = c.simple_framebuffer((w,h),components=3)
        self.robots = c.program(vertex_shader=VERT, fragment_shader=LIGHT)
        self.floor = c.program(vertex_shader=GROUND,fragment_shader=FLOOR)
        self.plane = c.vertex_array(self.floor, [])
        self.lods = [c.vertex_array(self.robots,[(c.buffer(v),'3f 3f 1f 1f','p','normal','link','mat')],
                                    c.buffer(i)) for v,i in geometry(None)]
        self.tex = c.texture((60,1024),4,dtype='f4')
        self.tex.use()
        self.solos = {i:np.load(WORK/f'solo{i}.npy') for i in [100,500,750,1100]}
        self.worlds = np.load(WORK/'worlds.npy',mmap_mode='r')
        self.ids = np.arange(1024).reshape(32,32)

    def render(self,it,t,az,el,dist,target,shift,hit,rows=32):
        from PIL import Image
        c = self.ctx
        self.fbo.use()
        c.clear(.025,.047,.083)
        c.enable_only(gl.DEPTH_TEST)
        back = np.array([math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)])
        right = np.array([-math.sin(az),math.cos(az),0])
        eye = np.array(target)+dist*back
        camera = np.eye(4)
        camera[:3,:3] = np.array([right,np.cross(back,right),back])
        camera[:3,3] = -camera[:3,:3] @ eye
        f = 1/math.tan(math.radians(18))
        proj = np.array([[f*self.h/self.w,0,-shift,0],[0,f,0,0],[0,0,-1.00012,-.060004],[0,0,-1,0]])
        vp = (proj@camera).T.astype('f4').tobytes()
        for program in (self.floor,self.robots):
            program['vp'].write(vp)
            program['eye'].value = tuple(eye)
            program['hit'].value = hit
        self.floor['span'].value = 46. if not it else 2.1
        self.floor['crowd'].value = not it
        self.plane.render(vertices=3)
        k = min(157,int(t*25+.00001))
        if it:
            raw = self.solos[it][k,None]
        else:
            pick = self.ids[16-rows//2:16+rows//2,-rows:].flatten()
            raw = self.worlds[k,pick]
        n = len(raw)
        arr = np.zeros((n,30,8),dtype='f4')
        arr[:,:,:3] = raw[:,:,:3]
        arr[:,:,4:] = raw[:,:,3:]
        self.tex.write(arr,viewport=(0,0,60,n))
        self.tex.use()
        self.robots['shadow'].value = True
        self.lods[2].render(instances=n)
        self.robots['shadow'].value = False
        self.lods[0 if n<=16 else 1 if n<=100 else 2].render(instances=n)
        c.copy_framebuffer(self.resolved,self.fbo)
        return Image.frombytes('RGB',(self.w,self.h),self.resolved.read(components=3),'raw','RGB',0,-1)
