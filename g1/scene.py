"""OpenGL 3.3 instanced robot meshes, floor and control overlay."""
import math
import moderngl as gl
import numpy as np
from view_mesh import geometry

VERT = """#version 330
uniform mat4 vp;
uniform sampler2D poses;
uniform bool shadow;
in vec3 p; in vec3 normal; in float link; in float mat;
out vec3 N; out vec3 P; flat out int material;
vec3 rotate(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
void main(){
    ivec2 a=ivec2(2*int(link),gl_InstanceID);
    vec4 q=texelFetch(poses,a+ivec2(1,0),0);
    P=rotate(q,p)+texelFetch(poses,a,0).xyz;
    N=rotate(q,normal);
    material=int(mat);
    if(shadow){P.xy+=P.z*vec2(-.43,.32); P.z=.002;}
    gl_Position=vp*vec4(P,1);
}"""
FRAG = """#version 330
in vec3 N; in vec3 P; flat in int material;
uniform vec3 eye; uniform bool shadow;
out vec4 color;
void main(){
    if(shadow){color=vec4(.034,.051,.079,1);return;}
    vec3 n=normalize(N), v=normalize(eye-P), l=normalize(vec3(.43,-.32,1));
    vec3 base=material==0?vec3(.87,.91,.96):(material==1?vec3(.14,.175,.23):vec3(1.,.34,.07));
    float diff=max(0.,dot(n,l)), spec=pow(max(0.,dot(n,normalize(l+v))),40.);
    float rim=pow(1.-abs(dot(v,n)),3.);
    vec3 lit=base*(.37+.68*diff+.15*n.z)+vec3(.44)*spec+
             vec3(.26,.55,.77)*rim*.63+vec3(.25,.32,.48)*max(0.,-n.x)*.5;
    color=vec4(lit,1);
}"""
GROUND = """#version 330
uniform mat4 vp;
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*600.-300.;
    gl_Position=vp*vec4(uv,0,1);
}"""
FLOOR = """#version 330
in vec2 uv; out vec4 color;
uniform vec3 eye; uniform float span;
void main(){
    float d=length(uv-eye.xy);
    vec2 grid=abs(fract(uv/1.9+.5)-.5)/max(fwidth(uv/1.9),vec2(.0001));
    float lines=1.-min(min(grid.x,grid.y),1.);
    float pool=exp(-dot(uv,uv)/(span*span*1.5));
    vec3 base=mix(vec3(.055,.082,.135),vec3(.19,.245,.316),pool);
    base+=lines*vec3(.063,.09,.12);
    color=vec4(mix(base,vec3(.043,.061,.099),smoothstep(span*2.,span*9.+8.,d)),1.);
}"""
SCREEN = """#version 330
out vec2 uv;
void main(){
    vec2 a=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    uv=vec2(a.x,1.-a.y); gl_Position=vec4(a*2.-1.,0,1);
}"""
OVERLAY = """#version 330
uniform sampler2D hud; in vec2 uv; out vec4 color;
void main(){color=texture(hud,uv);}
"""


class Scene:
    def __init__(self, visuals):
        c = self.ctx = gl.create_context(require=330)
        print("OpenGL:", c.info["GL_RENDERER"], flush=True)
        self.robot = c.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.ground = c.program(vertex_shader=GROUND, fragment_shader=FLOOR)
        ui = c.program(vertex_shader=SCREEN, fragment_shader=OVERLAY)
        self.floor = c.vertex_array(self.ground, [])
        self.quad = c.vertex_array(ui, [])
        self.meshes = [c.vertex_array(self.robot, [(c.buffer(v), '3f 3f 1f 1f','p','normal','link','mat')],
                                      c.buffer(i)) for v,i in geometry(visuals)]
        self.poses = c.texture((60,1024),4,dtype='f4')
        self.hud = None

    def draw(self, size, view, poses, hud):
        c = self.ctx
        w,h = size
        c.viewport = (0,0,w,h)
        c.clear(.043,.061,.099)
        c.enable_only(gl.DEPTH_TEST)
        az, el, distance, center = view
        back = np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
        right = np.array([-math.sin(az),math.cos(az),0])
        eye = center + back*distance
        camera = np.eye(4)
        camera[:3,:3] = np.array([right,np.cross(back,right),back])
        camera[:3,3] = -camera[:3,:3] @ eye
        focal = 1/math.tan(math.radians(19))
        proj = np.array([[focal*h/w,0,0,0],[0,focal,0,0],[0,0,-1.00012,-.060004],[0,0,-1,0]])
        vp = (proj @ camera).T.astype("f4").tobytes()
        for shader in (self.ground,self.robot):
            shader["vp"].write(vp)
            shader["eye"].value = tuple(eye)
        count = len(poses)
        self.ground['span'].value = 1.4*math.sqrt(count)+1.
        self.floor.render(vertices=3)
        self.poses.write(poses,viewport=(0,0,60,count))
        self.poses.use()
        mesh = self.meshes[0 if count<=9 else 1 if count<=64 else 2]
        self.robot['shadow'].value = True
        self.meshes[2].render(instances=count)
        self.robot['shadow'].value = False
        mesh.render(instances=count)
        if hud is not None:
            if self.hud is None or self.hud.size != size:
                if self.hud is not None:
                    self.hud.release()
                self.hud = c.texture(size,4)
            self.hud.write(hud)
        c.enable_only(gl.BLEND)
        c.blend_func = gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
        self.hud.use()
        self.quad.render(vertices=3)
