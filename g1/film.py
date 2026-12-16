"""Orange Justice • 25 fps cinematic edit from recorded Newton trajectories."""
from film_stage import Stage, WORK, ROOT
import sys, math, functools, time
from PIL import Image, ImageFont, ImageDraw
import imageio_ffmpeg as ff

B = .525
FPS = 25
FRAMES = round(76*B*FPS)
draft = '--draft' in sys.argv
W,H = (800,450) if draft else (1920,1080)
s = W/1920
stage = Stage(W,H)
WHITE = '#f6f5ef'
AMBER = '#ff883d'
ICE = '#b1ccd9'
GREEN = '#84f8d2'
def ease(x):
    x = max(0,min(1,x))
    return x*x*(3-2*x)

@functools.lru_cache(None)
def font(name,size):
    return ImageFont.truetype('C:/Windows/Fonts/'+name+'.ttf',round(size*s))

def frame(i):
    t = i/FPS
    b = t/B
    hit = math.exp(-6*(b%1))
    if b<6:
        p = b/6
        image = stage.render(1100,t+.56,-.55+.91*p,.05+.115*p,2.91+.35*ease(p),(0,0,.77),.43,hit)
    elif b<44:
        j = 0 if b<12 else 1 if b<20 else 2 if b<32 else 3
        start,length = [(6,6),(12,8),(20,12),(32,12)][j]
        it = [100,500,750,1100][j]
        local = t-start*B
        p = local/(length*B)
        limit = [1.02,3.24,5.38,6.3][j]
        down = ease((local-limit+.08)/.63) if j!=3 else 0
        az = [-.32,.37,-.39,.4][j]+[.55,-.75,.74,-.9][j]*p
        image = stage.render(it,local,az,.19+.16*down+.07*math.sin(p*math.pi),
                            3.64-.36*ease(p)+.96*down,(0,0,.72-.25*down),.368,hit)
    elif b<68:
        local = ((b-44)%12)*B
        if b<56:
            p=(b-44)/12
            u=ease((p-.18)/.82)
            dist=3.03*(119/3.03)**u
            target=(27.9*(1-u**3),-.9*(1-u),.76)
            image=stage.render(0,local,-.38+.72*p,.09+.56*u,dist,target,0.,hit,32)
        elif b<60:
            p=(b-56)/4
            image=stage.render(0,local,.42-.43*p,.20,6.9,(27.9,1.8-3.6*p,.83),0.,hit,32)
        elif b<64:
            p=(b-60)/4
            image=stage.render(0,local,.58+.28*p,.57+.27*p,21.+8*p,(9.,-5.+6*p,.68),0.,hit)
        else:
            p=(b-64)/4
            image=stage.render(0,local,.16-.16*p,.91+.42*p,121.-7*p,(0,0,.5),0.,hit)
    else:
        image=Image.new('RGB',(W,H),'#09111c')
    draw=ImageDraw.Draw(image,'RGBA')
    if b<44:
        for x in range(0,round(.52*W),4):
            draw.rectangle((x,0,x+3,H),fill=(4,10,19,int(145*(1-ease(x/(.52*W))))))
    def text(x,y,st,size=32,kind='segoeuib',col=WHITE,anchor='lm'):
        draw.text((round(x*s),round(y*s)),st,font=font(kind,size),fill=col,anchor=anchor)
    def box(x,y,w,h,col):
        draw.rectangle((x*s,y*s,(x+w)*s,(y+h)*s),fill=col)
    def tag(x,y,label):
        box(x,y-11,33,21,AMBER)
        text(x+52,y,label,30,'consolab',ICE)
    if b<6:
        a=ease(b*2)
        x=113-65*(1-a)
        tag(x,123,'UNITREE G1    /    REINFORCEMENT LEARNING')
        text(x,334,'ORANGE',240,'impact',WHITE)
        text(x+38*(1-a),562,'JUSTICE',240,'impact',AMBER)
        text(x,781,'I trained 1,024 robots to dance',56)
        text(x,851,'on my laptop.',56)
        text(x,979,'AMAN VISHWAKARMA     /     RTX 3050',30,'consolab',ICE)
    elif b<44:
        tag(110,103,f'ITERATION   {it:,}')
        text(1810,103,'UNITREE G1     /     PPO',29,'consolab',ICE,'rm')
        x=110-28*(1-ease(local/.3))
        title=['First steps','Staying up','Almost there','Full routine'][j]
        text(x,330,title,111,'impact')
        captions=[('At first, the robot','loses its balance.'),('PPO learns to correct','the joint angles.'),('The robot earns points for','balance and pose matching.'),('The robot stays upright','through the whole loop.')][j]
        for k,line in enumerate(captions):
            text(x,457+k*58,line,42,'seguisb',ICE)
        end = local>=limit and j<3
        color = GREEN if j==3 else AMBER
        text(x,698,f'{min(local,limit):04.2f}',123,'impact',color)
        text(x+268,732,'/ 6.30 s',45,'consolab',ICE)
        box(x,799,542,7,'#455468')
        box(x,799,542*min(local,limit)/6.3,7,color)
        text(x,861,('FALL' if end else 'TRACKING' if j==3 else 'IN MOTION'),28,'consolab',color)
        text(x,980,'SAME STARTING POSE    /    NO RESETS',25,'consolab',ICE)
    elif b<68:
        if b<56:
            if b<51:
                tag(100,94,'ITERATION   1,100')
                text(100,183,'One shared policy',64,'impact')
            else:
                box(0,0,1920,136,(3,10,19,185))
                text(96,66,'1,024 ROBOTS',68,'impact',AMBER)
                text(1818,67,'32 × 32    /    NVIDIA NEWTON',32,'consolab',WHITE,'rm')
        elif b<64:
            box(0,944,1920,136,(3,10,19,190))
            text(100,1009,'1,024 simulated G1s',47,'segoeuib')
            text(1820,1010,'RTX 3050    /    6 GB VRAM',32,'consolab',ICE,'rm')
        else:
            text(86,111,'0',128,'impact',AMBER)
            text(86,224,'FALLS',69,'impact')
            text(1830,94,'6.30 s',54,'impact',WHITE,'rm')
            text(1830,159,'ONE LOOP',29,'consolab',ICE,'rm')
    else:
        tag(109,114,'ORANGE JUSTICE    /    RESULTS')
        text(109,304,'126 OF 128',164,'impact',AMBER)
        text(111,465,'random starts completed the full loop.',66,'segoeuib')
        text(112,580,'1,100 PPO iterations    /    Windows    /    GeForce RTX 3050',38,'seguisb',ICE)
        box(112,691,1696,2,'#3d5166')
        text(112,774,'Windows CUDA adaptation and training by Aman Vishwakarma',39)
        text(112,856,'Based on Matthew Hamilton’s warp-on-metal demo  •  Apache 2.0',32,'seguisb',ICE)
        text(112,928,'“Orange justice” by Coldary on Sketchfab  •  CC BY 4.0  •  Motion retargeted to Unitree G1',32,'seguisb',ICE)
        if b>75:
            box(0,0,1920,1080,(0,0,0,int(ease(b-75)*255)))
    return image

if draft:
    board=Image.new('RGB',(1440,270*6))
    for i,b in enumerate([1,5,7,10,17,19.8,24,31.5,34,41,45,49,53,55.6,58,62,67,70]):
        board.paste(frame(round(b*B*FPS)).resize((480,270)),(i%3*480,i//3*270))
    board.save(WORK/'board.png')
else:
    writer=ff.write_frames(str(WORK/'picture.mp4'),(W,H),fps=FPS,codec='libx264',macro_block_size=2,
        quality=None,output_params=['-preset','veryfast','-crf','16','-threads','5'])
    writer.send(None)
    start=time.perf_counter()
    try:
        for i in range(FRAMES):
            writer.send(frame(i).tobytes())
            if i%50==0:
                print(i, round(time.perf_counter()-start,1),flush=True)
    finally:
        writer.close()
