"""Original electronic score and stereo sound design at 48 kHz."""
import math, wave
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfilt

work=Path(__file__).parent/'out'/'film'
sr=48000
beat=.525
rng=np.random.default_rng(1122)
mix=np.zeros((int(40.1*sr),2))
tau=2*np.pi

def time(d):
    return np.arange(round(sr*d))/sr

def add(b,x,vol,pan=0.):
    k=round(b*beat*sr)
    n=min(len(x),len(mix)-k)
    if n<=0:
        return
    mix[k:k+n]+=x[:n,None]*vol*np.array([math.sqrt(1-pan),math.sqrt(1+pan)])

def noise(t,band):
    s=sosfilt(butter(2,band,btype='bandpass',fs=sr,output='sos'),rng.normal(size=len(t)))
    return s/(s.std()+1e-6)

def hz(m):
    return 440*2**((m-69)/12)

def kick(b,gain=1):
    t=time(.47)
    x=np.sin(tau*(47*t+2.85*(1-np.exp(-t*46))))*np.exp(-8.7*t)
    add(b,np.tanh(1.6*x)+noise(t,[3000,8000])*.12*np.exp(-t*250),.57*gain)

def pad(b,notes,duration,v):
    t=time(beat*duration)
    env=(1-np.exp(-t*8))*np.minimum(1,(t[-1]-t)*3)*(.75-.25*np.cos(tau*t/beat))
    for m in notes:
        for det,pan in [(-.003,-.74),(.003,.74)]:
            f=hz(m)*(1+det)
            add(b,env*(np.sin(tau*f*t)+.26*np.sin(tau*2*f*t)),v,pan)

def pluck(b,note,v,pan):
    t=time(.77)
    a=tau*hz(note)*t
    x=np.sin(a+.83*np.sin(2*a)*np.exp(-12*t))+.21*np.sin(a*3)
    x*=np.exp(-7*t)*(1-np.exp(-330*t))
    for shift,scale,p in [(0,1,pan),(.75,.32,-.72),(1.5,.17,.71)]:
        add(b+shift,x,v*scale,p)

def bass(b,m,d):
    t=time(d*beat)
    a=tau*hz(m)*t
    env=np.minimum(1,t*62)*np.minimum(1,(t[-1]-t)*25)*(.92-.37*np.cos(tau*(t/beat+b)))
    x=np.sin(a)+.43*np.sin(2*a+.17)+.19*np.sin(3*a+.24)
    add(b,np.tanh(x*1.35)*env,.31)

def crash(b):
    t=time(1.7)
    add(b,noise(t,[6000,14500])*np.exp(-t*4),.115,.25)
    add(b,np.sin(tau*(35*t+3*(1-np.exp(-t*13))))*np.exp(-3*t),.43)

def rise(b,d):
    t=time(d*beat)
    u=t/t[-1]
    for p in [-.75,.75]:
        add(b-d,noise(t,[1050,8000])*u**3*.083+np.sin(tau*(170*t+130*t*u))*u**4*.027,1,p)

for k in [0,12,20,32,44,56,64,68]:
    crash(k)
    if k:
        rise(k,1.5 if k!=44 else 3.5)
for b in [6+1.02/beat,12+3.24/beat,20+5.38/beat]:
    t=time(.48)
    add(b,(noise(t,[180,2400])*.27+np.sin(tau*(61*t+1.6*(1-np.exp(-47*t)))))*np.exp(-t*12),.52)
    for off in [0,.087,.16]:
        add(b+off,noise(t,[1700,5300])*np.exp(-t*53),.13,-.27)
chords=[(26,[50,57,60,65]),(22,[46,53,57,62]),(29,[53,57,60,65]),(24,[48,55,60,64])]
for b in range(0,68,4):
    root,notes=chords[(b//4)%4]
    pad(b,notes,4.5,.022 if b>=12 else .029)
    for shift,d in [(0,.84),(1.5,.4),(2,.72),(3.25,.57)]:
        if b+shift<6 or 12<=b+shift<67.5:
            bass(b+shift,root+12*(shift==3.25),d)
    for off,degree in [(0,2),(.75,1),(1.5,3),(2.5,2),(3.25,0)]:
        if b<6 or b>=16:
            pluck(b+off,notes[degree]+12,.088 if b<44 else .118,.24*(-1)**degree)
for b in range(68):
    if b in [5,9,10,11,19,31,43]:
        continue
    if b<6 or b>=12 or b in [6,8]:
        kick(b,.82 if b<32 else 1)
    if b%2 and b>=12:
        t=time(.29)
        env=np.exp(-19*t)+.42*np.exp(-((t-.021)/.006)**2)
        add(b,noise(t,[950,7700])*env*.14+np.sin(tau*185*t)*np.exp(-35*t)*.19,1)
    if b>=12 or b<5:
        for off in ([0,.25,.5,.75] if b>=32 else [0,.5]):
            t=time(.17)
            add(b+off,noise(t,[7500,15500])*np.exp(-t*(26 if off==.5 else 90)),
                .075 if off==.5 else .036,.4 if off else -.3)
for b in [30,42,54,62]:
    for j in range(8):
        t=time(.11)
        add(b+.25*j,noise(t,[600,4700])*np.exp(-32*t),.035+j*.011,-.45+j*.12)
pad(68,[50,57,60,65,69],7.7,.034)
bass(68,26,3.8)
for j,m in enumerate([77,72,69,65,62]):
    pluck(68+j*.75,m,.14,.3*(-1)**j)
mix=np.tanh(mix*1.28)*.91
mix*=np.minimum(1,np.maximum(0,(39.85-np.arange(len(mix))/sr)/1.45))[:,None]
with wave.open(str(work/'score.wav'),'wb') as out:
    out.setparams((2,2,sr,0,'NONE','NONE'))
    out.writeframes((mix*32767).astype('<i2').tobytes())
