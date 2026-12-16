from pathlib import Path
import imageio_ffmpeg as ff
import subprocess

out=Path(__file__).parent/'out'
work=out/'film'
movie=out/'Orange Justice - From Falls to 1024.mp4'
cmd=[ff.get_ffmpeg_exe(),'-hide_banner','-y']
subprocess.run(cmd+['-loglevel','error','-i',str(work/'picture.mp4'),'-i',str(work/'score.wav'),
    '-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','256k','-ar','48000',
    '-af','loudnorm=I=-14:TP=-1.5:LRA=9','-t','39.92','-movflags','+faststart',
    '-metadata','title=Orange Justice | From Falls to 1,024',
    '-metadata','artist=Aman Vishwakarma',
    '-metadata','comment=Motion retargeted from Orange justice by Coldary https://sketchfab.com/3d-models/orange-justice-31b3596641af4e238c1491c450cc6df5 under https://creativecommons.org/licenses/by/4.0/ . Adapted from https://github.com/matthewhamilton3141/warp-on-metal',
    str(movie)],check=True)
subprocess.run(cmd+['-loglevel','error','-i',str(movie),'-frames:v','1','-vf',
    "select='eq(n,24)+eq(n,110)+eq(n,211)+eq(n,386)+eq(n,533)+eq(n,625)+eq(n,721)+eq(n,877)+eq(n,931)',scale=480:270,tile=3x3",
    str(work/'final.png')],check=True)
print(ff.count_frames_and_secs(str(movie)),movie.stat().st_size)
