"""Lossless-source A/B review, labels outside the frames."""
import argparse
import json
from pathlib import Path
import subprocess
from conform import SHOTS, check, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("runs",type=Path)
    p.add_argument("profile")
    p.add_argument("movie",type=Path)
    a = p.parse_args()
    _,paths = check(a.source,a.runs,a.profile)
    args = ["ffmpeg","-hide_banner","-loglevel","error","-xerror","-nostdin","-n",
            "-filter_complex_threads","2"]
    graph = ""
    for i,(name,folder) in enumerate(zip(SHOTS,paths)):
        for inp in (a.source/name,folder):
            args.extend(["-threads","1","-framerate","24","-start_number","0","-i",str(inp/"%04d.png")])
        graph += f"[{2*i}:v][{2*i+1}:v]hstack=inputs=2,trim=end_frame=48,setpts=PTS-STARTPTS[v{i}];"
    graph += ("[v0][v1][v2][v3]concat=n=4:v=1:a=0,scale=out_color_matrix=bt709:out_range=tv,"
              "setsar=1,format=yuv420p,pad=1440:1352:0:72:color=0x111313,"
              "drawtext=font=DejaVuSans:text='01    /    Cycles':fontsize=27:fontcolor=0xECECE8:x=32:y=22,"
              "drawtext=font=DejaVuSans:text='02    /    HT Temporal     +     RTX 4090':"
              "fontsize=27:fontcolor=0xEEE2C4:x=752:y=22[out]")
    args.extend(["-filter_complex",graph,"-map","[out]","-an","-c:v","libx264","-threads","5",
                 "-crf","14","-preset","medium","-g","48","-colorspace","bt709","-color_range","tv",
                 "-color_primaries","bt709","-color_trc","bt709","-movflags","+faststart",
                 "-metadata","comment=Cycles vs independent HT CUDA implementation; no NGX or SR",str(a.movie)])
    subprocess.run(args,check=True)
    stream, = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_streams",
                                                  "-of","json",str(a.movie)]))["streams"]
    if (int(stream["nb_read_frames"])!=192 or float(stream["duration"])!=8.0 or
            (stream["width"],stream["height"])!=(1440,1352)):
        raise ValueError("bad A/B stream")
    print(sha(a.movie))


if __name__=="__main__":
    main()
