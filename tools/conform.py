"""Check per-frame provenance, then conform four 2-second shots without grading."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

SHOTS = ("eye","guard","base","full")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(source,runs,profile):
    paths, shots, seen, originals = [], {}, set(), set()
    for shot in SHOTS:
        folder = runs/shot/profile/"temporal"
        run = json.loads((folder/"run.json").read_text())
        expected = dict(backend="dlssnr-pytorch+kabuki-ht",ngx=False,sr=False,network="ht",
                        layers=152, width=720,height=1280,status="complete",mode="temporal",
                        shot=shot,profile=profile,sm=[8,9],gpu="NVIDIA GeForce RTX 4090",
                        dll_sha256="2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f")
        if any(run[k]!=v for k,v in expected.items()) or len(run["frames"])!=48:
            raise ValueError(f"invalid run: {shot}")
        if shots and any(run[k]!=shots[SHOTS[0]][k] for k in
                         ("controls","torch","cuda","version","upstream","blend_scale")):
            raise ValueError("different runtime or controls")
        for i,frame in enumerate(run["frames"]):
            name = f"{i:04}.png"
            digest = sha(folder/name)
            original = sha(source/shot/name)
            weight = frame["history_weight"]
            if (frame["index"]!=i or frame["file"]!=name or frame["reset"]!=(i==0) or
                    frame["input_bits"]!=16 or original!=frame["input_sha256"] or
                    not 1e-5 < frame["delta_mae"] < .25 or digest in seen or original in originals or
                    digest==original or digest!=frame["png_sha256"] or (not i and weight!=0) or
                    (i and (not 0<weight<=run["blend_scale"] or "confidence_sha256" not in frame))):
                raise ValueError(f"frame mismatch: {shot}/{i}")
            seen.add(digest)
            originals.add(original)
        shots[shot] = run
        paths.append(folder)
    return shots,paths


def verify(path):
    stream, = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-show_streams","-of","json",str(path)]))["streams"]
    expected = dict(width=720,height=1280,codec_name="h264",avg_frame_rate="24/1",
                    pix_fmt="yuv420p",color_space="bt709")
    if any(stream[k]!=v for k,v in expected.items()) or float(stream["duration"])!=8.0:
        raise ValueError("invalid video stream")
    hashes = set()
    with subprocess.Popen(["ffmpeg","-v","error","-xerror","-i",str(path),"-pix_fmt","gray",
                           "-f","rawvideo","-"],stdout=subprocess.PIPE) as p:
        for i in range(192):
            buf = p.stdout.read(720*1280)
            key = hashlib.sha256(buf).digest()
            if len(buf)!=720*1280 or key in hashes or max(buf)-min(buf)<32:
                raise ValueError(f"missing, blank or duplicate decoded frame {i}")
            hashes.add(key)
        if p.stdout.read(1) or p.wait():
            raise ValueError("decode failed")
    return len(hashes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("runs",type=Path)
    p.add_argument("profile")
    p.add_argument("movie",type=Path)
    a = p.parse_args()
    manifest = a.movie.with_suffix(".json")
    if a.movie.suffix!=".mp4" or a.movie.exists() or manifest.exists():
        p.error("expected a new .mp4 path")
    shots,paths = check(a.source,a.runs,a.profile)
    with tempfile.TemporaryDirectory(dir=a.movie.parent) as td:
        dst = Path(td)/a.movie.name
        args = ["ffmpeg","-v","error","-nostdin","-xerror","-n","-filter_complex_threads","2"]
        for folder in paths:
            args.extend(["-threads","2","-framerate","24","-start_number","0","-i",str(folder/"%04d.png")])
        graph = "".join(f"[{i}:v]trim=end_frame=48,setpts=PTS-STARTPTS[v{i}];" for i in range(4))
        graph += ("[v0][v1][v2][v3]concat=n=4:v=1:a=0,"
                  "scale=out_color_matrix=bt709:out_range=tv,setsar=1,format=yuv420p[out]")
        args.extend(["-filter_complex",graph,"-map","[out]","-an","-c:v","libx264","-threads","5",
                     "-crf","13","-preset","slow","-g","48","-colorspace","bt709","-color_range","tv",
                     "-color_primaries","bt709","-color_trc","bt709","-movflags","+faststart",
                     "-metadata","comment=Kabuki | independent HT temporal CUDA renderer | 1x | no NGX, SR or interpolation",
                     str(dst)])
        subprocess.run(args,check=True)
        result = dict(ngx=False,sr=False,backend="dlssnr-pytorch+kabuki-ht",fps=24,shots=shots,
                      decoded_unique=verify(dst),sha256=sha(dst))
        manifest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        dst.rename(a.movie)
        print("verified",result["decoded_unique"],result["sha256"])


if __name__ == "__main__":
    main()
