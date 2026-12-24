"""Offline bundle audit: Python stdlib only, plus FFmpeg when checking videos."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import statistics
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
E = ROOT/"evidence"
DLL = "2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f"
WHEELS = {
    "wheels/dlssnr_pytorch-0.1.0-py3-none-any.whl": "dlssnr",
    "wheels/kabuki_ada_nr-0.1.0-py3-none-any.whl": "ada_nr",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read(name):
    return json.loads((E/name).read_text())


def verify_wheels(root):
    rows = [line.split() for line in (root/"SHA256SUMS").read_text().splitlines()]
    check(len(rows) == len(WHEELS) and {name for _, name in rows} == WHEELS.keys(),
          "expected the two pinned wheels in SHA256SUMS")
    for digest, name in rows:
        path = root/name
        check(not path.is_symlink() and sha(path) == digest, name)
        package = WHEELS[name]
        metadata = path.name.split("-py3-")[0] + ".dist-info/"
        allowed = {metadata + f for f in ("METADATA", "RECORD", "WHEEL",
                                          "entry_points.txt", "top_level.txt")}
        if package == "dlssnr":
            allowed.add(metadata + "licenses/LICENSE")
        with ZipFile(path) as whl:
            names = whl.namelist()
            modules = set(names) - allowed
            check(len(names) == len(set(names)) and allowed <= set(names)
                  and whl.testzip() is None, "invalid wheel: " + name)
            check(f"{package}/__init__.py" in modules and
                  all(n.startswith(package + "/") and n.endswith(".py")
                      and "\\" not in n and ".." not in PurePosixPath(n).parts
                      for n in modules), "unexpected wheel contents: " + name)
            if package == "ada_nr":
                sources = {p.relative_to(root).as_posix() for p in (root/package).rglob("*.py")}
                check(modules == sources, "Kabuki module list differs from source")
                for module in modules:
                    check(whl.read(module) == (root/module).read_bytes(),
                          "wheel/source mismatch: " + module)
        print("verified", name)


def decode(path, expected):
    check(sha(path)==expected,str(path))
    text = subprocess.check_output(["ffmpeg","-v","error","-xerror","-i",str(path),
                                    "-f","framemd5","-"],text=True)
    rows = [line.split(",")[-1] for line in text.splitlines() if line and line[0]!="#"]
    check(len(rows)==len(set(rows))==192, "decoded frames")
    print(path.name,len(rows),"unique frames")


def verify_sword_v2():
    for shot, size, count in (("motion", (720, 1280), 480), ("plate", (1152, 2048), 1)):
        run = read(f"sword-v2-{shot}.json")
        frames = run["frames"]
        check(run["status"] == "complete" and run["network"] == "ht" and
              run["layers"] == 152 and run["dll_sha256"] == DLL and
              run["gpu"] == "NVIDIA GeForce RTX 4090" and run["sm"] == [8, 9] and
              run["mode"] == "temporal" and run["profile"] == "natural" and
              not run["ngx"] and not run["sr"] and len(frames) == count and
              (run["width"], run["height"]) == size, shot)
        for i, frame in enumerate(frames):
            check(frame["index"] == i and frame["file"] == f"{i:04}.png" and
                  frame["input_bits"] == 16 and frame["delta_mae"] > 1e-5 and
                  frame["reset"] == (i == 0) and
                  (frame["history_weight"] == 0 if not i else
                   frame["history_weight"] > 0 and frame["motion_sha256"] and
                   frame["confidence_sha256"]), f"{shot} frame {i}")
        for key in ("input_sha256", "png_sha256", "fp32_sha256"):
            check(len({f[key] for f in frames}) == count, f"{shot}: {key}")
        median = statistics.median(f["render_ms"] for f in (frames[1:] or frames))
        check(median == run["median_render_ms"], f"{shot}: timing")
        print("Sword V2", shot, count, "distinct frames; median ms:", median)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--source", type=Path)
    a = parser.parse_args()
    verify_wheels(ROOT)
    verify_sword_v2()
    check(sha(E/"probe.json")==sha(E/"probe-clean.json"),"clean probe")
    p = read("probe.json")
    check(p["dll_sha256"]==DLL and len(p["frames"])==12 and p["sm"]==[8,9] and
          p["reset_replay_exact"] and p["zero_intensity_exact"] and
          p["final_frame_ablation_mae"]>1e-5 and p["upstream_single_frame_max_8bit"]==0,"probe")
    for profile in ("neutral","balanced","strong","natural","full"):
        t,s = [read(f"trials/{profile}/{mode}/run.json") for mode in ("temporal","single")]
        check(t["controls"]==s["controls"] and len(t["frames"])==len(s["frames"])==12,profile)
        for i,(x,y) in enumerate(zip(t["frames"],s["frames"])):
            check(x["input_sha256"]==y["input_sha256"] and
                  (x["fp32_sha256"]==y["fp32_sha256"])==(i==0),profile)
        scores = [statistics.mean(f["edit_warp_mae_8bit"] for f in r["frames"][1:]) for r in (s,t)]
        print(profile,"single / temporal",*(round(x,5) for x in scores))
    for key in ("png_sha256","input_sha256","fp32_sha256","motion_sha256","confidence_sha256"):
        frames = [read(n)["frames"] for n in ("guard-replay.json","trials/natural/temporal/run.json")]
        x,y = [[f.get(key) for f in sequence] for sequence in frames]
        check(x==y, "clean guard: "+key)
    movie = read("sword-ada-ht.json")
    check(tuple(movie["shots"])==("eye","guard","base","full") and
          not movie["ngx"] and not movie["sr"] and movie["decoded_unique"]==192,"movie")
    frames = []
    for shot,run in movie["shots"].items():
        check(run["dll_sha256"]==DLL and run["sm"]==[8,9] and run["layers"]==152 and
              run["gpu"]=="NVIDIA GeForce RTX 4090" and (run["width"],run["height"])==(720,1280) and
              run["status"]=="complete" and run["mode"]=="temporal" and run["profile"]=="natural"
              and len(run["frames"])==48 and not run["ngx"] and not run["sr"],shot)
        for i,f in enumerate(run["frames"]):
            check(f["index"]==i and f["file"]==f"{i:04}.png" and f["reset"]==(i==0)
                  and f["delta_mae"]>1e-5 and (f["history_weight"]>0)==(i!=0),shot)
            if a.source:
                check(sha(a.source/shot/f["file"])==f["input_sha256"],f["file"])
            frames.append(f)
    for key in ("input_sha256","png_sha256","fp32_sha256"):
        check(len({f[key] for f in frames})==192,key)
    print("192 distinct inputs, FP32 outputs and PNGs; median ms:",
          statistics.median(f["render_ms"] for f in frames if not f["reset"]))
    if a.videos:
        decode(a.videos/"sword-ada-ht.mp4",movie["sha256"])
        decode(a.videos/"sword-ada-ab.mp4","a36e88e82c37ff3548f237b93b6382ee8f7794132f45ff4e812a90ef5d4b389f")
    print("OK")


if __name__=="__main__":
    main()
