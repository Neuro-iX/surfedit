"""Test the generated FreeSurfer re-run script against a fake subject with stub commands.

    python test_rerun.py RECON_ALL_CMD

Every FreeSurfer command in the script is replaced by a stub that logs its
working directory and arguments, and records any path argument whose folder
does not exist (which would mean a wrong working directory or path rewrite).
"""
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import fs_rerun

cmd_file = Path(sys.argv[1]).resolve()
tmp = Path(tempfile.mkdtemp())
SD, FSH, BIN, EDITS = tmp / "subjects", tmp / "fs", tmp / "bin", tmp / "edits"
S = SD / "sub-01"
for d in ("mri", "surf", "label", "stats", "scripts"):
    (S / d).mkdir(parents=True)
for d in ("average", "subjects/fsaverage/label", "bin"):
    (FSH / d).mkdir(parents=True)
BIN.mkdir()
EDITS.mkdir()
for f in ("lh.white", "lh.white.preaparc", "lh.pial.T1", "rh.white", "rh.pial.T1"):
    (S / "surf" / f).write_text("orig " + f)
os.symlink("lh.pial.T1", S / "surf" / "lh.pial")
# no rh.pial: copying a subject folder often loses the ?h.pial -> ?h.pial.T1 link
for f in ("aseg.mgz", "aparc+aseg.mgz", "ribbon.mgz"):
    (S / "mri" / f).write_text("orig")
(S / "label" / "lh.aparc.annot").write_text("orig")
(EDITS / "lh.white.edited").write_text("EDITED white")
(EDITS / "lh.pial.T1.edited").write_text("EDITED pial")

script, steps = fs_rerun.make_rerun_script(
    cmd_file, tmp / "out", {"lh": {"white": EDITS / "lh.white.edited", "pial": EDITS / "lh.pial.T1.edited",
                                   "pial_target": "lh.pial.T1"}})
text = script.read_text()
print(f"script: {len(steps)} steps, {text.count('$RUN ')} commands")
assert subprocess.run(["bash", "-n", str(script)]).returncode == 0

# stubs for every command the script runs
log = tmp / "stub.log"
stub = BIN / "_stub.py"
stub.write_text(f'''#!{sys.executable}
import json, os, sys
name = os.path.basename(sys.argv[0]); args = sys.argv[1:]
bad = [a for a in args if "/" in a and not a.startswith("-")
       and not os.path.isdir(os.path.dirname(os.path.abspath(a.split("#")[0])) or ".")]
with open({str(log)!r}, "a") as f:
    f.write(json.dumps({{"cmd": name, "cwd": os.getcwd(), "args": args, "bad": bad}}) + "\\n")
''')
stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
cmds = sorted({m.group(1) for m in re.finditer(r"\$RUN (\S+)", text)} - {"cp", "mkdir", "ln", '"$PY"'})
for c in cmds:
    os.symlink(stub, BIN / c)
env = dict(os.environ, SUBJECTS_DIR=str(SD), FREESURFER_HOME=str(FSH),
           PATH=f"{BIN}:{os.environ['PATH']}")
r = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
print("exit code", r.returncode)
assert r.returncode == 0, r.stderr[-2000:]

calls = [json.loads(l) for l in log.read_text().splitlines()]
rel = lambda c: os.path.relpath(c["cwd"], S)
print(f"stubbed calls: {len(calls)}")
bad = [c for c in calls if c["bad"]]
for c in bad[:5]:
    print("  BAD PATH:", c["cmd"], rel(c), c["bad"])
assert not bad, "path arguments pointing into missing folders"
assert not any(c["cmd"] == "mris_place_surface" and ("--white" in c["args"] or "--pial" in c["args"])
               for c in calls), "surface placement must not be re-run"
cwd_of = lambda name, pred=lambda c: True: {rel(c) for c in calls if c["cmd"] == name and pred(c)}
checks = {
    "mris_curvature": (cwd_of("mris_curvature"), {"surf"}),
    "mri_label2label --label-cortex": (cwd_of("mri_label2label", lambda c: "--label-cortex" in c["args"]), {"mri"}),
    "mri_label2label (BA labels)": (cwd_of("mri_label2label", lambda c: "--srcsubject" in c["args"]), {"label"}),
    "mri_segstats": (cwd_of("mri_segstats"), {"."}),
    "mri_surf2volseg": (cwd_of("mri_surf2volseg"), {"mri"}),
    "mris_place_surface (maps)": (cwd_of("mris_place_surface"), {"mri"}),
}
for k, (got, want) in checks.items():
    print(f"  {k:32s} runs in {sorted(got)}")
    assert got == want, (k, got)
assert not any("rh" in c["args"] for c in calls if c["cmd"] in ("mris_sphere", "mris_register", "mris_ca_label")), \
    "unedited hemisphere must not be re-run"
assert any(c["cmd"] == "mri_surf2volseg" for c in calls) and any(c["cmd"] == "mris_volmask" for c in calls)
# BA labels: subject name rewritten, fsaverage kept
ba = [c for c in calls if c["cmd"] == "mri_label2label" and "--srcsubject" in c["args"]][0]["args"]
assert ba[ba.index("--srcsubject") + 1] == "fsaverage" and ba[ba.index("--trgsubject") + 1] == "sub-01"
assert (SD / "fsaverage").is_symlink()
# install and backup
assert (S / "surf/lh.white").read_text() == "EDITED white"
assert (S / "surf/lh.white.preaparc").read_text() == "EDITED white"
assert (S / "surf/lh.pial.T1").read_text() == "EDITED pial"
assert (S / "surf/lh.pial").is_symlink() and (S / "surf/lh.pial").read_text() == "EDITED pial"
assert (S / "surf/rh.white").read_text() == "orig rh.white"
bk = sorted(S.glob("surfedit_backup_*"))
assert bk and (bk[0] / "surf/lh.white").read_text() == "orig lh.white"
assert (bk[0] / "mri/aseg.mgz").exists()
print("  installed: lh.white, lh.white.preaparc, lh.pial.T1 (lh.pial symlink kept); rh untouched; backup made")
assert (S / "surf/rh.pial").is_symlink() and os.readlink(S / "surf/rh.pial") == "rh.pial.T1"
print("  missing rh.pial -> rh.pial.T1 link restored")
# resume from a step, reusing the first backup (no new backup, earlier steps skipped)
log.write_text("")
r3 = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                    env=dict(env, BACKUP=str(bk[0]), START_AT="Cortical ribbon mask"))
assert r3.returncode == 0, r3.stderr[-2000:]
calls3 = [json.loads(l) for l in log.read_text().splitlines()]
names3 = [c["cmd"] for c in calls3]
assert "mris_volmask" in names3 and "mris_sphere" not in names3 and "mris_register" not in names3
assert names3[0] == "mris_volmask", names3[:3]
assert sorted(S.glob("surfedit_backup_*")) == bk, "resume must not make a new backup"
assert "reusing backup" in r3.stdout
print(f"  resume from 'Cortical ribbon mask': {len(calls3)} calls, first {names3[0]}, backup reused")
r4 = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                    env=dict(env, START_AT="Cortical ribbon mask"))
assert r4.returncode != 0 and "needs BACKUP" in r4.stderr
r5 = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                    env=dict(env, BACKUP=str(bk[0]), START_AT="No such step"))
assert r5.returncode != 0 and "not found" in r5.stderr
print("  START_AT without BACKUP, and an unknown step, both refused")
# dry run touches nothing
r2 = subprocess.run(["bash", str(script)], env=dict(env, DRY_RUN="1"), capture_output=True, text=True)
assert r2.returncode == 0 and "mris_sphere" in r2.stdout
print("ALL RE-RUN SCRIPT TESTS PASSED")
