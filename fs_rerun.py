"""Generate a FreeSurfer re-run script for edited surfaces, from a subject's recon-all.cmd.

After editing ?h.white / ?h.pial with surfedit, everything FreeSurfer derived
from those surfaces is stale: cortex label, smoothwm, inflated, sphere,
sphere.reg, parcellations, curvature, area, thickness, ribbon, aseg/aparc+aseg,
wmparc and all stats. This module reads the subject's own scripts/recon-all.cmd
(exact commands and flags for that FreeSurfer version), keeps the steps from
"CortexLabel" onward, drops the commands that would RE-PLACE the surfaces
(mris_place_surface --white / --pial, mris_make_surfaces), and writes a bash
script that:

  1. copies the original subject to a new subject folder in SUBJECTS_DIR
     (default <subject>_surfedit); the original is never modified,
  2. installs the edited surfaces in the copy (the edited white also goes to
     ?h.white.preaparc, because the sphere chain starts from it in FS 7),
  3. re-runs the kept steps in the copy, for the edited hemispheres, plus the
     both-hemisphere volume and stats steps,
  4. compares the original and new parcellations vertex by vertex
     (compare_parc.py).

It restores a missing ?h.pial -> ?h.pial.T1 link for either hemisphere and
checks that both hemispheres' white and pial exist before running. After a
failure it can resume in the existing copy:
  START_AT="<step name>" bash surfedit_rerun.sh

Steps for a hemisphere that was not edited are skipped. Working directories
are not recorded in recon-all.cmd for most steps, so they come from a table
(FreeSurfer 7 conventions) plus the explicit "cd" lines in the file.

Usage:
  python fs_rerun.py SUBJ/scripts/recon-all.cmd --out DIR \\
      --lh-white lh.white.edited --lh-pial lh.pial.T1.edited [--rh-white ... --rh-pial ...]
Then, where FreeSurfer is installed:
  export SUBJECTS_DIR=...; bash DIR/surfedit_rerun.sh        (DRY_RUN=1 to only print)
"""
from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

WEEKDAY = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
HEADER = re.compile(rf"^#@#\s+(.*?)\s+({WEEKDAY}\s.*)$")
FIRST_STEP = "CortexLabel"
PLACEMENT = re.compile(r"\bmris_place_surface\b.*\s--(white|pial)\b|\bmris_make_surfaces\b")
SKIP_STEPS = ("WhitePreAparc", "WhiteSurfs", "T1PialSurf", "T2PialSurf", "FLAIRPialSurf",
              "PialSurfs", "Pial")
# working directory (relative to the subject) for steps without an explicit "cd"
CWD_RULES = [
    ("Curv .H and .K", "surf"), ("Smooth2", "surf"), ("Inflation2", "surf"),
    ("Sphere", "surf"), ("Surf Reg", "surf"), ("Jacobian white", "surf"),
    ("AvgCurv", "surf"), ("Cortical Parc", "surf"), ("Curvature Stats", "surf"),
    ("Parcellation Stats", "label"), ("BA_exvivo Labels", "label"),
    ("ASeg Stats", "."),
]
VOLUMES = ["aseg.mgz", "aparc+aseg.mgz", "aparc.a2009s+aseg.mgz", "aparc.DKTatlas+aseg.mgz",
           "wmparc.mgz", "ribbon.mgz", "lh.ribbon.mgz", "rh.ribbon.mgz",
           "aseg.presurf.hypos.mgz"]


def parse_cmd(path):
    """List of steps: dict(name, hemi, lines, cd) in file order."""
    steps, cur = [], None
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        m = HEADER.match(line)
        if m:
            name = m.group(1).strip()
            toks = name.split()
            hemi = toks[-1] if toks and toks[-1] in ("lh", "rh") else None
            cur = {"name": name, "base": " ".join(toks[:-1]) if hemi else name,
                   "hemi": hemi, "lines": []}
            steps.append(cur)
            continue
        if cur is None or not line or line.startswith("#"):
            continue
        cur["lines"].append(line)
    return steps


def detect_paths(text):
    """(recorded subject dir, recorded FREESURFER_HOME, FreeSurfer version)."""
    # the subject's own mri/ paths (fsaverage label paths would otherwise dominate)
    subj = Counter(m.group(1) for m in re.finditer(r"(/[^\s;'\"]+?)/mri/", text))
    cands = [p for p, _ in subj.most_common() if Path(p).name != "fsaverage"]
    if not cands:
        subj = Counter(m.group(1) for m in re.finditer(r"(/[^\s;'\"]+?)/(?:surf|label|scripts|stats)/", text))
        cands = [p for p, _ in subj.most_common() if Path(p).name != "fsaverage"]
    fsh = Counter(m.group(1) for m in re.finditer(r"(/[^\s;'\"]+?)/(?:average|bin)/", text))
    subj_dir = cands[0] if cands else None
    fs_home = fsh.most_common(1)[0][0] if fsh else None
    ver = re.search(r"freesurfer-(\d+\.\d+(?:\.\d+)?)", text)
    return subj_dir, fs_home, ver.group(1) if ver else "unknown"


def select_steps(steps, hemis):
    """Steps from CortexLabel on, minus surface placement and unedited hemispheres."""
    start = next((i for i, s in enumerate(steps) if s["name"].startswith(FIRST_STEP)), None)
    if start is None:
        raise ValueError(f"no '{FIRST_STEP}' step found in recon-all.cmd")
    out = []
    for s in steps[start:]:
        if s["base"] in SKIP_STEPS:
            continue
        if s["hemi"] and s["hemi"] not in hemis:
            continue
        out.append(s)
    return out


def default_cwd(step_base):
    for prefix, d in CWD_RULES:
        if step_base.startswith(prefix):
            return d
    return "mri"


def translate(line, subj_dir, fs_home, subject):
    if subj_dir:
        line = line.replace(subj_dir, "$S")
        line = line.replace(str(Path(subj_dir).parent) + "/fsaverage", "$SD/fsaverage")
    if fs_home:
        line = line.replace(fs_home, "$FREESURFER_HOME")
    if subject:
        line = re.sub(rf"(?<![\w./-]){re.escape(subject)}(?![\w./-])", "$SUBJ", line)
    return line


def build_script(cmd_path, edited, edits_dir, subject=None, new_subject=None):
    text = Path(cmd_path).read_text()
    subj_dir, fs_home, ver = detect_paths(text)
    subject = subject or (Path(subj_dir).name if subj_dir else None)
    hemis = sorted(edited)
    steps = select_steps(parse_cmd(cmd_path), hemis)
    L = []
    w = L.append
    new_subject = new_subject or f"{subject}_surfedit"
    w("#!/usr/bin/env bash")
    w("# Re-run FreeSurfer after editing surfaces with surfedit.")
    w(f"# Generated {datetime.now():%Y-%m-%d %H:%M} from {Path(cmd_path).resolve()}")
    w(f"# (FreeSurfer {ver}; recorded subject dir {subj_dir}). Edited hemispheres: {' '.join(hemis)}")
    w("# The original subject is never modified: it is copied to a new subject folder")
    w("# (default <subject>_surfedit), the edited surfaces are installed there, and the")
    w("# derived steps are re-run there. Surface placement is NOT re-run.")
    w("#   DRY_RUN=1 bash surfedit_rerun.sh            only prints the commands")
    w('#   NEW_SUBJ=sub-01_edit1 bash surfedit_rerun.sh  choose the new folder name')
    w('#   START_AT="Cortical ribbon mask" bash surfedit_rerun.sh   resume in an existing copy')
    w("set -euo pipefail")
    w(': "${FREESURFER_HOME:?source FreeSurfer first}"')
    w('SD="${SUBJECTS_DIR:?set SUBJECTS_DIR}"')
    w(f'ORIG_SUBJ="${{SUBJ:-{subject}}}"')
    w(f'NEW_SUBJ="${{NEW_SUBJ:-{new_subject}}}"')
    w('ORIG="$SD/$ORIG_SUBJ"')
    w('S="$SD/$NEW_SUBJ"')
    w('SUBJ="$NEW_SUBJ"          # every command below works on the new copy')
    w(f'EDITS="${{EDITS:-{Path(edits_dir).resolve()}}}"')
    w('HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"')
    w('RUN=""; CD="cd"; if [ "${DRY_RUN:-0}" = 1 ]; then RUN="echo"; CD=":"; fi   # dry run: print only')
    w('START_AT="${START_AT:-}"')
    w('[ -d "$ORIG/surf" ] || { echo "no subject at $ORIG" >&2; exit 1; }')
    w('[ "$ORIG" != "$S" ] || { echo "NEW_SUBJ must differ from the original subject" >&2; exit 1; }')
    w('export SUBJECTS_DIR="$SD"')
    w("")
    w("# 1. copy the original subject to the new folder (never modify the original)")
    w('if [ -d "$S" ]; then')
    w('  if [ -z "$START_AT" ]; then')
    w("    echo \"$S already exists. Resume with START_AT='<step name>', choose another NEW_SUBJ, or remove it.\" >&2")
    w("    exit 1")
    w("  fi")
    w('  echo "resuming in existing copy: $S"')
    w("else")
    w('  echo "copying $ORIG -> $S"')
    w('  $RUN cp -a "$ORIG" "$S"')
    w('  $RUN rm -rf "$S"/surfedit_backup_*     # backups made by older versions of this script')
    w("fi")
    w("")
    w("# 2. install the edited surfaces in the copy")
    for h in hemis:
        e = edited[h]
        wn, pn = Path(e["white"]).name, Path(e["pial"]).name
        pial_target = Path(e["pial_target"]).name
        w(f'$RUN cp "$EDITS/{wn}" "$S/surf/{h}.white"')
        w(f'$RUN cp "$EDITS/{wn}" "$S/surf/{h}.white.preaparc"   # the sphere chain starts here')
        w(f'$RUN rm -f "$S/surf/{pial_target}"   # replace the file itself, never write through a link')
        w(f'$RUN cp "$EDITS/{pn}" "$S/surf/{pial_target}"')
        if pial_target != f"{h}.pial":
            w(f'if [ ! -L "$S/surf/{h}.pial" ]; then $RUN rm -f "$S/surf/{h}.pial"; '
              f'$RUN cp "$EDITS/{pn}" "$S/surf/{h}.pial"; fi')
        else:
            w(f'if [ -e "$S/surf/{h}.pial.T1" ]; then $RUN rm -f "$S/surf/{h}.pial.T1"; '
              f'$RUN cp "$EDITS/{pn}" "$S/surf/{h}.pial.T1"; fi')
    w("")
    w("# both hemispheres need ?h.pial (normally a symlink to ?h.pial.T1; copying a")
    w("# subject folder often loses symlinks), and the steps below read these files")
    w("for h in lh rh; do")
    w('  if [ ! -e "$S/surf/$h.pial" ] && [ -e "$S/surf/$h.pial.T1" ]; then')
    w('    echo "restoring missing link $h.pial -> $h.pial.T1"')
    w('    ( $CD "$S/surf" && $RUN ln -s "$h.pial.T1" "$h.pial" )')
    w("  fi")
    w("done")
    w('if [ "${DRY_RUN:-0}" != 1 ]; then')
    w("  missing=0")
    w("  for f in lh.white lh.pial rh.white rh.pial; do")
    w('    [ -e "$S/surf/$f" ] || { echo "missing: $S/surf/$f" >&2; missing=1; }')
    w("  done")
    w('  [ "$missing" = 0 ] || exit 1')
    w("fi")
    w("")
    w("# 3. re-run the derived steps (commands from recon-all.cmd)")
    w('STARTED=1; [ -n "$START_AT" ] && STARTED=0')
    w('step() { if [ "$STARTED" = 0 ] && [ "$1" = "$START_AT" ]; then STARTED=1; fi; '
      '[ "$STARTED" = 1 ] && echo "#@# $1"; [ "$STARTED" = 1 ]; }')
    for s in steps:
        cwd = default_cwd(s["base"])
        w(f'if step "{s["name"]}"; then')
        for line in s["lines"]:
            if line.startswith("INFO:") or "log file is" in line:
                continue
            if line.startswith("cd ") and ";" not in line:
                tgt = translate(line[3:].strip(), subj_dir, fs_home, subject)
                cwd = tgt.replace("$S/", "").replace("$S", ".")
                continue
            if line.startswith("cd ") and "ln -s" in line and "fsaverage" in line:
                w('  [ -e "$SD/fsaverage" ] || $RUN ln -s "$FREESURFER_HOME/subjects/fsaverage" "$SD/fsaverage"')
                continue
            if PLACEMENT.search(line):
                w(f"  # skipped (surface placement): {translate(line, subj_dir, fs_home, subject)}")
                continue
            cmd = translate(line, subj_dir, fs_home, subject)
            d = cwd
            toks = cmd.split()
            if any(re.match(r"^(mri|stats|surf|label)/", t) for t in toks):
                d = "."                      # paths relative to the subject directory
            m = re.search(r"\bmris_label2annot\b", cmd)
            if m:
                # mris_label2annot refuses to overwrite; the copy holds the old annot
                a = re.search(r"--a\s+(\S+)", cmd)
                hm = re.search(r"--hemi\s+(\S+)", cmd)
                if a and hm:
                    w(f'  $RUN rm -f "$S/label/{hm.group(1)}.{a.group(1)}.annot"')
            w(f'  ( $CD "$S/{d}" && $RUN {cmd} )')
        w("fi")
    w('if [ "$STARTED" = 0 ]; then echo "START_AT step not found: $START_AT" >&2; exit 1; fi')
    w("")
    w("# 4. compare old and new parcellations")
    w('PY="$(command -v fspython || command -v python3 || true)"')
    for h in hemis:
        w(f'if [ -n "$PY" ] && [ -e "$ORIG/label/{h}.aparc.annot" ]; then')
        w(f'  $RUN "$PY" "$HERE/compare_parc.py" "$ORIG/label/{h}.aparc.annot" "$S/label/{h}.aparc.annot" '
          f'| tee "$S/stats/{h}.surfedit_parc_change.txt" || true')
        w("fi")
    w('echo "done. edited subject: $S (original untouched: $ORIG)"')
    return "\n".join(L) + "\n", steps


COMPARE = '''"""Compare two parcellations (.annot) of the same subject, vertex by vertex.

Usage: python compare_parc.py OLD.annot NEW.annot
"""
import sys
import numpy as np
from nibabel.freesurfer import read_annot

old_l, _, names = read_annot(sys.argv[1])
new_l, _, names2 = read_annot(sys.argv[2])
assert len(old_l) == len(new_l), "different vertex counts"
changed = old_l != new_l
print(f"vertices: {len(old_l)}; label changed at {changed.sum()} ({100 * changed.mean():.2f}%)")
print(f"{'region':32s} {'old':>7s} {'new':>7s} {'dice':>6s}")
for k in np.union1d(np.unique(old_l), np.unique(new_l)):
    a, b = old_l == k, new_l == k
    if a.sum() + b.sum() == 0:
        continue
    dice = 2 * (a & b).sum() / (a.sum() + b.sum())
    name = names[k].decode() if 0 <= k < len(names) else "(unlabelled)"
    print(f"{name:32s} {a.sum():7d} {b.sum():7d} {dice:6.3f}")
'''


def make_rerun_script(cmd_path, out_dir, edited, subject=None, new_subject=None):
    """edited: {hemi: {"white": path, "pial": path, "pial_target": original pial name}}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    edits_dir = Path(next(iter(edited.values()))["white"]).parent
    script, steps = build_script(cmd_path, edited, edits_dir, subject, new_subject)
    p = out / "surfedit_rerun.sh"
    p.write_text(script)
    p.chmod(0o755)
    (out / "compare_parc.py").write_text(COMPARE)
    return p, steps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recon_cmd")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subject", default=None, help="original subject name (default: from recon-all.cmd)")
    ap.add_argument("--new-subject", default=None,
                    help="name of the new subject folder (default: <subject>_surfedit)")
    for h in ("lh", "rh"):
        ap.add_argument(f"--{h}-white")
        ap.add_argument(f"--{h}-pial")
        ap.add_argument(f"--{h}-pial-target", default=None,
                        help=f"surface file the edited pial replaces (default {h}.pial.T1 "
                             f"if the edited file name contains 'pial.T1', else {h}.pial)")
    a = ap.parse_args(argv)
    edited = {}
    for h in ("lh", "rh"):
        wh, pi = getattr(a, f"{h}_white"), getattr(a, f"{h}_pial")
        if wh and pi:
            tgt = getattr(a, f"{h}_pial_target") or (f"{h}.pial.T1" if "pial.T1" in Path(pi).name
                                                     else f"{h}.pial")
            edited[h] = {"white": wh, "pial": pi, "pial_target": tgt}
    if not edited:
        ap.error("give --lh-white/--lh-pial and/or --rh-white/--rh-pial")
    p, steps = make_rerun_script(a.recon_cmd, a.out, edited, a.subject, a.new_subject)
    print(f"wrote {p} ({len(steps)} steps)")


if __name__ == "__main__":
    main()
