"""Old and new rigkit on characters already made: what a code change does to
each of them, layer by layer and pose by pose (rule 99).

  python -m rigkit.regress layers OUT 素材/角色 ... [--old REV] [--pad-top 90]
  python -m rigkit.regress rig OUT 角色/x/character.json ... [--old REV]

--old: a folder holding the older rigkit/, or a git revision of this skill
(default HEAD, the last commit); the new side is this rigkit.

layers: split -> seethrough split -> extras (when the art folder has
  R0-rest.png), old and new, each into OUT/old|new/<角色>/, from the
  See-through output already in the art folder (never run again). Compares
  every layer in what shows (colour times alpha, and alpha).
rig: the character's prepared meshes moved by the old and the new rig and
  drawn by rigcheck's renderer in the head box (no build): rest, the mouth
  open and in its forms, the eyes, turns. Compares pose by pose.

Prints what differs and, for each, saves old | new | difference (red),
enlarged without smoothing, to OUT/对比/<角色>/. What is the same is not drawn:
look only at those. Takes seconds a character for layers, a minute or two
for rig.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, tarfile, io
from pathlib import Path
import numpy as np
from PIL import Image

SKILL = Path(__file__).resolve().parent.parent
LAYER_TOL = 24     # 0-255: a layer pixel off by more than this in what shows counts
POSE_TOL = 40      # 0-255: a rendered pixel off by more than this counts (as rigcheck)
SHEET_W = 1200     # px: a comparison is enlarged up to 3x while it fits this wide

_E = lambda o, **k: dict(ParamEyeLOpen=o, ParamEyeROpen=o, **k)
POSES = ([('静止', {})]
         + [(f'张嘴{o} 嘴形{f:+g}', {'ParamMouthOpenY': o, 'ParamMouthForm': f})
            for o in (.12, .15, .2, .3, .6, 1.) for f in (-1., 0., 1.)]
         + [('张嘴0.6 嘴形-0.5', {'ParamMouthOpenY': .6, 'ParamMouthForm': -.5})]
         + [('半闭眼', _E(.5)), ('闭眼', _E(0)), ('笑眼', _E(0, ParamEyeSmile=1)),
            ('转头左', {'ParamAngleX': -30}), ('转头右', {'ParamAngleX': 30}),
            ('抬头', {'ParamAngleY': 30}), ('低头', {'ParamAngleY': -30}),
            ('歪头', {'ParamAngleZ': 30}), ('转头右 张嘴', {'ParamAngleX': 30, 'ParamMouthOpenY': .6})])

# runs under the old or the new rigkit (PYTHONPATH): the rig as rigcheck makes it
WORKER = r'''
import json, sys
import numpy as np
from PIL import Image
from rigkit.config import Character
from rigkit import parts, cheek
from rigkit.rigcheck import Keyed, rig_render
char_path, poses, out = sys.argv[1:4]
char = Character(char_path)
meshes = char.meshes()['meshes']
level = (char.get('turn') or {}).get('level', parts.DEFAULT_LEVEL)
gain = {k: v*cheek.SOFT_GAIN for k, v in cheek.GAIN.items()}
rig = Keyed(parts.PartRig(char, [m['name'] for m in meshes], meshes, gain=gain, **parts.LEVELS[level]))
tex = np.asarray(Image.open(char.prepared/'texture_00.png').convert('RGBA'), np.float32)/255
f = char['head']['face']; W = f['rx']; cx, cy = f['centre']
box = (int(cx-1.5*W), int(cy-1.3*W), int(cx+1.5*W), int(cy+1.3*W))
for i, (name, p) in enumerate(json.loads(open(poses).read())):
    rig_render(meshes, tex, rig, p, box).save(f'{out}/{i:02d}.png')
'''


def old_code(rev, out):
    """A folder holding the old rigkit: rev itself when it is one, else rev
    exported from this skill's git history into out."""
    if Path(rev).is_dir() and (Path(rev)/'rigkit').is_dir():
        return Path(rev).resolve()
    dest = out/'旧代码'
    shutil.rmtree(dest, ignore_errors=True)
    try:
        tar = subprocess.run(['git', '-C', str(SKILL), 'archive', rev, 'rigkit'], capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise SystemExit(f'取不到旧代码 {rev}：{getattr(e, "stderr", b"").decode().strip() or e}。'
                         '用 --old 指向一个含 rigkit/ 的文件夹')
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        try:
            t.extractall(dest, filter='data')
        except TypeError:          # Python before 3.11.4: no filter argument
            t.extractall(dest)
    return dest


def py(code_dir, args, log_file=None, cwd=None):
    env = {**os.environ, 'PYTHONPATH': str(code_dir)}
    with open(log_file, 'w') if log_file else open(os.devnull, 'w') as f:
        r = subprocess.run([sys.executable]+args, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=cwd)
    return r.returncode


def sheet(a, b, d, out):
    """old | new | difference, cropped to what differs, enlarged."""
    ys, xs = np.nonzero(d)
    y0, x0 = max(ys.min()-12, 0), max(xs.min()-12, 0)
    y1, x1 = min(ys.max()+13, a.shape[0]), min(xs.max()+13, a.shape[1])
    a, b, d = a[y0:y1, x0:x1], b[y0:y1, x0:x1], d[y0:y1, x0:x1]
    red = (b*.4+255*.6).astype(np.uint8)
    red[d] = [230, 0, 0]
    gap = np.full((a.shape[0], 4, 3), 255, np.uint8)
    s = np.concatenate([a, gap, b, gap, red], 1)
    k = max(1, min(3, SHEET_W//s.shape[1]))
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(s).resize((s.shape[1]*k, s.shape[0]*k), Image.NEAREST).save(out)
    return (int(x0), int(y0), int(x1), int(y1))


def flat(rgba):
    """A layer as it shows on grey, and what shows of it (premultiplied)."""
    x = rgba.astype(np.float32)
    al = x[..., 3:4]/255
    shown = np.concatenate([x[..., :3]*al, x[..., 3:4]], 2)
    return (x[..., :3]*al+200*(1-al)).astype(np.uint8), shown


def compare_layers(a_dir, b_dir, out, log):
    names = lambda d: [l['name'] for l in json.loads((d/'layout.json').read_text())['layers']]
    na, nb = names(a_dir), names(b_dir)
    n_diff = 0
    for n in [n for n in na if n in nb]:
        A = np.asarray(Image.open(a_dir/'parts'/f'{n}.png').convert('RGBA'))
        B = np.asarray(Image.open(b_dir/'parts'/f'{n}.png').convert('RGBA'))
        if A.shape != B.shape:
            log(f'    {n}：尺寸不同 {A.shape[:2]} → {B.shape[:2]}'); n_diff += 1
            continue
        (fa, sa), (fb, sb) = flat(A), flat(B)
        d = np.abs(sa-sb).max(2) > LAYER_TOL
        if d.any():
            box = sheet(fa, fb, d, out/f'{n}.png')
            log(f'    {n}：{int(d.sum())} px，{box}'); n_diff += 1
    for n in sorted(set(na)-set(nb)):
        log(f'    {n}：只在旧版'); n_diff += 1
    for n in sorted(set(nb)-set(na)):
        log(f'    {n}：只在新版'); n_diff += 1
    return n_diff


def run_layers(art, old, out, pad, log):
    art = Path(art).resolve()
    name = art.name
    for ver, code in (('old', old), ('new', SKILL)):
        d = out/ver/name
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        steps = [('split', ['-m', 'rigkit.split', str(art), str(d/'layers'), '--pad-top', str(pad)]),
                 ('seethrough', ['-m', 'rigkit.seethrough', 'split', str(art), str(d/'layers'), str(d/'layers-st'),
                                 '--pad-top', str(pad)])]
        if (art/'R0-rest.png').exists():
            steps.append(('extras', ['-m', 'rigkit.extras', str(art), str(d/'layers-st')]))
        for step, args in steps:
            if py(code, args, d/f'{step}.log'):
                raise SystemExit(f'{name}：{ver} 的 {step} 出错，见 {d/step}.log')
    total = 0
    for sub in ('layers', 'layers-st'):
        log(f'  {sub}')
        k = compare_layers(out/'old'/name/sub, out/'new'/name/sub, out/'对比'/name/sub, log)
        if not k:
            log('    全部相同')
        total += k
    return total


def run_rig(cj, old, out, log):
    cj = Path(cj).resolve()
    name = cj.parent.name
    poses = out/'姿势.json'
    poses.write_text(json.dumps(POSES, ensure_ascii=False))
    for ver, code in (('old', old), ('new', SKILL)):
        d = out/ver/name/'rig'
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        if py(code, ['-c', WORKER, str(cj), str(poses), str(d)], d/'worker.log'):
            raise SystemExit(f'{name}：{ver} 的绑定渲染出错，见 {d}/worker.log')
    n_diff = 0
    for i, (pose, _) in enumerate(POSES):
        a = np.asarray(Image.open(out/'old'/name/'rig'/f'{i:02d}.png').convert('RGB'))
        b = np.asarray(Image.open(out/'new'/name/'rig'/f'{i:02d}.png').convert('RGB'))
        d = np.abs(a.astype(int)-b.astype(int)).max(2) > POSE_TOL
        if d.any():
            box = sheet(a, b, d, out/'对比'/name/'rig'/f'{i:02d} {pose}.png')
            log(f'    {pose}：{int(d.sum())} px，{box}'); n_diff += 1
    if not n_diff:
        log('    全部相同')
    return n_diff


def main(argv=None, log=print):
    ap = argparse.ArgumentParser(description='新旧代码在已有角色上逐层、逐姿势比')
    ap.add_argument('mode', choices=['layers', 'rig'])
    ap.add_argument('out')
    ap.add_argument('targets', nargs='+', help='layers：素材文件夹；rig：character.json')
    ap.add_argument('--old', default='HEAD', help='旧代码：含 rigkit/ 的文件夹，或这个 skill 的 git 版本（默认 HEAD）')
    ap.add_argument('--pad-top', type=int, default=90)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    old = old_code(a.old, out)
    log(f'旧代码：{old}；新代码：{SKILL}')
    changed = []
    for t in a.targets:
        name = Path(t).resolve().name if a.mode == 'layers' else Path(t).resolve().parent.name
        log(name)
        k = run_layers(t, old, out, a.pad_top, log) if a.mode == 'layers' else run_rig(t, old, out, log)
        if k:
            changed.append(f'{name} {k} 处')
    log('有变化：'+('、'.join(changed) if changed else '无')+(f'；对比图在 {out/"对比"}' if changed else ''))


if __name__ == '__main__':
    main()
