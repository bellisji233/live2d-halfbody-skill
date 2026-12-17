"""Does the built model move as the rig says? The runtime (moc3) and the rig
itself, rasterised from the prepared meshes, on nineteen poses: turns, the
cheeks swung, the eyes half shut, shut and smiling, and the mouth opening
in its forms (at the opening's keys, where the model holds the rig exactly).

  python -m rigkit.rigcheck CHARACTER_JSON [RUNTIME_DIR] [--out PNG]

Prints, per pose, the mean difference and the pixels off by more than 40
(0-255) in the head box, and writes a sheet: model | rig | difference x4
(default <character folder>/自查/模型和绑定.png). The moc fits each part's
motion with warp grids; a pose with pixels off means a fit that missed (a
seam, a fold): look at it in the sheet. On the four test characters every
pose is 0.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from .config import Character
from .render import _raster, render as moc_render
from .rig import mouth_open_keys
from . import parts, cheek

BG = (246, 242, 238)
_E = lambda o, **k: dict(ParamEyeLOpen=o, ParamEyeROpen=o, **k)
POSES = [{'ParamCheekSwayX': .57}, {'ParamCheekSwayX': -.57}, {'ParamAngleX': 20, 'ParamCheekSwayX': 1},
         {'ParamAngleX': -20, 'ParamCheekSwayX': -1, 'ParamCheekSwayY': .5}, {'ParamCheekSwayY': 1},
         {'ParamAngleX': 15, 'ParamAngleY': 10, 'ParamCheekSwayX': .5, 'ParamCheekSwayY': -.5},
         _E(0, ParamEyeSmile=1, ParamAngleX=20), _E(0), _E(.135), _E(.1), _E(0, ParamAngleX=20),
         _E(0, ParamAngleX=-20, ParamCheekSwayX=-1), _E(.2), dict(ParamEyeLOpen=0, ParamEyeROpen=.135, ParamAngleY=10)]


class Keyed:
    """The rig with the head angles evaluated at the -30 / 0 / 30 keys and
    blended bilinearly, as the moc's keyforms are."""

    def __init__(self, rig):
        self.rig, self.masks = rig, rig.masks

    def apply(self, name, v, p, visible=True):
        def bracket(a):
            i = 0 if a <= 0 else 1
            t = (a-(-30., 0.)[i])/30.
            return ((-30., 0.)[i], 1-t), ((0., 30.)[i], t)
        acc, op = None, 0.
        for ax, wx in bracket(p.get('ParamAngleX', 0.)):
            for ay, wy in bracket(p.get('ParamAngleY', 0.)):
                w = wx*wy
                if w == 0:
                    continue
                pts, o = self.rig.apply(name, v, {**p, 'ParamAngleX': ax, 'ParamAngleY': ay}, visible)
                acc = np.asarray(pts, float)*w if acc is None else acc+np.asarray(pts, float)*w
                op += o*w
        return acc, op


def rig_render(meshes, tex, rig, params, box, bg=BG):
    """The prepared meshes moved by the rig and rasterised with the atlas
    (clip masks included): the rig's own motion, no warp grids."""
    x0, y0, x1, y1 = box
    canvas = np.zeros((y1-y0, x1-x0, 4), np.float32)
    canvas[..., :3] = np.array(bg, np.float32)/255
    canvas[..., 3] = 1
    off = np.array([x0, y0], float)
    geo = {}
    for m in meshes:
        pts, op = rig.apply(m['name'], m['vertices'], params, m.get('visible', True))
        geo[m['name']] = (np.asarray(pts, float)-off, op)
    by = {m['name']: m for m in meshes}
    for m in sorted(meshes, key=lambda m: m['draw_order']):
        P, op = geo[m['name']]
        if op <= 0:
            continue
        uv = np.asarray(m['uvs'], float)*[1, -1]+[0, 1]
        layer = np.zeros_like(canvas)
        _raster(layer, P, uv, np.asarray(m['triangles'], int), tex, 1.)
        cover = None
        for s in [s for s in rig.masks.get(m['name'], [])+m.get('masks', []) if s in by]:
            buf = np.zeros_like(canvas)
            _raster(buf, geo[s][0], np.asarray(by[s]['uvs'], float)*[1, -1]+[0, 1],
                    np.asarray(by[s]['triangles'], int), tex, 1., alpha_only=True)
            cover = buf[..., 3:4] if cover is None else cover+buf[..., 3:4]-cover*buf[..., 3:4]
        if cover is not None:
            layer *= cover
        layer *= op
        canvas = layer+canvas*(1-layer[..., 3:4])
    return Image.fromarray((np.clip(canvas[..., :3], 0, 1)*255+.5).astype(np.uint8))


def mouth_poses(char):
    """The mouth at the opening's keys: the drawn closed mouth and the open
    one both showing, the open one alone, half and fully open; smiling,
    pursed and half pursed (the form's middle key, where it rounds)."""
    k = mouth_open_keys(char['mouth'].get('open_from', 0.))
    return [{'ParamMouthOpenY': k[-4], 'ParamMouthForm': 1.}, {'ParamMouthOpenY': k[-3], 'ParamMouthForm': -1.},
            {'ParamMouthOpenY': k[-2]}, {'ParamMouthOpenY': 1., 'ParamMouthForm': 1.},
            {'ParamMouthOpenY': k[-2], 'ParamMouthForm': -.5}]


def check(char_path, runtime=None, out=None, log=print):
    char = Character(char_path)
    meshes = char.meshes()['meshes']
    level = (char.get('turn') or {}).get('level', parts.DEFAULT_LEVEL)
    gain = {k: v*cheek.SOFT_GAIN for k, v in cheek.GAIN.items()}
    rig = Keyed(parts.PartRig(char, [m['name'] for m in meshes], meshes, gain=gain, **parts.LEVELS[level]))
    tex = np.asarray(Image.open(char.prepared/'texture_00.png').convert('RGBA'), np.float32)/255
    runtime = Path(runtime) if runtime else char.dir/'build'/'runtime'
    manifest = f'{char.model_id}.model3.json'
    f = char['head']['face']; W = f['rx']; cx, cy = f['centre']
    box = (int(cx-1.5*W), int(cy-1.3*W), int(cx+1.5*W), int(cy+1.3*W))
    tiles, worst = [], 0
    for p in POSES+mouth_poses(char):
        a = np.asarray(moc_render(runtime, manifest, p, None, BG).convert('RGB'))[box[1]:box[3], box[0]:box[2]].astype(int)
        b = np.asarray(rig_render(meshes, tex, rig, p, box)).astype(int)
        d = np.abs(a-b).max(2)
        off = int((d > 40).sum()); worst = max(worst, off)
        log(f'{p}  平均差 {d.mean():.2f}  差 >40 的像素 {off}')
        tiles.append(np.concatenate([a, b, np.repeat(np.clip(d*4, 0, 255)[:, :, None], 3, 2)], 1).astype(np.uint8))
    out = Path(out) if out else char.dir/'自查'/'模型和绑定.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(tiles, 0)).save(out)
    log(f'最多 {worst} px 差 >40 -> {out}')
    return worst


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='模型和绑定是否一致')
    ap.add_argument('character'); ap.add_argument('runtime', nargs='?'); ap.add_argument('--out')
    a = ap.parse_args()
    check(a.character, a.runtime, a.out)
