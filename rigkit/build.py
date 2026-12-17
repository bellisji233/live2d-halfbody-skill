"""Build a character's model: character.json + prepared meshes -> runtime folder.

  python -m rigkit.build CHARACTER_JSON [OUT_DIR]

OUT_DIR defaults to <character folder>/build/. The runtime folder
holds <model_id>.moc3, model3/cdi3 manifests and texture_00.png, ready for
VTube Studio packaging (rigkit.vts) or the checks. When the layers or
character.json are newer than the prepared meshes (fills or an edit after the
last prepare), prepare runs first.
"""
from pathlib import Path
import shutil, sys, time

from .config import Character
from . import moc, parts, cheek
from .prepare import prepare

# each part's own deformer starts as a grid like the face's (the back hair
# stays one affine start: a fine grid over it makes the fit take most of an hour)
PART_CELL_PX = {'Hair_bang': 12., 'Hair_side': 12., 'Hat': 16.}


def stale(char):
    """What is newer than the prepared meshes ('' when they are current): a
    build from old meshes and texture shows the layers as they were (a
    fills run without prepare after it built the old texture once)."""
    meshes = char.prepared/'meshes.json'
    if not meshes.exists():
        return '还没有 prepare'
    t = meshes.stat().st_mtime
    newer = [p for p in [char.file, char.art/'layout.json', *(char.art/'parts').glob('*.png')]
             if p.exists() and p.stat().st_mtime > t]
    if not newer:
        return ''
    names = [p.name for p in newer]
    return '比 prepare 新：'+'、'.join(names[:4])+(f' 等 {len(names)} 个文件' if len(names) > 4 else '')


def build(char_path, out=None, log=print):
    char = Character(char_path)
    why = stale(char)
    if why:
        log(f'{why}，先 prepare')
        prepare(char_path, log=log)
        char = Character(char_path)
    out = Path(out) if out else char.dir/'build'
    runtime = out/'runtime'
    meshes = char.meshes()['meshes']
    level = (char.get('turn') or {}).get('level', parts.DEFAULT_LEVEL)
    gain = {k: v*cheek.SOFT_GAIN for k, v in cheek.GAIN.items()}
    rig = parts.PartRig(char, [m['name'] for m in meshes], meshes, gain=gain, **parts.LEVELS[level])
    t = time.time()
    cells = dict(moc.CELL_PX)
    moc.CELL_PX.update(PART_CELL_PX)
    try:
        moc.write(rig, meshes, runtime, char.model_id, char.canvas, log=log)
    finally:
        moc.CELL_PX.clear(); moc.CELL_PX.update(cells)
    shutil.copy2(char.prepared/'texture_00.png', runtime/'texture_00.png')
    log(f'{time.time()-t:.0f} s -> {runtime}')
    return runtime


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
