"""Layers from See-through (shitagaki-lab/see-through), joined to our own split.

  python -m rigkit.seethrough fetch IMAGE ART_FOLDER/seethrough [--site auto|hf|modelscope|local] [--res N]
  python -m rigkit.seethrough fetch ART_FOLDER/D5-eyes-closed.png ART_FOLDER/seethrough-D5-eyes-closed \
      [--site local --head-from ART_FOLDER/seethrough]
  python -m rigkit.seethrough split ART_FOLDER BASE_LAYERS OUT [--pad-top 90]

fetch sends IMAGE to a public See-through demo and writes one full-canvas PNG
per layer of the PSD it returns. It needs gradio_client and psd-tools. Ask
the owner of the art before sending it. Two demos run the same model; --site
auto (the default) tries Hugging Face first and ModelScope when that fails:
  Hugging Face ZeroGPU, a few minutes a run. Without an account the day's
               GPU time is short of one run; a free account's Read token (in
               HF_TOKEN or saved by `hf auth login`) gives about 1-2 runs a day
  ModelScope   free; needs a ModelScope account's access token (in
               MODELSCOPE_API_TOKEN or ~/.cache/modelscope/token); runs queue,
               so a run can take half an hour
Each runs at the highest resolution it offers (Hugging Face 1280, ModelScope
1536) unless --res asks for less: 1536 draws the hair outline and the eyes
closer to the art.
Given a .psd instead of an image (made on a demo's web page, in ComfyUI or
on one's own GPU), it only unpacks that PSD.
--site local runs See-through on this machine instead (seethrough_local.py
in See-through's own environment, SEETHROUGH_DIR): nothing is sent, no
quota. Verified on an Apple M5 Pro with 24 GB at 1280: the whole image in
about 21 minutes, the head pass alone (--head-from) in about 9.

See-through's two ears stay layers of their own (Ear_L/R, under the face):
the per-part head turn moves them apart from the cheek. The mouths, the nose
and the angry / troubled brows are ours (the variant's difference): their
hard cut edge is softened when saved (split.soften_edge).

An expression variant run through See-through (seethrough-D5-eyes-closed,
seethrough-D6-eyes-smile next to seethrough/) gives the closed or smiling
eye: split takes that run's lash layer in place of ours.

split: ART_FOLDER holds A0-base.png and seethrough/. BASE_LAYERS is our own
split (rigkit.split): See-through has no expressions, cuts the front hair as
one piece and paints poorly under the fringe and inside the back hair, so
those come from it. Every part See-through draws is used as it draws it,
colour included: no part then carries a pixel of its neighbour, which is what
makes the model clean in motion; at rest it is See-through's rendering of the
art, a little softer than the art. Where it goes wrong, ours: a part it paints
over another one (a hat band across the face) is cut back, an item it files
under the wrong part (hair clips with the hat) goes to ours, one hidden under
the other half of the figure and apart from that part (a beret's pompom with
the blouse) is dropped, a part it leaves out or gets wrong over a wide area
(trousers) and back hair it leaves bare under the locks come from our split.
"""
from pathlib import Path
import argparse, json
import numpy as np
import cv2
from PIL import Image

from .split import (Stack, load, components, _u8, dilate, erode, keep_large, fill_holes, rest_image, sheet, crease_arc,
                    figure_alpha, lum, align, align_label, colour_fit, apply_colour_fit, twin_tails, PALETTE)

ST_PARTS = {                      # our layer -> See-through layers, bottom first
    'Hair_Back': ['back hair'],
    'Neck': ['neck'],
    'Body': ['bottomwear', 'topwear', 'handwear-r', 'handwear-l', 'neckwear', 'objects'],
    'Face_Skin': ['ears-r', 'ears-l', 'face', 'earwear'],  # ears under the face: the cheek line stays whole
    'Hat': ['headwear'],
}
LOCKS = ['Hair_Side_R', 'Hair_Side_L', 'Hair_Bang']   # split out of See-through's one front hair
# eyes and brows: See-through's -r is the character's right, our _L (screen left)
FEATURES = {'Brow_Neutral_L': 'eyebrow-r', 'Brow_Neutral_R': 'eyebrow-l',
            'Eye_White_L': 'eyewhite-r', 'Eye_White_R': 'eyewhite-l',
            'Iris_L': 'irides-r', 'Iris_R': 'irides-l'}
SOFT_EDGE = ('Mouth_', 'Nose', 'Brow_Angry', 'Brow_Troubled')   # ours, softened when saved
LASHES = {'L': 'eyelash-r', 'R': 'eyelash-l'}        # cut into our lash, crease and lower lash
# expression variants See-through may be run on (ART/seethrough-<variant>/):
# its lash layer of the variant is then our closed or smiling eye
EXPRESSIONS = {'D5-eyes-closed': 'Eye_Closed', 'D6-eyes-smile': 'Eye_Smile'}
HEAD_TAGS = ['headwear', 'face', 'irides', 'eyebrow', 'eyewhite', 'eyelash', 'eyewear', 'ears', 'earwear', 'nose', 'mouth']
SPILL, SPILL_AREA = 8, 200    # px beyond our part (or what hides it) that See-through may run on; least area cut
MISS, MISS_WIDTH, MISS_AREA = 60, 8, 300   # off from the art by this much, this wide (px radius) and large: ours
SLEEVE_MARGIN = 5             # topwear back on top of a sleeve when it is closer to the art by this much (0-255)
SLEEVE_PATCH_BLUR = 4.         # px: the topwear-or-sleeve match is judged over patches this soft
SLEEVE_PATCH_MIN = 300        # px: ... and a patch this big decides on its own
LOWER_RIM_INSET = .1          # x the eye white's width: lash ink this far in from its corners and below its middle is the lower rim
LOWER_SEAT = 1                # px the lower lash line overlaps the eye white's lower edge once seated on it
LOWER_SEAT_MAX = 6            # px the lower lash is moved down at most
FRAME_NEAR = 4                # px: in the nose and mouth, what is this near the glasses, off the feature itself, is frame


def st_layer(folder, name, size, pad_top):
    im = Image.open(Path(folder)/f'{name}.png').convert('RGBA').resize(size, Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    rgb, al = a[..., :3], np.clip(a[..., 3]/255., 0, 1)
    if pad_top:
        rgb = np.concatenate([np.zeros((pad_top,)+rgb.shape[1:], np.float32), rgb], 0)
        al = np.concatenate([np.zeros((pad_top, al.shape[1]), np.float32), al], 0)
    al = np.where(al < .02, 0., al)
    al[:, :2] = al[:, -2:] = 0; al[-2:] = 0                          # resampling fringe on the canvas border
    al = np.where(keep_large(al > .02, 30), al, 0.)               # specks
    return rgb, al.astype(np.float32)


def over(layers):
    """Composite (rgb, alpha) pairs, bottom first."""
    rgb = np.zeros(layers[0][0].shape, np.float32); a = np.zeros(layers[0][1].shape, np.float32)
    for r, al in layers:
        rgb = al[..., None]*r+(1-al[..., None])*rgb
        a = al+(1-al)*a
    return np.where(a[..., None] > 1e-3, rgb/np.maximum(a, 1e-3)[..., None]*1., rgb), a


def offset_field(diff, known, sigma=(6., 24., 80.)):
    """Smooth version of diff, known only on `known`, spread everywhere: the
    finest scale where there is enough support, coarser ones further out."""
    w = known.astype(np.float32)
    out = np.zeros(diff.shape, np.float32); got = np.zeros(w.shape, np.float32)
    for s in sigma:
        ws = cv2.GaussianBlur(w, (0, 0), s)
        num = np.dstack([cv2.GaussianBlur(diff[..., c]*w, (0, 0), s) for c in range(3)])
        est = num/np.maximum(ws, 1e-6)[..., None]
        conf = np.clip(ws/.2, 0, 1)*(1-got)
        out += conf[..., None]*est; got += conf
    if known.any():
        out += (1-got)[..., None]*np.median(diff[known], 0)
    return out


def sleeves_under(S, B, hidden, log=print):
    """Where See-through's topwear and a sleeve (handwear) overlap, the one whose
    drawing matches the art there lies on top, piece by piece: the sleeves go
    on top of the topwear by default, and on 毛线帽 they covered the jacket's
    collar points and the white trim down its front (all four characters match
    the art better with the topwear on top at the shoulders, the sleeves on top
    lower down by the wrists). Only what shows at rest decides (hidden: covered
    by our layers above the clothes). Returns where the topwear goes back on
    top, with the sleeve's soft edge round each piece, or None."""
    if 'topwear' not in S:
        return None
    top = S['topwear']
    back = np.zeros(top[1].shape, bool)
    for h in ('handwear-r', 'handwear-l'):
        if h not in S:
            continue
        for c in components((top[1] > .5) & (S[h][1] > .5), 30):
            seen = c & ~hidden
            if seen.sum() < 30:
                continue
            off_top = np.abs(top[0]-B).max(2)[seen].mean()
            off_sleeve = np.abs(S[h][0]-B).max(2)[seen].mean()
            if off_top+SLEEVE_MARGIN < off_sleeve:
                back |= dilate(c, 3)
                log(f'  Body：{h} 和 topwear 重叠的 {int(c.sum())} px 改成 topwear 在上'
                    f'（和原画差 {off_top:.0f}，袖子在上时 {off_sleeve:.0f}）')
                continue
            # one overlap can hold both: crossed arms lay the sleeve over the
            # jacket front while the collar's point lies over the sleeve
            # (蓝贝雷帽). Where the topwear alone matches the art over a patch,
            # it goes on top there
            seen_f = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), SLEEVE_PATCH_BLUR)+1e-6
            local = lambda x: cv2.GaussianBlur(np.where(seen, np.abs(x-B).max(2), 0).astype(np.float32),
                                               (0, 0), SLEEVE_PATCH_BLUR)/seen_f
            d_top, d_sleeve = local(top[0]), local(S[h][0])
            for q in components(seen & (d_top+SLEEVE_MARGIN < d_sleeve), SLEEVE_PATCH_MIN):
                back |= dilate(q, 3)
                log(f'  Body：{h} 和 topwear 重叠处有 {int(q.sum())} px 改成 topwear 在上'
                    f'（和原画差 {d_top[q].mean():.0f}，袖子在上时 {d_sleeve[q].mean():.0f}）')
    return back if back.any() else None


def st_shapes(S, R, H, W, over_locks=None, parts=ST_PARTS, topwear_back=None, log=print):
    """Our layers cut from See-through's: the big parts, the front hair split into
    our locks, and the eyes and brows (shape and See-through's colour).
    over_locks: what our split draws above all the locks (the hat).
    topwear_back: where the topwear goes back on top of the sleeves (sleeves_under)."""
    def stack(v):
        layers = [S[n] for n in v if n in S]
        if topwear_back is not None and 'topwear' in v and 'topwear' in S:
            at = max(i for i, n in enumerate([n for n in v if n in S]) if n == 'topwear' or n.startswith('handwear'))
            rgb, a = S['topwear']
            layers.insert(at+1, (rgb, (a*topwear_back).astype(np.float32)))
        return over(layers)
    shapes = {k: stack(v) for k, v in parts.items() if any(n in S for n in v)}
    if 'Neck' in R and 'Body' in R:
        # See-through's clothes run on over the neck seen in the collar opening
        # (it puts the neck under them); our body has the opening, as our split had it
        opening = (R['Neck'][1] > .5) & (R['Body'][1] < .5)
        hole = cv2.GaussianBlur(opening.astype(np.float32), (0, 0), .8)
        rgb, a = shapes['Body']
        shapes['Body'] = (rgb, (a*(1-hole)).astype(np.float32))
    front_rgb, front_a = S['front hair']
    locks = [n for n in LOCKS if n in R]                           # no bangs: no Hair_Bang

    # the front hair is cut into the locks along our split; pixels none of our
    # locks claims go to the nearest one
    lab = np.full((H, W), -1, np.int32)
    for i, n in enumerate(locks):                                  # later locks lie on top
        lab[R[n][1] > .5] = i
    if (lab >= 0).any():
        _, idx = cv2.distanceTransformWithLabels((lab < 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(lab >= 0)
        near = lab[ys[idx-1], xs[idx-1]]
        lab = np.where(lab >= 0, lab, near)
    owns = []
    for i, n in enumerate(locks):
        own = (lab == i).astype(np.float32)
        own = np.maximum(cv2.GaussianBlur(own, (0, 0), .6), own)   # lock-to-lock seams: one soft pixel over the neighbour
        own = np.maximum(own, dilate(lab == i, 3) & (lab > i))     # and the lower lock runs on under the upper one
        owns.append(front_a*own)
    for i, n in enumerate(locks):
        upper = np.zeros((H, W), np.float32)
        for j in range(i+1, len(locks)):
            upper = np.maximum(upper, owns[j])
        if over_locks is not None:
            upper = np.maximum(upper, (over_locks > .5).astype(np.float32))
        hidden = R[n][1]*np.clip(upper, 0, 1)                      # under a lock above (as cut here) or the hat: our own split
        a = np.maximum(owns[i], hidden)
        shapes[n] = (front_rgb, a.astype(np.float32))


    # eyes and brows as See-through draws them: each a whole shape (the brow
    # runs on under the hair, the iris and eye white under the lash), so nothing
    # of the face or hair is cut into them
    fshapes = {n: S[s] for n, s in FEATURES.items() if n in R and s in S}
    for side, s in LASHES.items():
        parts = [p for p in (f'Eye_Open_{side}', f'Eye_Crease_{side}', f'Eye_Lower_{side}') if p in R]
        if s not in S or f'Eye_Open_{side}' not in parts:
            continue
        rgb, a = S[s]
        # crease and lash along our split; loose bits below the eye are the lower lash
        lab = np.zeros((H, W), np.int32)
        for i, p in enumerate(parts):
            if not p.startswith('Eye_Lower'):
                lab[R[p][1] > .3] = i+1
        _, idx = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(lab > 0)
        hard = np.where(lab > 0, lab, lab[ys[idx-1], xs[idx-1]])
        ink = a > .2
        n_c, comp, stats, cent = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        white = fshapes.get(f'Eye_White_{side}', (None, R[f'Eye_White_{side}'][1]))[1] > .5
        mid = np.nonzero(white)[0].mean()
        if f'Eye_Lower_{side}' in parts and n_c > 2:
            main = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            low = [k for k in range(1, n_c) if k != main and cent[k][1] > mid]
            # a lower lash stroke the art has; a dot only See-through drew goes
            drawn = dilate(R[f'Eye_Lower_{side}'][1] > .3, 6)
            stray = [k for k in low if not drawn[comp == k].any()]
            if stray:
                a = a*(1-dilate(np.isin(comp, stray), 2))
                low = [k for k in low if k not in stray]
            hard = np.where(np.isin(comp, low), parts.index(f'Eye_Lower_{side}')+1, hard)
        if f'Eye_Lower_{side}' in parts and white.any():
            # the lower rim, drawn joined to the lash at the outer corner, is
            # the lower lid: left in the lash it rose across the iris as the
            # eye closed, the eye white and iris showing below it (蓝贝雷帽).
            # Ink below the middle of the eye white, between its corners, goes
            # with the lower lid; the lash's tail past the corner stays
            wy, wx = np.nonzero(white)
            top = np.full(W, np.inf); bot = np.full(W, -np.inf)
            np.minimum.at(top, wx, wy); np.maximum.at(bot, wx, wy)
            inset = LOWER_RIM_INSET*(wx.max()-wx.min())
            iy, ix = np.nonzero(ink)
            rim = (ix >= wx.min()+inset) & (ix <= wx.max()-inset)
            mid = np.full(W, np.inf)                     # columns without eye white take none
            has = np.isfinite(top)
            mid[has] = (top[has]+bot[has])/2
            rim &= iy > mid[ix]
            hard = hard.copy()
            hard[iy[rim], ix[rim]] = parts.index(f'Eye_Lower_{side}')+1
        # every pixel of the lash layer (its soft fringe too) goes with the nearest ink
        seed = np.where(ink, hard, 0)
        _, idx = cv2.distanceTransformWithLabels((seed == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(seed > 0)
        owner = np.where(seed > 0, seed, seed[ys[idx-1], xs[idx-1]])
        for i, p in enumerate(parts):
            own = (owner == i+1).astype(np.float32)
            own = np.maximum(cv2.GaussianBlur(own, (0, 0), .6), own)
            fshapes[p] = (rgb, (a*own).astype(np.float32))
        if f'Eye_Lower_{side}' in fshapes and white.any():
            fshapes[f'Eye_Lower_{side}'], moved = seat_lower(*fshapes[f'Eye_Lower_{side}'], white)
            if moved:
                log(f'  Eye_Lower_{side}：下睫毛贴到眼白下沿，最多下移 {moved:.1f} px')
        # the lash stays as See-through draws it, a double-eyelid line drawn
        # close over it included: cut out of it by how pale each pixel is (to the
        # crease, or away where the art has bare skin), every cut showed, as a
        # jagged upper edge, a pale seam or a band cut off. Before it would lie
        # over the closed eye, the drawn closed eye takes over (eyes.closed_swap)
    return shapes, fshapes


def seat_lower(rgb, a, white):
    """The lower lash moved down, column by column, onto the eye white's
    lower edge where the white runs on below its line: the art draws the
    lash a few px above the eye's outline at one end (蓝贝雷帽: 2-4 px over
    18 columns), and with the iris moved off, a strip of white and outline
    showed under the lash. The line is the ink joined to the lash's top in
    each column (the lashes hanging from it not counted); the move is
    smoothed along the lash. Returns the moved layer and the largest move."""
    ink = a > .3
    cols = np.nonzero(ink.any(0) & white.any(0))[0]
    if len(cols) < 3:
        return (rgb, a), 0.
    need = np.zeros(a.shape[1], np.float32)
    for x in cols:
        ys = np.nonzero(ink[:, x])[0]
        line = ys[0]
        for y in ys[1:]:
            if y != line+1:
                break
            line = y
        need[x] = np.clip(np.nonzero(white[:, x])[0].max()-line-LOWER_SEAT, 0, LOWER_SEAT_MAX)
    # a hanging lash makes its column's line look lower: the neighbours decide
    need = cv2.dilate(need[None], np.ones((1, 5), np.float32)).ravel()
    need = cv2.GaussianBlur(need[None], (0, 0), 2.).ravel()
    if need.max() < .5:
        return (rgb, a), 0.
    H, W = a.shape
    mx = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    my = (np.arange(H, dtype=np.float32)[:, None]-need[None, :]).astype(np.float32)
    rgb = cv2.remap(np.ascontiguousarray(rgb, np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.remap(np.ascontiguousarray(a, np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (rgb, a), float(need.max())


def fill_colour(colour, a, covers, src, take, ref):
    """A layer's colour from src where take, src shifted to meet ref where
    the layer shows (a: its alpha, covers: what lies over it at rest)."""
    known = erode((covers < .02) & (a > .98), 2) & (np.abs(ref-src).max(2) < 60)
    src = src+offset_field(np.clip(ref-src, -90, 90), known)
    w = cv2.GaussianBlur(take.astype(np.float32), (0, 0), 2.)[..., None]
    return w*src+(1-w)*colour


# The back hair keeps See-through's own drawing where it is hidden at rest
# (under the side hair, the tails, the face). Filled from a variant (V8 head
# off, V2 side hair off) it showed: the variant draws the back hair lighter
# than See-through, and what is replaced is exactly what lies over it, so a
# swinging lock left a light patch of its own shape behind; the colours,
# matched from scattered points, came out in blotches. See-through's hidden
# back hair is plainer but continues what shows around it.
def restore_back(art, layers, st=None, log=print):
    """A folder split while the back hair was still filled from variants:
    Hair_Back's colour back to See-through's where See-through drew back
    hair and the layer is hidden at rest. st: the See-through folder it was
    split from (default ART/seethrough)."""
    art, layers = Path(art), Path(layers)
    st = Path(st) if st else art/'seethrough'
    meta = json.loads((layers/'split.json').read_text())
    lay = json.loads((layers/'layout.json').read_text())['layers']
    part = lambda n: np.asarray(Image.open(layers/'parts'/f'{n}.png').convert('RGBA')).astype(np.float32)
    back = part('Hair_Back')
    H, W = back.shape[:2]
    rgb, a = st_layer(st, 'back hair', (W, H-meta['pad_top']), meta['pad_top'])
    names = [l['name'] for l in lay]
    cover = np.zeros((H, W), np.float32)
    for l in lay[names.index('Hair_Back')+1:]:
        if l['visible']:
            x = part(l['name'])[..., 3]/255
            cover = x+(1-x)*cover
    seen = (cover < .02) & (back[..., 3] > 250) & (a > .98)
    off = np.abs(back[..., :3]-rgb).max(2)[seen]
    if off.size and np.median(off) > 2:
        return log(f'  {st} 不是这个文件夹拆的（露出的后发中位差 {np.median(off):.0f}），没有改')
    w = np.clip((a-.5)/.3, 0, 1)*np.clip((cover-.02)/.3, 0, 1)
    out = w[..., None]*rgb+(1-w[..., None])*back[..., :3]
    log(f'  Hair_Back：{int((np.abs(out-back[..., :3]).max(2) > 8).sum())} px 改回 See-through 原样')
    back[..., :3] = out
    Image.fromarray(np.round(np.clip(back, 0, 255)).astype(np.uint8)).save(layers/'parts'/'Hair_Back.png')


CREASE_TO_ART = True   # match the lid crease of the closed / smiling eye to the variant (crease_to_art)
CREASE_BAND = 2        # px: what is this near the crease arc is not the lash
CREASE_REACH = 4.      # px: every visible pixel this near the arc (and nearer it than the lash) is matched
CREASE_SMOOTH = 3.     # px: the depth ratio is smoothed along the arc over this


def crease_to_art(rgb, a, art, face):
    """See-through draws the lid crease of a closed or smiling eye heavier and
    greyer than the variant has it (1.6-3.3 times as dark on four
    characters). Only that arc is matched to the art: its alpha scaled by
    how much darker than the skin the art is there (smoothed along the arc,
    so the soft edge See-through drew stays), its colour solved from the art
    over See-through's skin. rgb 0-255, a 0-1, art: the variant aligned and
    colour-fitted, face: See-through's face (rgb, a). Returns rgb, a and the
    crease's darkness over the skin before and after, as a share of the art's."""
    arc = crease_arc(a > .3)
    if not arc.any():
        return rgb, a, None
    # the lash is the main piece left; small pieces split off by the arc (a
    # hooked end of the crease) near it belong to the crease
    rest = components((a > .3) & ~dilate(arc, CREASE_BAND), 1)
    lash = max(rest, key=lambda c: c.sum()) if rest else np.zeros_like(arc)
    d_arc = cv2.distanceTransform(_u8(~arc), cv2.DIST_L2, 5)
    for c in rest:
        if c is not lash and d_arc[c].min() <= 2*CREASE_REACH:
            arc = arc | c
        elif c is not lash:
            lash = lash | c
    d_arc = cv2.distanceTransform(_u8(~arc), cv2.DIST_L2, 5)
    d_lash = cv2.distanceTransform(_u8(~lash), cv2.DIST_L2, 5)
    band = (a > .02) & (d_arc <= CREASE_REACH) & (d_arc < d_lash)      # the arc with its soft fringe and ends
    skin = face[0]
    dark = lambda c: np.clip(skin-c, 0, None).sum(2)
    d_layer = dark(skin*(1-a[..., None])+rgb*a[..., None])
    d_art = dark(art)
    s = np.where(d_layer > 3, np.clip(d_art/np.maximum(d_layer, 1e-3), 0, 1), 1.).astype(np.float32)
    w = band.astype(np.float32)
    s = cv2.GaussianBlur(s*w, (0, 0), CREASE_SMOOTH)/np.maximum(cv2.GaussianBlur(w, (0, 0), CREASE_SMOOTH), 1e-3)
    a2 = a.copy(); a2[band] = a[band]*s[band]
    rgb2 = rgb.copy()
    ok = band & (a2 > .01)
    rgb2[ok] = np.clip(skin[ok]+(art[ok]-skin[ok])/a2[ok][:, None], 0, 255)
    after = dark(skin*(1-a2[..., None])+rgb2*a2[..., None])
    total = max(float(d_art[band].sum()), 1e-3)
    return rgb2, a2, (float(d_layer[band].sum())/total, float(after[band].sum())/total)


def expression_lashes(art, B, R, pad_top, log=print, face=None):
    """Our closed and smiling eyes from See-through's lash layer of D5 / D6,
    for each variant See-through has been run on. Shifted and recoloured as
    our split takes the variant (align, colour_fit). A run of the whole
    image has the lash in two (eyelash-r / -l); a head-only local run has it
    in one, split halfway between our open lashes."""
    H, W = B.shape[:2]
    size = (W, H-pad_top)
    out = {}
    for variant, ours in EXPRESSIONS.items():
        st = art/f'seethrough-{variant}'
        if not (art/f'{variant}.png').exists() or not st.is_dir():
            continue
        img, (dx, dy), _ = align(load(art/f'{variant}.png', pad_top, size), B)
        fit = colour_fit(img, B)
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        move = lambda x: cv2.warpAffine(x, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if all((st/f'{LASHES[s]}.png').exists() for s in 'LR'):
            sides = {s: st_layer(st, LASHES[s], size, pad_top) for s in 'LR'}
        elif (st/'eyelash.png').exists():
            rgb, a = st_layer(st, 'eyelash', size, pad_top)
            xs = [np.nonzero(R[f'Eye_Open_{s}'][1] > .5)[1].mean() for s in 'LR']
            mid = int(round(sum(xs)/2))
            sides = {}
            for s, cols in (('L', slice(0, mid)), ('R', slice(mid, W))):
                m = np.zeros_like(a); m[:, cols] = a[:, cols]
                sides[s] = (rgb, m)
        else:
            log(f'  {st.name} 里没有睫毛层，{ours} 用自拆')
            continue
        target = apply_colour_fit(img, fit)[0] if CREASE_TO_ART and face is not None else None
        notes = []
        for s, (rgb, a) in sides.items():
            rgb, _ = apply_colour_fit(move(rgb), fit)
            a = np.clip(move(a), 0, 1)
            if target is not None:
                rgb, a, r = crease_to_art(rgb, a, target, face)
                if r:
                    notes.append(f'{s} {r[0]:.1f}→{r[1]:.1f}')
            out[f'{ours}_{s}'] = (rgb.astype(np.float32), a.astype(np.float32))
        log(f'  {ours}_L/R：See-through 拆 {variant} 的睫毛层，对位偏移 {np.hypot(dx, dy):.1f} px'
            + (f'；双眼皮深浅按原图（原图的倍数 {"，".join(notes)}）' if notes else ''))
    return out


def plan_as_drawn(art, base_layers, out, pad_top=0, log=print, ears=True):
    """See-through's layers as it draws them, colour included: nothing of the
    art is fitted into them, so no part carries a pixel of its neighbour. Ours
    only where See-through has nothing (expressions, unless it has been run on
    the variant: expression_lashes; the closed mouth and nose too, which it draws poorly), where it leaves
    a hidden part out (the back hair under the hat and the locks, the clothes
    behind a dangle) and where it paints the shadow of what lies above into it
    (the forehead under the fringe: V5), shifted to meet its colours. Hidden
    parts it does draw are its own: the back hair (see restore_back), a lock
    under another."""
    art, base_layers, out = Path(art), Path(base_layers), Path(out)
    st = art/'seethrough'
    B = load(art/'A0-base.png', pad_top)
    H, W = B.shape[:2]
    S = {p.stem: st_layer(st, p.stem, (W, H-pad_top), pad_top) for p in st.glob('*.png')}
    layout = json.loads((base_layers/'layout.json').read_text())['layers']
    R = {}
    for l in layout:
        a = np.asarray(Image.open(base_layers/l['texture']).convert('RGBA')).astype(np.float32)
        R[l['name']] = (a[..., :3], a[..., 3]/255.)
    names = [l['name'] for l in layout]
    parts = dict(ST_PARTS)
    # parts our split leaves in the face, as See-through draws them: the glasses
    # over the eyes, the hair along the hairline when there are no bangs or side
    # locks, and drop earrings, each swinging from the ear
    extra = []
    top = max(i for i, n in enumerate(names) if n.startswith(('Eye_', 'Iris_', 'Brow_', 'Nose', 'Mouth_', 'Cheek_'))
              and not n.startswith('Eye_Open_Over'))
    if 'eyewear' in S and (S['eyewear'][1] > .5).sum() >= 50:
        # the frame only: a faint glare painted in a lens sits over the eye at
        # rest and shows as a grey smudge on the skin once the eye closes
        rgb, a = S['eyewear']
        extra.append((top+1, 'Glasses', (rgb, (a*dilate(a > .6, 2)).astype(np.float32))))
    if not any(n in R for n in LOCKS) and 'front hair' in S:
        # it lies over the face: under it, the forehead See-through paints on
        # under the hair shows over the hairline as a hard shadow
        extra.append((top+1, 'Hair_Front', S['front hair']))
    if ears and ('ears-r' in S or 'ears' in S):
        # each ear its own layer under the face, as See-through draws it (whole,
        # its root painted on under the cheek): a per-part head turn slides the
        # far ear behind the cheek. Out of the face, the cheek line is the face's own
        parts['Face_Skin'] = [x for x in parts['Face_Skin'] if not x.startswith('ears')]
        if 'ears-r' in S and 'ears-l' in S:
            sides = {'L': S['ears-r'], 'R': S['ears-l']}           # See-through's -r: the character's right
        else:
            rgb, a = S['ears']
            xs = np.nonzero(S['face'][1] > .5)[1]
            mid = int(round(.5*(xs.min()+xs.max())))
            sides = {s: (rgb, np.where((np.arange(W) < mid)[None, :] == (s == 'L'), a, 0).astype(np.float32))
                     for s in 'LR'}
        for s in 'RL':                                              # (inserted from the top: L ends up first)
            extra.append((names.index('Face_Skin'), f'Ear_{s}', sides[s]))
    if 'earwear' in S:
        rgb, a = S['earwear']
        pieces = sorted(components(a > .5, 30), key=lambda c: np.nonzero(c)[1].min())
        tall = lambda c: np.ptp(np.nonzero(c)[0]) > 1.3*np.ptp(np.nonzero(c)[1])
        if any(tall(c) for c in pieces):
            parts['Face_Skin'] = [x for x in parts['Face_Skin'] if x != 'earwear']
            for k, c in enumerate(pieces, 1):
                m = np.clip(cv2.GaussianBlur(dilate(c, 3).astype(np.float32), (0, 0), 1.), 0, 1)
                extra.append((names.index('Face_Skin')+1, f'Dangle_Ear_{k}', (rgb, (a*m).astype(np.float32))))
    for at, n, _ in sorted(extra, key=lambda e: -e[0]):            # from the top: lower positions hold
        layout.insert(at, dict(name=n, group='head', visible=True))
        R[n] = (np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32))
        log(f'  {n}：See-through 的{dict(Glasses="眼镜", Hair_Front="前发", Ear_L="耳朵", Ear_R="耳朵").get(n, "耳饰")}，{int((dict((e[1], e[2]) for e in extra)[n][1] > .5).sum())} px')
    names = [l['name'] for l in layout]
    used = {s for v in parts.values() for s in v} | set(FEATURES.values()) | set(LASHES.values()) \
        | {'front hair', 'nose', 'mouth'} | ({'eyewear'} if any(e[1] == 'Glasses' for e in extra) else set()) \
        | ({'earwear'} if 'earwear' in S else set()) \
        | ({'ears', 'ears-l', 'ears-r'} & set(S) if any(e[1].startswith('Ear_') for e in extra) else set())
    if set(S)-used:
        log(f'  没有用到的 See-through 图层：{"、".join(sorted(set(S)-used))}')
    # the hat as both splits have it: See-through's alone runs on over the face
    locks_at = [names.index(n) for n in LOCKS if n in names]
    hat = [np.minimum(R[n][1], over([S[x] for x in parts[n] if x in S])[1]) for n in names[max(locks_at)+1:]
           if n in parts and any(x in S for x in parts[n])] if locks_at else []
    above = np.zeros((H, W), np.float32)               # our layers over the clothes at rest
    for l in layout[names.index('Body')+1:] if 'Body' in names else []:
        if l['visible'] and l['name'] in R:
            above = R[l['name']][1]+(1-R[l['name']][1])*above
    back = sleeves_under(S, B, above > .9, log)
    shapes, fshapes = st_shapes(S, R, H, W, np.maximum.reduce(hat) if hat else None, parts, back, log=log)
    shapes.update({n: shape for _, n, shape in extra})
    # the closed mouth and the nose are ours, as drawn in the art: See-through
    # draws them thinner and lopsided, with a faint haze over the whole canvas
    # (so a mesh too coarse for the mouth form), and the other mouths are ours.
    # The lash runs under the hair as a whole: a tip kept above it shows cut
    # off from the eye when the head turns towards that side
    for side in LASHES:
        tips = f'Eye_Open_Over_{side}'
        if tips in R:
            fshapes[tips] = (R[tips][0], np.zeros((H, W), np.float32))
    shapes.update(fshapes)
    # closed and smiling eyes as See-through draws them, when it has been run on
    # that variant: ours carry what the image model redrew beside the eye (a
    # stretch of the cheek line by the ear) and ragged edges
    shapes.update({n: v for n, v in expression_lashes(art, B, R, pad_top, log, S.get('face')).items() if n in R})
    vis = {l['name']: l['visible'] for l in layout}
    order = [l['name'] for l in layout][::-1]
    group = {l['name']: l['group'] for l in layout}
    shown = np.full((H, W), -1, np.int32)               # our layer that shows at rest
    for i, n in enumerate(order[::-1]):
        if vis[n]:
            shown[R[n][1] > .5] = len(order)-1-i
    under_locks = np.maximum.reduce([R[n][1] for n in LOCKS if n in R] or [np.zeros((H, W), np.float32)]) > .5
    cover = np.zeros((H, W), np.float32); covers = {}; moved = []
    gcover = {}                                          # cover by each group's layers
    for n in order:
        covers[n] = cover.copy()
        if n in parts and n in R and n in shapes:
            # a piece apart from what our split has of the part, hidden at rest
            # under the other half of the figure, is an item filed with the
            # wrong part (the beret's pompom with the blouse): left in, it
            # stays behind when the head moves off it
            other = 1-np.prod([1-c for g, c in gcover.items() if g != group[n]] or [np.ones((H, W))], 0)
            own = dilate(R[n][1] > .1, SPILL)
            rgb, a = shapes[n]
            loose = np.zeros((H, W), bool)
            for c in components(a > .5, SPILL_AREA):
                if not (c & own).any() and (other[c] > .5).mean() > .9:
                    loose |= c
            if loose.any():
                shapes[n] = (rgb, (a*(1-cv2.GaussianBlur(dilate(loose, 3).astype(np.float32), (0, 0), 1.))).astype(np.float32))
                log(f'  {n}：去掉藏在别的部件下、和本部件不相连的 {int(loose.sum())} px')
            # See-through also paints what it guesses is hidden. Kept where our
            # split has the part or a layer above hides it; elsewhere it would
            # show at rest over what the art shows there (a hat band painted
            # across the face). What it paints there as the art has it is an
            # item filed under the wrong part (hair clips with the hat): it goes
            # to our layer that shows there. The locks and features are cut
            # along our split already.
            keep = dilate((R[n][1] > .1) | (cover > .5), SPILL)
            rgb, a = shapes[n]
            stray = (a > .5) & ~keep
            if stray.sum() > SPILL_AREA:
                same = stray & (np.abs(rgb-B).max(2) < 50) & (shown >= 0)
                # each item whole to the layer most of it lies on: a clip split
                # between two locks would come apart when they swing
                to = {}
                for c in components(same, 200):               # whole items, not specks that match by chance
                    ks, counts = np.unique(shown[c], return_counts=True)
                    k = int(ks[np.argmax(counts)])
                    if group[order[k]] != group[n]:
                        # our split puts it with the other half of the figure
                        # (hair over a sleeve as clothes): See-through's reading
                        # stays, or it would not move with the rest of its part
                        keep |= c
                        continue
                    to[k] = to.get(k, np.zeros((H, W), bool)) | c
                stray &= ~keep
                for k, mk in sorted(to.items()):
                    moved.append((order[k], rgb, a*cv2.GaussianBlur(mk.astype(np.float32), (0, 0), 1.)))
                    log(f'  {n}：画在 {order[k]} 位置上的 {int(mk.sum())} px 归到 {order[k]}')
                if stray.sum() > SPILL_AREA:
                    cut = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.5)
                    shapes[n] = (rgb, (a*np.maximum(cut, keep)).astype(np.float32))
                    log(f'  {n}：去掉 See-through 画在原画别的部件上的 {int(stray.sum())} px')
            # the back hair under the locks, hidden at rest, painted by our split
            # and not by See-through: ours, or the page shows through there
            # when they swing (nothing lies below the back hair)
            gap = keep_large((R[n][1] > .5) & (shapes[n][1] < .5) & (cover > .98) & under_locks, 20)
            if n == 'Hair_Back' and gap.any():
                moved.append((n, R[n][0], R[n][1]*gap))
                log(f'  {n}：被盖住、See-through 没画的 {int(gap.sum())} px 用自拆')
        if vis[n]:
            a = shapes[n][1] if n in shapes else R[n][1]
            cover = cover+a*(1-cover)
            g = gcover.get(group[n], np.zeros((H, W), np.float32))
            gcover[group[n]] = g+a*(1-g)
    colour = {n: rgb.copy() for n, (rgb, a) in shapes.items()}
    for n, rgb, a in moved:
        if n in shapes:
            colour[n] = a[..., None]*rgb+(1-a[..., None])*colour[n]
            shapes[n] = (shapes[n][0], np.maximum(shapes[n][1], a).astype(np.float32))

    def fill(n, src, take, ref):
        colour[n] = fill_colour(colour[n], shapes[n][1], covers[n], src, take, ref)

    if (art/'V5-blank-face.png').exists():
        hidden = (covers['Face_Skin'] > .5) & (S['face'][1] > .02)
        fill('Face_Skin', load(art/'V5-blank-face.png', pad_top), erode(hidden, 2), S['face'][0])
    # a lock under another (or the hat) keeps See-through's front hair there:
    # our split's drawing, recoloured to it, looked no different
    for n in [n for n in order if n.startswith('Dangle_') and R[n][1].max() > .1]:
        # See-through draws the dangle on the clothes: under ours, the clothes
        # behind it from our split (V9), so it does not show twice when it swings
        g = 'Body' if group[n] == 'body' else 'Face_Skin'
        fill(g, R[g][0], dilate(R[n][1] > .1, 3), shapes[g][0])

    # A part See-through leaves out or gets wrong over a wide area (no trousers,
    # a neck that stops short inside the collar): there the layer our split
    # shows at rest is taken from our split, and See-through's layers above it
    # give way. Narrow differences are its drawing (a hem a little lower) and stay.
    rest = np.full((H, W, 3), 255., np.float32)
    for n in order[::-1]:
        if vis[n]:
            a = shapes[n][1] if n in shapes else R[n][1]
            rest = a[..., None]*(colour[n] if n in shapes else R[n][0])+(1-a[..., None])*rest
    # a pocket of page shut in by hair (between a curl and a sleeve) that
    # See-through paints over with hair: the page shows through there. Our
    # split may hold it as page-white figure, and copied in it shows as a
    # white patch on any other background
    top_hair = np.zeros((H, W), bool)
    for n in order[::-1]:
        if vis[n] and n in shapes:
            on = shapes[n][1] > .5
            top_hair = np.where(on, n.startswith('Hair_'), top_hair)
    paper = (B.min(2) > 240) & (np.ptp(B, 2) < 8)
    # (filed with the hair by our split too: page white it files with the
    # clothes is a white collar under a lock, and stays)
    is_hair = np.array([n.startswith('Hair_') for n in order])
    ours_hair = (shown >= 0) & is_hair[np.maximum(shown, 0)]
    pocket = keep_large(paper & top_hair & ours_hair & (lum(rest) < lum(B)-60), 12)
    if pocket.any():
        cut = 1-np.clip(cv2.GaussianBlur(dilate(pocket, 1).astype(np.float32), (0, 0), .7), 0, 1)
        for n in order:
            if n in shapes:
                shapes[n] = (shapes[n][0], (shapes[n][1]*cut).astype(np.float32))
        rest = cut[..., None]*rest+(1-cut[..., None])*255.
        log(f'  头发围住的白纸缝挖空：{int(pocket.sum())} px')
    off = (np.abs(rest-B).max(2) > MISS) & (figure_alpha(B) > .5)
    # or nothing drawn where our split has the figure: on the white page a gap
    # over pale skin is too close in colour to show (the neck See-through ends
    # short of the collar). Not over page white: our split may hold a patch of
    # page shut in by the hair (between twin tails and the neck) as figure
    a_st, a_own = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for n in order[::-1]:
        if vis[n]:
            a = shapes[n][1] if n in shapes else R[n][1]
            a_st = a+(1-a)*a_st
            a_own = R[n][1]+(1-R[n][1])*a_own
    off |= (a_st < .5) & (a_own > .5) & ~paper & ~dilate(pocket, 2)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*MISS_WIDTH+1, 2*MISS_WIDTH+1))
    wrong = keep_large(cv2.morphologyEx(off.astype(np.uint8), cv2.MORPH_OPEN, disk) > 0, MISS_AREA)
    if wrong.any():
        near = dilate(off, 2)
        for _ in range(20):                       # and the narrow ragged edge that runs on from it
            wrong = dilate(wrong, 2) & near
        wrong = dilate(wrong, 4)
        # a layer is taken from our split where See-through left it out (mostly
        # bare there) or drew it wrong over a wide area (trousers as a dark
        # block); along an edge, where it drew it its own way, its drawing
        # stays: our back hair along a sleeve carries the sleeve's outline
        take = np.zeros((H, W), bool)
        for c in components(wrong, 1):
            for k in np.unique(shown[c]):
                px = c & (shown == k)
                if k < 0 or order[k] not in shapes:
                    continue
                bare = (shapes[order[k]][1][px] < .5).mean() > .3
                wide = (cv2.morphologyEx(_u8(px & off), cv2.MORPH_OPEN, disk) > 0).sum() >= MISS_AREA
                if bare or wide:
                    take |= px
        wrong = take
        w = cv2.GaussianBlur(wrong.astype(np.float32), (0, 0), 2.)
        for k in np.unique(shown[wrong]):
            n = order[k]
            if k < 0 or n not in shapes:
                continue
            m = w*(shown == k)
            a = shapes[n][1]
            # holes left inside the part, where ours has it and it shows at rest
            # (the page under them is a near colour, so they were not off enough)
            holes = fill_holes(np.maximum(a, m) > .5) & ~(np.maximum(a, m) > .5) & (R[n][1] > .5) & (shown == k)
            if n.startswith('Hair_'):
                holes &= ~paper                         # a gap between strands the art shows as page stays open
            m = np.maximum(m, holes.astype(np.float32))
            # where See-through has nothing, our colour outright (its colour there is no colour)
            mc = np.where(a < .1, (m > 0).astype(np.float32), m)
            colour[n] = mc[..., None]*R[n][0]+(1-mc[..., None])*colour[n]
            shapes[n] = (shapes[n][0], (m*R[n][1]+(1-m)*a).astype(np.float32))
            for u in order[:k]:
                if vis[u] and u in shapes:
                    shapes[u] = (shapes[u][0], (shapes[u][1]*(1-m)).astype(np.float32))
            # and on a little under the layers above it, as far as ours has it:
            # their soft edge then lies on it, not on the page (a dotted seam
            # where the neck taken from ours meets the collar)
            a_up = 1-np.prod([1-(shapes[u][1] if u in shapes else R[u][1]) for u in order[:k] if vis[u]]
                             or [np.ones((H, W), np.float32)], 0)
            a_all = 1-np.prod([1-(shapes[u][1] if u in shapes else R[u][1]) for u in order if vis[u]], 0)
            # only where the page still shows a little through the two edges
            under = dilate(m > .05, 4) & (R[n][1] > .5) & dilate(a_up > .5, 4) & (shapes[n][1] < .99) & (a_all < .97)
            if under.any():
                colour[n] = np.where((under & (shapes[n][1] < .5))[..., None], R[n][0], colour[n])
                shapes[n] = (shapes[n][0], np.where(under, np.maximum(shapes[n][1], R[n][1]), shapes[n][1]).astype(np.float32))
            log(f'  {n}：See-through 缺画或画错的 {int((wrong & (shown == k)).sum())} px'
                +(f'、内部的洞 {int(holes.sum())} px' if holes.any() else '')+' 用自拆')

    if 'Glasses' in shapes:
        # the image model redraws the glasses a little off in every edit, so bits of
        # the frame land in the features (an arc over the closed eye, the bridge on
        # the nose) and on the skin; they would come apart from the glasses when
        # the eyes close or the head turns. Under the glasses they go, and the
        # skin there is filled from around (hidden at rest either way)
        on = dilate(shapes['Glasses'][1] > .1, 2)
        cut = 1-np.clip(cv2.GaussianBlur(on.astype(np.float32), (0, 0), 1.), 0, 1)
        along = dilate(shapes['Glasses'][1] > .1, FRAME_NEAR)
        dropped = 0
        for n in order:
            if n.startswith(('Eye_', 'Iris_', 'Brow_', 'Nose', 'Mouth_')):
                src = shapes if n in shapes else R
                a = src[n][1]*cut
                if n.startswith(('Nose', 'Mouth_')) and (a > .5).any():
                    # bits of frame our split put in the nose or mouth, drawn a
                    # pixel or two off the glasses, are only shaved by the cut:
                    # they showed as a dashed arc by the nose when the head
                    # turned (蓝贝雷帽). Near the frame only the feature's own
                    # body stays (faint pixels join the bits to it, so a piece
                    # by piece rule kept them)
                    n_c, comp, st, _ = cv2.connectedComponentsWithStats((a > .5).astype(np.uint8), connectivity=8)
                    body = dilate(comp == 1+int(np.argmax(st[1:, cv2.CC_STAT_AREA])), 2)
                    bits = along & ~body & (a > 0)
                    dropped += int((bits & (a > .1)).sum())
                    a = a*~bits
                src[n] = (src[n][0], a.astype(np.float32))
        if 'Face_Skin' in shapes:
            m = _u8(dilate(on, 1) & (shapes['Face_Skin'][1] > .5))
            colour['Face_Skin'] = cv2.inpaint(np.clip(colour['Face_Skin'], 0, 255).astype(np.uint8), m, 5,
                                              cv2.INPAINT_TELEA).astype(np.float32)
        log(f'  Glasses：五官和脸皮上的镜框线去掉，{int(on.sum())} px'
            +(f'；鼻子和嘴里贴着镜框的碎块 {dropped} px' if dropped else ''))

    cut_out = np.zeros((H, W), bool)                    # taken out on purpose: not a gap to fill
    if 'Hair_Back' in shapes and 'Body' in shapes:
        # long hair shows beside the neck and outside the arms. Seen through a
        # gap between an arm and the torso it reads as loose bits that change
        # shape as it swings: it goes from there, and as far round it as a
        # swing carries it (behind the arm and the torso, hidden either way)
        body = shapes['Body'][1] > .5
        neck = dilate(shapes['Neck'][1] > .5, 10) if 'Neck' in shapes else np.zeros((H, W), bool)
        rows_on = np.nonzero(body.any(1))[0]
        gap = np.zeros((H, W), bool)
        for y in rows_on:
            xs = np.nonzero(body[y])[0]
            gap[y, xs[0]:xs[-1]+1] = ~body[y, xs[0]:xs[-1]+1]
        low = (rows_on[0]+rows_on[-1])//2
        gaps = [c for c in components(gap & (shapes['Hair_Back'][1] > .1), 80)
                if not (c & neck).any() and np.nonzero(c)[0].min() > low]
        if gaps:
            off_hair = dilate(np.logical_or.reduce(gaps), 30)
            cut_out |= off_hair
            cut = 1-np.clip(cv2.GaussianBlur(off_hair.astype(np.float32), (0, 0), 1.), 0, 1)
            shapes['Hair_Back'] = (shapes['Hair_Back'][0], (shapes['Hair_Back'][1]*cut).astype(np.float32))
            log(f'  Hair_Back：手臂和身体之间露出的长发去掉，{len(gaps)} 处')

    # a narrow gap See-through leaves between its parts (the hair between a hair
    # tie and a headband): the background shows through it at rest. The art goes
    # in, on the lowest layer our split has there, so what lies above covers it
    # as before. Only what is too narrow for the check above (a wide one is
    # taken from our split there), and not next to the page (or white clothes):
    # a gap between strands the art shows as page stays open
    a_rest = np.zeros((H, W), np.float32)
    for n in order[::-1]:
        if vis[n]:
            a = shapes[n][1] if n in shapes else R[n][1]
            a_rest = a+(1-a)*a_rest
    gap = (a_rest < .5) & (figure_alpha(B) > .5) & ~dilate(paper, 2) & ~cut_out
    gap[:2] = gap[-2:] = False; gap[:, :2] = gap[:, -2:] = False     # the canvas border, cut on purpose
    thin = gap
    gap = cv2.morphologyEx(_u8(gap), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0   # not a sliver along an outline
    wide = cv2.morphologyEx(_u8(gap), cv2.MORPH_OPEN, disk) > 0
    filled = []
    for c in components(gap, 12):
        if (c & wide).any():
            continue
        for _ in range(40):                              # with the thin ends it runs into
            grown = dilate(c, 1) & thin
            if grown.sum() == c.sum():
                break
            c = grown
        under = [n for n in order if n in shapes and vis[n] and (R[n][1][c] > .5).mean() > .5]
        if under:
            n = under[-1]
            # and the half-covered pixels round it, or a pale line stays along its edge
            m = np.clip(cv2.GaussianBlur((c | (dilate(c, 2) & (a_rest < .9))).astype(np.float32), (0, 0), .5), 0, 1)
            colour[n] = m[..., None]*B+(1-m[..., None])*colour[n]
            shapes[n] = (shapes[n][0], np.maximum(shapes[n][1], m).astype(np.float32))
            filled.append(f'{n} {int(c.sum())} px')
    if filled:
        log(f'  静止时露底的窄缝用原画补上：{"、".join(filled)}')
    if 'Face_Skin' in shapes:
        # a pinhole in the face skin, closed in by the skin itself, that nothing
        # covers at rest (a pure white highlight between two strands of the
        # bangs: page white to the checks above): the skin round it fills it
        fs = shapes['Face_Skin'][1] > .5
        hole = fill_holes(fs, 60) & ~fs & (a_rest < .5)
        if hole.any():
            # with the half-transparent ring round it: left, it shows as a pale
            # ring when the bangs move off it with the head
            m = hole | (dilate(hole, 3) & (shapes['Face_Skin'][1] < .99))
            colour['Face_Skin'] = cv2.inpaint(np.clip(colour['Face_Skin'], 0, 255).astype(np.uint8), _u8(m), 3,
                                              cv2.INPAINT_TELEA).astype(np.float32)
            shapes['Face_Skin'] = (shapes['Face_Skin'][0], np.maximum(shapes['Face_Skin'][1], m).astype(np.float32))
            log(f'  Face_Skin：脸上被皮肤围住的小洞补上，{int(hole.sum())} px')

    s1 = art/'S1-segment.png'
    s1 = align_label(load(s1, pad_top), B)[0] if s1.exists() and 'Hair_Back' in shapes else None
    tails = twin_tails(s1) if s1 is not None else []
    if tails:
        # twin tails swing from their hair ties, each on its own. See-through has
        # them in one layer with the top of the head: each pixel of it goes to
        # the nearest of the two tails or the rest of the hair as S1 paints them,
        # hidden pixels too, behind the face always to the head
        rgb, a = shapes['Hair_Back']
        head = np.abs(s1-np.float32(PALETTE['hair'])).max(2) < 60
        if 'Face_Skin' in shapes:
            head |= shapes['Face_Skin'][1] > .5
        for n in ('Ear_L', 'Ear_R'):
            if n in shapes:
                head |= shapes[n][1] > .5
        owner = np.stack([cv2.distanceTransform(_u8(~m), cv2.DIST_L2, 5) for m in (head, *tails)]).argmin(0)
        # a loose strand across the line between them goes whole to the part it
        # hangs from (the solid hair at its upper end), or it comes apart in a swing
        solid = cv2.morphologyEx(_u8(a > .5), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        rows_ = np.arange(H)[:, None]
        for c in components((a > .5) & ~solid, 20):
            ys = np.nonzero(c)[0]
            top = c & (rows_ <= ys.min()+max(3, .15*np.ptp(ys)))
            root = dilate(top, 3) & solid
            ks, counts = np.unique(owner[root if root.any() else top], return_counts=True)
            owner[dilate(c, 2) & ~solid] = ks[counts.argmax()]
        at = order.index('Hair_Back')
        for k, n in ((1, 'Hair_Tail_L'), (2, 'Hair_Tail_R')):
            mine = owner == k
            body = max(components((a > .02) & mine, 1), key=lambda c: c.sum())
            mine &= dilate(body, 3)                    # specks of haze far off (a canvas corner) go
            shapes[n] = (rgb, (a*mine).astype(np.float32))
            colour[n] = colour['Hair_Back']
            group[n], vis[n] = group['Hair_Back'], True
        order[at:at] = ['Hair_Tail_L', 'Hair_Tail_R']                 # over the head's back hair
        # the head's back hair runs on 12 px under the tails, where the hair is
        # whole (not along their outline): a tail swinging off it shows hair
        under = (cv2.distanceTransform(_u8(owner != 0), cv2.DIST_L2, 5) < 12) & erode(a > .5, 3)
        under = np.clip(cv2.GaussianBlur(under.astype(np.float32), (0, 0), 1.5), 0, 1)
        shapes['Hair_Back'] = (rgb, (a*np.maximum(owner == 0, under)).astype(np.float32))
        log(f"  Hair_Tail_L/R：双马尾从后发里分出来，{int((shapes['Hair_Tail_L'][1] > .5).sum())} / "
            f"{int((shapes['Hair_Tail_R'][1] > .5).sum())} px")

    stack = Stack(B)
    for n in order:
        if n in shapes:
            stack.add(n, group[n], np.clip(colour[n], 0, 255), shapes[n][1], vis[n])
            stack.given.add(n)
        else:
            stack.add(n, group[n], R[n][0], R[n][1], vis[n])      # expressions: our split
            if n.startswith(SOFT_EDGE):
                stack.soft.add(n)
    layers = stack.save(out)
    rest = rest_image(layers)
    fig = figure_alpha(B) > .5
    err = np.abs(rest-B).max(2)*fig
    log(f'  See-through 原样：静止与原画（人物范围）平均差 {err.mean():.2f}（0–255），按设计不追原画')
    sheet(layers, B, out/'拆层总览.png')
    meta = dict(pad_top=pad_top, size=[W, H], layers=[l[0] for l in layers][::-1],
                rest_max_diff=round(float(err.max()), 2), seethrough='as_drawn')
    (out/'split.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n')
    return layers


MODELSCOPE = 'https://studio-ljsabc-see-through.api-inference.modelscope.net'
HUGGINGFACE = '24yearsold/see-through-demo'
MAX_RES = {'Hugging Face': 1280, 'ModelScope': 1536}


def modelscope_token():
    import os
    path = Path('~/.cache/modelscope/token').expanduser()
    return os.environ.get('MODELSCOPE_API_TOKEN') or (path.read_text().strip() if path.exists() else None)


def head_box(folder, res):
    """The head in a See-through run of the same image (any site): its face
    and ears, as the body pass's head layer has it, at resolution res."""
    boxes = []
    for n in ('face', 'ears', 'ears-l', 'ears-r'):
        p = Path(folder)/f'{n}.png'
        if p.exists():
            a = np.asarray(Image.open(p).convert('RGBA'))[..., 3] > 128
            if a.any():
                ys, xs = np.nonzero(a)
                boxes.append((xs.min(), ys.min(), xs.max()+1, ys.max()+1, a.shape[1]))
    if not boxes:
        raise SystemExit(f'{folder} 里没有脸和耳朵的图层，找不到头')
    k = res/boxes[0][4]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    return [int(x0*k), int(y0*k), int((x1-x0)*k), int((y1-y0)*k)]


def fetch_local(image, out, res=None, seed=42, head_from=None, log=print):
    """See-through on this machine: seethrough_local.py with See-through's
    own Python (SEETHROUGH_DIR, its .venv or SEETHROUGH_PYTHON)."""
    import os, shutil, subprocess, tempfile
    home = os.environ.get('SEETHROUGH_DIR')
    if not home or not (Path(home).expanduser()/'common').is_dir():
        raise SystemExit('本机跑 See-through：把环境变量 SEETHROUGH_DIR 指向 See-through 的目录（装法见 references/出图.md）')
    home = Path(home).expanduser()
    py = Path(os.environ.get('SEETHROUGH_PYTHON') or home/'.venv/bin/python').expanduser()
    if not py.exists():
        raise SystemExit(f'找不到 See-through 的 Python：{py}（或用 SEETHROUGH_PYTHON 指定）')
    r = res or 1280
    image = Path(image).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [str(py), str(Path(__file__).with_name('seethrough_local.py')), '--srcp', str(image),
               '--save_dir', tmp, '--resolution', str(r), '--seed', str(seed)]
        if head_from:
            cmd += ['--head-box', ','.join(map(str, head_box(head_from, r)))]
        log(f'  See-through（本机），分辨率 {r}'+('，只拆头部' if head_from else ''))
        env = {**os.environ, 'PYTORCH_ENABLE_MPS_FALLBACK': '1',
               # the MPS allocator keeps what it freed (25 GB held for 10 GB in use)
               'PYTORCH_MPS_HIGH_WATERMARK_RATIO': os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO', '1.0'),
               'PYTORCH_MPS_LOW_WATERMARK_RATIO': os.environ.get('PYTORCH_MPS_LOW_WATERMARK_RATIO', '0.6')}
        if subprocess.run(cmd, cwd=home, env=env).returncode:
            raise SystemExit('See-through 没有跑成（本机），见上面的输出')
        if not head_from:
            return unpack(Path(tmp)/f'{image.stem}.psd', out, log)
        for t in HEAD_TAGS:
            p = Path(tmp)/image.stem/f'{t}.png'
            if p.exists():
                shutil.copy(p, out/p.name)
                log(f'  {t}')
    return out


def fetch(image, out, res=None, seed=42, site='auto', head_from=None, log=print):
    """Run See-through (a demo: Hugging Face, ModelScope when that fails; or
    this machine) and write its layers as PNGs."""
    import os
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if Path(image).suffix.lower() == '.psd':
        return unpack(image, out, log)
    if site == 'local':
        return fetch_local(image, out, res, seed, head_from, log)
    if head_from:
        raise SystemExit('--head-from 只用于本机（--site local）')
    try:
        from gradio_client import Client, handle_file
        import psd_tools  # noqa: F401  (unpack needs it; fail before the GPU run, not after)
    except ImportError:
        raise SystemExit('需要两个库：pip install gradio_client psd-tools')
    import httpx
    # httpx waits 5 s by default; through a slow proxy the upload or the queue
    # reply can take longer, and a job dropped after it was queued still uses
    # up the day's GPU time. So: long waits, and only a connection that never
    # got through is tried again.
    wait = dict(httpx_kwargs={'timeout': httpx.Timeout(300., connect=30.)})
    hf_token = os.environ.get('HF_TOKEN')
    if not hf_token:
        try:                                                   # saved by `hf auth login` (~/.cache/huggingface/token)
            from huggingface_hub import get_token
            hf_token = get_token()
        except ImportError:
            pass
    ms_token = modelscope_token()

    def hugging_face():
        try:
            return Client(HUGGINGFACE, hf_token=hf_token, **wait)
        except TypeError:
            return Client(HUGGINGFACE, token=hf_token, **wait)

    # token=False: gradio_client would otherwise send the saved Hugging Face
    # token along, and ModelScope refuses the call with it
    modelscope = lambda: Client(MODELSCOPE, token=False, headers={'Authorization': f'Bearer {ms_token}'}, **wait)
    sites = {'hf': [('Hugging Face', hugging_face)], 'modelscope': [('ModelScope', modelscope)]}.get(site)
    if sites is None:                                           # auto: Hugging Face first, ModelScope when it fails
        sites = [('Hugging Face', hugging_face)]+([('ModelScope', modelscope)] if ms_token else [])
    if any(n == 'ModelScope' for n, _ in sites) and not ms_token:
        raise SystemExit('魔搭需要访问令牌：放进 MODELSCOPE_API_TOKEN 或 ~/.cache/modelscope/token')
    psd, errors = None, []
    for name, connect in sites:
        r = min(res or MAX_RES[name], MAX_RES[name])
        log(f'  See-through（{name}），分辨率 {r}')
        for attempt in range(3):
            try:
                psd, _ = connect().predict(handle_file(str(image)), r, seed, True, api_name='/inference')
                break
            except Exception as e:                             # quota, queue, network
                if attempt < 2 and isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
                    log(f'  连接失败（{e}），重试')
                    continue
                errors.append(f'{name}：{e}')
                log(f'  {name} 没有跑成：{e}')
                break
        if psd:
            break
    if not psd:
        hint = ''
        if not hf_token:
            hint += '\nHugging Face 不登录的额度不够跑一次：用免费账号建一个 Read token，放进 HF_TOKEN 或 ~/.cache/huggingface/token'
        if not ms_token:
            hint += '\n备用：魔搭（modelscope.cn）账号的访问令牌，放进 MODELSCOPE_API_TOKEN 或 ~/.cache/modelscope/token'
        raise SystemExit('See-through 没有跑成。\n'+'\n'.join(errors)+hint)
    return unpack(psd, out, log)


def unpack(psd, out, log=print):
    """One full-canvas PNG per layer of a See-through PSD."""
    import shutil
    try:
        from psd_tools import PSDImage
    except ImportError:
        raise SystemExit('需要 psd-tools：pip install psd-tools')
    keep = out.parent/f'{out.name}.psd'                 # seethrough.psd, seethrough-D5-eyes-closed.psd
    if Path(psd).resolve() != keep.resolve():
        shutil.copy(psd, keep)
    doc = PSDImage.open(psd)
    for layer in doc.descendants():
        if layer.is_group():
            continue
        im = layer.topil()
        if im is None:
            continue
        full = Image.new('RGBA', doc.size, (0, 0, 0, 0))
        full.paste(im.convert('RGBA'), (layer.left, layer.top))
        full.save(out/f'{layer.name.replace("/", "_")}.png')
        log(f'  {layer.name}')
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch'); f.add_argument('image'); f.add_argument('out')
    f.add_argument('--res', type=int, default=None); f.add_argument('--seed', type=int, default=42)
    f.add_argument('--site', choices=['auto', 'hf', 'modelscope', 'local'], default='auto')
    f.add_argument('--head-from', default=None, help='local: a See-through folder of the image this one is a variant of; head pass only')
    b = sub.add_parser('restore-back', help="back hair to See-through's own drawing, on a folder split before")
    b.add_argument('art'); b.add_argument('layers'); b.add_argument('--seethrough', default=None)
    p = sub.add_parser('split'); p.add_argument('art'); p.add_argument('base'); p.add_argument('out')
    p.add_argument('--pad-top', type=int, default=0)
    a = ap.parse_args()
    if a.cmd == 'fetch':
        fetch(a.image, a.out, a.res, a.seed, a.site, a.head_from)
    elif a.cmd == 'restore-back':
        restore_back(a.art, a.layers, a.seethrough)
    else:
        plan_as_drawn(a.art, a.base, a.out, a.pad_top)


if __name__ == '__main__':
    main()
