"""Hidden fills and fixes for the per-part turn: <character folder>/filled.

  python -m rigkit.fills CHARACTER_JSON

Run after estimate (and check_art), before prepare. Writes the drawn layers
with what the turn and the hair swing uncover, and points the character's
art there; the drawn layers' folder is kept as art_drawn and a second run
starts from it. The front view does not change.

  Hat_Behind       the hat's sides below where the side locks come out from
                   under it: they wrap the head behind those locks, so they
                   are drawn under the side hair (Hat keeps the rest).
  back hair        behind a side lock, where See-through painted it in
                   another colour (pink behind a blonde lock), it takes that
                   lock's colours in their shadow tone: a lock swinging off
                   shows it. Small holes between its strands are closed where
                   the front view covers them (a lock moving off them would
                   show the background).
  closed / smiling eyes
                   loose pieces (bits of the glasses or hair See-through put
                   there) are dropped: on a turn they float.

A dark copy of each side lock under it (12-04) is no longer made: where it
showed it looked like a second, cut-off lock; the back hair itself reads as
the hair's dark side.
"""
import json, sys
from pathlib import Path
import numpy as np
import cv2

DARKER = .88
EYE_FAR = .08     # x W: a closed / smiling eye layer's loose pieces this far from its main shape go
EYE_GLARE = 215   # ... and light ones (glasses glare) not touching it
EYE_SPECK = 10    # ... and specks under this many px not touching it
EYE_SOLID = 120   # ... and faint pixels (alpha under this) not next to solid ones
FOREIGN_HUE = 18   # OpenCV hue units (2 degrees each)
HOLE_MAX = 1500   # px: holes in the back hair up to this size are closed
HAT_RAMP = 14     # px over which a hat's side hands over to the part behind the locks
CLIP_THICK = 4.5   # px, 2 x area / outline: a clip is a blob, not a strand (strand ends 2-4, clips 5.6-8.5)
CLIP_SAT = 25      # a clip is this much more saturated than the hair's median (clips +41..+109, a pink sheen +0)


def _read(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


def _k(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))


def accessory_mask(bgra):
    """What is not hair on a hair layer (clips, pins): pixels far from the
    layer's main hue and saturated seed the mask, which grows into the
    saturated and dark pixels around them (the clip's face and outline).
    None when there is nothing."""
    a = bgra[:, :, 3] > 200
    hsv = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(int), hsv[:, :, 1], hsv[:, :, 2]
    mode = np.bincount(h[a], minlength=180).argmax()
    dist = np.minimum(np.abs(h-mode), 180-np.abs(h-mode))
    seed = (a & (dist > 30) & (s > 60)).astype(np.uint8)
    # a clip is a blob more saturated than the hair. Hair whose colour shifts
    # toward its tips shifts hue too: peach ends come in thin streaks (毛线帽),
    # a pink sheen is no more saturated than the rest of the hair (蓝贝雷帽,
    # where half the bangs were held as one rigid clip and kinked on a turn)
    s_hair = float(np.median(s[a])) if a.any() else 0.
    n, lab, st, _ = cv2.connectedComponentsWithStats(seed)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        m = lab[y:y+h, x:x+w] == i
        cnt = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        thick = 2*area/max(sum(cv2.arcLength(c, True) for c in cnt), 1.)
        if thick < CLIP_THICK or np.median(s[y:y+h, x:x+w][m]) < s_hair+CLIP_SAT:
            seed[y:y+h, x:x+w][m] = 0
    k = _k
    # clips in the hair's own hue (a blue pin on blue hair): blobs both
    # saturated and bright (the hair's saturated strand lines are dark)
    thick = cv2.morphologyEx((a & (s > 120) & (v > 200)).astype(np.uint8), cv2.MORPH_CLOSE, k(3))
    thick = cv2.morphologyEx(thick, cv2.MORPH_OPEN, k(2))
    n, lab, st, _ = cv2.connectedComponentsWithStats(thick)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 60:
            seed[lab == i] = 1
    if seed.sum() < 20:
        return None
    mask = cv2.dilate(seed, k(6)) | (cv2.dilate(seed, k(18)) & ((s > 120) | (v < 150)).astype(np.uint8))
    return cv2.dilate(mask, k(2)) & a.astype(np.uint8)


def _half_width(tex, d):
    fa = _read(tex['Face_Skin'])[:, :, 3] > 128
    feat = d['head']['features']
    xs = np.where(fa[int(round(.5*(feat['eye_L'][1]+feat['eye_R'][1])))])[0]
    return .5*(xs[-1]-xs[0])


def _clean_eyes(layout, tex, d, new_art):
    """Loose pieces in the closed / smiling eye layers: See-through, splitting
    the closed-eye picture, puts bits of the glasses (rim, glare) and of the
    hair near the eye into the eye layer. In the front view they lie over the
    same thing in the other layers; on a turn they move with the eye and float.
    A piece goes when it is far from the eye's main shape, or light (glare)
    or a speck and not touching it; the crease line and the lashes' tips stay."""
    W = _half_width(tex, d)
    for l in layout['layers']:
        nm = l['name']
        if not nm.startswith(('Eye_Closed_', 'Eye_Smile_')) or nm not in tex:
            continue
        im = _read(tex[nm])
        a = im[:, :, 3]
        n, lab, st, _ = cv2.connectedComponentsWithStats((a > 20).astype(np.uint8), connectivity=8)
        if n <= 2:
            continue
        main = 1+int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        dist = cv2.distanceTransform((lab != main).astype(np.uint8), cv2.DIST_L2, 5)
        drop = np.zeros(n, bool)
        for i in range(1, n):
            if i == main:
                continue
            m = lab == i
            near = dist[m].min()
            drop[i] = (near > EYE_FAR*W or (im[:, :, :3][m].mean() > EYE_GLARE and near > 3)
                       or (st[i, cv2.CC_STAT_AREA] < EYE_SPECK and near > 2))
        # and whatever faint is left away from what stays (their fringes), and
        # faint trails hanging off it (a rim's dotted edge reaching the lashes)
        stay = cv2.dilate(((lab > 0) & ~np.isin(lab, np.nonzero(drop)[0])).astype(np.uint8), _k(3)) > 0
        solid = cv2.dilate((a >= EYE_SOLID).astype(np.uint8), _k(2)) > 0
        gone = (a > 0) & (~stay | ~solid)
        if not gone.any():
            continue
        im[gone, 3] = 0
        out = new_art/'parts'/f'{nm}.png'
        cv2.imwrite(str(out), im)
        tex[nm] = out
        l['texture'] = str(out.resolve())
        print(f'{nm}: dropped {int(drop.sum())} of {n-2} loose pieces', flush=True)


def _close_holes(layout, tex, new_art):
    """Close the back hair's small enclosed holes that the layers drawn above
    cover in the front view (so the front view does not change)."""
    names = [l['name'] for l in layout['layers']]
    for i, l in enumerate(layout['layers']):
        if not l['name'].startswith('Hair_Back'):
            continue
        img = _read(tex[l['name']])
        a = img[:, :, 3]
        n, lab, st, _ = cv2.connectedComponentsWithStats((a < 128).astype(np.uint8), connectivity=4)
        Hh, Ww = a.shape
        cover = np.zeros(a.shape, np.float32)
        for m in layout['layers'][i+1:]:
            if m['name'] in tex and m.get('visible', True):
                cover = np.maximum(cover, _read(tex[m['name']])[:, :, 3]/255.)
        hole = np.zeros(a.shape, bool)
        for k in range(1, n):
            x, y, w, h, area = st[k]
            if area > HOLE_MAX or x == 0 or y == 0 or x+w >= Ww or y+h >= Hh:
                continue
            m = lab == k
            if (cover[m] > .97).mean() < .97:
                continue                       # seen in the front view
            hole |= m
        if not hole.any():
            continue
        hole = cv2.dilate(hole.astype(np.uint8), _k(1)) > 0
        hole &= a < 255
        bgr = cv2.inpaint(img[:, :, :3], (a < 200).astype(np.uint8)*255, 5, cv2.INPAINT_TELEA)
        img[hole, :3] = bgr[hole]
        img[hole, 3] = 255
        p = new_art/'parts'/f"{l['name']}.png"
        cv2.imwrite(str(p), img)
        l['texture'] = str(p.resolve())
        tex[l['name']] = p
        print(f"{l['name']}: closed {int(hole.sum())} px of holes")


def _shade_ratio(imgs):
    """Per-channel factor that darkens the front hair to DARKER of its
    brightness along its own shadow tone (the artist's darker hair colour;
    a light hair times a flat factor reads as grey). From the main hue only,
    not a gradient into another colour at the ends; failing that, the main
    colour darkened with a little more saturation."""
    px = np.concatenate([im[im[:, :, 3] > 200, :3] for im in imgs])
    if len(px) < 200:
        return np.float32(DARKER)
    hsv = cv2.cvtColor(px[None], cv2.COLOR_BGR2HSV)[0].astype(np.float32)
    w = np.array([.114, .587, .299], np.float32)                    # BGR
    lum = px.astype(np.float32)@w
    q = np.percentile(lum, [50, 90])
    top = (lum >= q[0]) & (lum <= q[1])
    h0 = np.median(hsv[top, 0])
    main = np.abs((hsv[:, 0]-h0+90) % 180-90) < 8
    base = np.median(px[top & main], 0).astype(np.float32)
    pm, lm = px[main].astype(np.float32), lum[main]
    if len(pm) >= 200:
        q = np.percentile(lm, [10, 35])
        shade = np.median(pm[(lm >= q[0]) & (lm <= q[1])], 0)
        r = np.clip(shade/np.maximum(base, 1.), .3, 1.)
        lr = float(r@w)
        if lr < .97:
            return (r**(np.log(DARKER)/np.log(lr))).astype(np.float32)
    b = cv2.cvtColor(base.astype(np.uint8)[None, None], cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
    b[1] = min(b[1]*1.15+8, 255)
    b[2] *= DARKER
    c = cv2.cvtColor(b.astype(np.uint8)[None, None], cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)
    return np.clip(c/np.maximum(base, 1.), .3, 1.).astype(np.float32)


def _split_hat(layout, tex, d, new_art):
    """Hat_Behind: the hat's sides below the row where each side lock comes
    out from under it, beside and outside that lock (they wrap the head
    behind it). Hat keeps the rest, fading out over HAT_RAMP px; drawn over
    the part behind, the front view does not change."""
    if 'Hat' not in tex:
        return None
    img = _read(tex['Hat'])
    a = img[:, :, 3].astype(np.float32)/255
    H, W = a.shape
    rows, cols = np.arange(H)[:, None], np.arange(W)[None, :]
    cx = d['head']['face']['centre'][0]
    t = np.zeros_like(a)
    for side in 'LR':
        nm = f'Hair_Side_{side}'
        if nm not in tex:
            continue
        lock = _read(tex[nm])[:, :, 3] > 128
        both = lock & (a > .5)
        if both.sum() < 20:
            continue                       # the lock does not start under the hat
        y_root = np.nonzero(both.any(1))[0].max()
        xs = np.nonzero(lock.any(0))[0]
        sd = 1. if xs.mean() > cx else -1.
        x_in = xs.min() if sd > 0 else xs.max()
        lateral = sd*(cols-x_in) >= 0
        t = np.maximum(t, np.clip((rows-y_root)/HAT_RAMP, 0, 1)*lateral)
    if not (t > 0).any():
        return None
    t = t*t*(3-2*t)
    # front a(1-t) over back b gives a again where b = a t / (1 - a + a t)
    front = img.copy()
    front[:, :, 3] = np.round(255*a*(1-t)).astype(np.uint8)
    back = img.copy()
    b = a*t/np.maximum(1-a+a*t, 1e-6)
    back[:, :, 3] = np.round(255*np.clip(b, 0, 1)).astype(np.uint8)
    pf, pb = new_art/'parts'/'Hat.png', new_art/'parts'/'Hat_Behind.png'
    cv2.imwrite(str(pf), front)
    cv2.imwrite(str(pb), back)
    for l in layout['layers']:
        if l['name'] == 'Hat':
            l['texture'] = str(pf.resolve())
    tex['Hat_Front_Only'] = pf
    return dict(name='Hat_Behind', texture=str(pb.resolve()), group='head', visible=True)


def fill(char_path, log=print):
    """Write <character folder>/filled: the drawn layers with the hidden
    fills and fixes, and point the character's art there (the drawn layers'
    folder is kept as art_drawn; running again starts from it)."""
    import os, shutil
    cj = Path(char_path).resolve()
    d = json.loads(cj.read_text())
    drawn = d.get('art_drawn', d['art'])
    art = (cj.parent/drawn).resolve()
    new_art = cj.parent/'filled'
    if new_art.resolve() == art:
        raise SystemExit('角色的图层文件夹就叫 filled：改个名字再跑')
    if new_art.exists():
        shutil.rmtree(new_art)
    layout = json.loads((art/'layout.json').read_text())
    for l in layout['layers']:
        l['texture'] = str((art/l['texture']).resolve())
    tex = {l['name']: Path(l['texture']) for l in layout['layers']}
    (new_art/'parts').mkdir(parents=True)
    # other files the character points into its art folder (eye masks...)
    for f in art.rglob('*'):
        if f.is_file() and f.name != 'layout.json' and not (new_art/f.relative_to(art)).exists():
            (new_art/f.relative_to(art)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, new_art/f.relative_to(art))
    _close_holes(layout, tex, new_art)
    _clean_eyes(layout, tex, d, new_art)
    added = []
    # what the layers over the back hair cover in the front view
    ib = next(k for k, l in enumerate(layout['layers']) if l['name'].startswith('Hair_Back'))
    clear = None
    for l in layout['layers'][ib+1:]:
        if l['name'] in tex and l.get('visible', True):
            al = _read(tex[l['name']])[:, :, 3].astype(np.float32)/255
            clear = 1-al if clear is None else clear*(1-al)
    front = [_read(tex[n]) for n in ('Hair_Side_L', 'Hair_Side_R', 'Hair_Bang') if n in tex]
    tone = _shade_ratio(front) if front else np.float32(DARKER)
    # the back hair hidden behind each side lock takes that lock's colours
    # (blurred, in the shadow tone): See-through guesses it, sometimes in
    # another colour (pink all over behind a blonde lock), and a lock moving
    # off shows it
    full = clear < .02 if clear is not None else None
    if full is not None and 'Hair_Back' in tex:
        back = _read(tex['Hair_Back'])
        changed = False
        for nm in ('Hair_Side_L', 'Hair_Side_R'):
            if nm not in tex:
                continue
            lk = _read(tex[nm]).astype(np.float32)
            la = lk[:, :, 3]/255
            m = full & (la > .5) & (back[:, :, 3] > 0)
            if not m.any():
                continue
            # only where it is another colour than the lock in front of it
            # at that height (hue 20+ degrees off, e.g. pink behind blonde):
            # elsewhere See-through's guess is kept (a lock-coloured patch
            # would show as an imprint of the lock)
            den = cv2.GaussianBlur(la, (0, 0), 4.)
            col = cv2.GaussianBlur(lk[:, :, :3]*la[:, :, None], (0, 0), 4.)/np.maximum(den, 1e-3)[:, :, None]
            hb_ = cv2.cvtColor(back[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
            hl_ = cv2.cvtColor(np.clip(col, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
            dh = np.abs((hb_[:, :, 0]-hl_[:, :, 0]+90) % 180-90)
            sat = np.minimum(hb_[:, :, 1], hl_[:, :, 1]) > 25
            # decided per lock: most of what it hides is another hue
            # (36+ degrees; the beret's pink behind blonde is 44-52, a
            # beanie's darker blue behind light blue 16-24)
            if (dh[m & sat] > FOREIGN_HUE).mean() < .3 if (m & sat).any() else True:
                continue
            back[m, :3] = np.clip(col[m]*tone, 0, 255).astype(np.uint8)
            changed = True
        if changed:
            pb = new_art/'parts'/'Hair_Back.png'
            cv2.imwrite(str(pb), back)
            tex['Hair_Back'] = pb
            for l in layout['layers']:
                if l['name'] == 'Hair_Back':
                    l['texture'] = str(pb.resolve())
    hb = _split_hat(layout, tex, d, new_art)
    if hb:
        # just under the side locks: over the face (whose top edge carries
        # some hair paint the hat hid) and under the locks it wraps behind
        j = next(k for k, l in enumerate(layout['layers']) if l['name'].startswith('Hair_Side_'))
        layout['layers'][j:j] = [hb]
        added.append(hb)
    for l in layout['layers']:
        l['texture'] = os.path.relpath(l['texture'], new_art)
    (new_art/'layout.json').write_text(json.dumps(layout, ensure_ascii=False, indent=1))
    d['art_drawn'] = drawn
    d['art'] = os.path.relpath(new_art, cj.parent)
    for l in added:
        d['layers'][l['name']] = dict(d['layers'].get('Hat', {}))     # Hat_Behind moves as the hat
    cj.write_text(json.dumps(d, ensure_ascii=False, indent=2)+'\n')
    log(f'{len(layout["layers"])} 层 -> {new_art}' + (f'（补：{"、".join(l["name"] for l in added)}）' if added else ''))
    return cj


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='补图：转头、头发摆开时会露出的地方')
    ap.add_argument('character')
    a = ap.parse_args()
    fill(a.character)
