"""Gesture and blush layers, made from edits of the finished model at rest.

  python -m rigkit.extras ART_FOLDER LAYERS

LAYERS is the finished split (rigkit.seethrough split, or rigkit.split alone).
The first run writes ART_FOLDER/R0-rest.png: the layers at rest, on the art's
canvas, and R0-rest-key.png, the same on a flat coloured page (green, or
blue or magenta when the figure has green in it). rigkit.variants then makes
the edits (EDITS below): the blush of R0-rest, the gestures of R0-rest-key, so
the page of a gesture is known by its colour, not guessed from its white (a
white sleeve moved off, or an image model that tints the page). Each run
after that turns the edits present into layers and adds them to
LAYERS/layout.json, hidden:

  Pose_Wave, Pose_Explain, Pose_Point   the whole body in that pose; the model
      shows it in place of the body group while the gesture is on. It is the
      body where the edit left it alone and the edit where it changed (the arm,
      its sleeve, the page where the arm hung), so only the arm is redrawn.
  Cheek_Flush_L, Cheek_Flush_R          a deeper blush laid over each cheek.

The edits are made from the model at rest, not from the art, so they are drawn
the way the layers look (See-through's softer rendering when its layers are
used), and switching a gesture on does not change the style of the body.
A check sheet (手势和脸红.png) shows each edit beside the model with it on.
When the layers have changed since R0-rest was written (the clothes
reordered), a run measures what each edit changed against R0-rest there, and
takes the rest of the pose from the layers as they are now: no new edits.
"""
from pathlib import Path
import argparse, json
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from .split import WHITE, load, align, match_colours, colour_fit, apply_colour_fit, figure_alpha, dilate, erode, disk, keep_large, fill_holes, nearest_fill, components

REST = 'R0-rest'
KEY_REST = 'R0-rest-key'       # the same on a coloured page: the gestures are drawn on it
KEYS = {'green': (0., 255., 0.), 'blue': (0., 0., 255.), 'magenta': (255., 0., 255.)}   # tried in this order
KEY_NAMES = {'green': '绿', 'blue': '蓝', 'magenta': '品红'}
POSES = {'P1-wave': 'Pose_Wave', 'P2-explain': 'Pose_Explain', 'P3-point': 'Pose_Point'}
BLUSH = 'F1-blush'
EDITS = [BLUSH, *POSES]
ARM_BROAD = 5         # px radius: a patch this broad drawn on open page by the arm is arm
ARM_SKIN = 50         # 0-255 per channel: this near the face's skin colour is skin
ARM_LIKE = 35         # 0-255: and this near the hand beside it
ARM_REDRAWN = 40      # 0-255: the edit differs this much from rest where it drew the hand over hair
ARM_JUMP = 3          # px a step of that growth may jump (a crease line)
ARM_GROW = 25         # px the hand grows at most under where hair lay at rest
ARM_RIM = 2           # px of the edit's outline kept round the arm
ARM_SURROUND = .7     # share of a patch's edge on the arm that makes it arm
ARM_HOLE = 400        # px: a hole this small inside a raised arm is arm
ARM_GAP = 4           # px: gaps this thin in a raised arm (under a strand at rest) are filled from the edit
FRONT = '_Front'      # a gesture's hand and forearm where they cross the hair, drawn above it
FRONT_REACH = 4       # px round the hair over the body that the front piece covers
FRONT_MIN = 150       # px: a smaller crossing makes no front piece
FLUSH_EYE_GAP = 2.    # px below the lower lashes where the flush is gone
FLUSH_EYE_SPAN = 8    # px each way: the eye's lower edge is its lowest lash tip this near
FLUSH_EYE_RAMP = .3   # x the eye's height over which it comes back below that


def read(folder):
    doc = json.loads((folder/'layout.json').read_text())
    L = {}
    for l in doc['layers']:
        a = np.asarray(Image.open(folder/l['texture']).convert('RGBA')).astype(np.float32)
        L[l['name']] = (a[..., :3], a[..., 3]/255.)
    return doc, L


def over(names, L, under=None):
    """Colour and coverage of the named layers stacked bottom to top."""
    rgb, a = next(iter(L.values()))
    out = np.full(rgb.shape, WHITE, np.float32) if under is None else under.copy()
    cover = np.zeros(a.shape, np.float32)
    for n in names:
        rgb, a = L[n]
        out = a[..., None]*rgb+(1-a[..., None])*out
        cover = cover+a*(1-cover)
    return out, cover


def visible(doc, skip=()):
    return [l['name'] for l in doc['layers'] if l.get('visible', True) and l['name'] not in skip]


def flat(names, L):
    """Several layers as one: premultiplied colour over nothing."""
    rgb, a = next(iter(L.values()))
    P, A = np.zeros(rgb.shape, np.float32), np.zeros(a.shape, np.float32)
    for n in names:
        rgb, a = L[n]
        P = a[..., None]*rgb+(1-a[..., None])*P
        A = a+(1-a)*A
    return P/np.maximum(A, 1e-4)[..., None], A


def key_excess(rgb, k):
    """How far each pixel leans toward the key colour k: the lowest of its key
    channels minus the highest of the others (green: g - max(r, b))."""
    on = np.asarray(k) > 127
    return rgb[..., on].min(-1)-rgb[..., ~on].max(-1)


def pick_key(rest, figure):
    """The first key colour the figure itself does not come near (green hair
    or clothes: blue)."""
    body = rest[figure > .5]
    share = {n: float((key_excess(body, k) > 40).mean()) for n, k in KEYS.items()}
    name = next((n for n in KEYS if share[n] < .001), min(share, key=share.get))
    return name, np.float32(KEYS[name])


def write_key_rest(path, rest, figure, pad_top):
    name, k = pick_key(rest, figure)
    keyed = rest+(1-figure)[..., None]*(k-WHITE)
    Image.fromarray(np.clip(keyed[pad_top:], 0, 255).round().astype(np.uint8)).save(path)
    return name


def key_page(rgb, solid=8.):
    """An edit drawn on the coloured page of R0-rest-key, keyed: (the figure on
    white, its alpha), or None when the page is white. The page is known by its
    colour, so a white sleeve or a pale page is never taken for the other.
    The figure's own key channels are taken as the mean of its other channels
    (green: g = (r+b)/2), which the page channels then follow linearly; a thin
    brown outline keeps its colour instead of keying out its blue. The page's
    share of an edge is replaced by white and what is left of it removed."""
    k = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), 0)
    on = k > 127
    if on.all() or not on.any():
        return None                                     # a white (or black) page
    lean = lambda x: x[..., on].mean(-1)-x[..., ~on].mean(-1)
    full = float(lean(k))
    if full < 150:
        return None
    L = lean(rgb)
    a = np.clip(1-(L-solid)/(full-solid), 0, 1).astype(np.float32)
    # an edge pixel leans like the solid colour beside it (skin and its brown
    # outline both lean a little away from green), not like a fixed guess
    inside, edge = a >= .98, (a > 0) & (a < .98)
    if inside.any() and edge.any():
        _, lab = cv2.distanceTransformWithLabels((~inside).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(inside)
        own = np.minimum(L[ys[lab-1], xs[lab-1]], solid)
        a = np.where(edge, np.clip(1-(L-own)/(full-own), 0, 1), a).astype(np.float32)
    F = (rgb-(1-a)[..., None]*k)/np.maximum(a, .05)[..., None]
    spill = np.maximum(key_excess(F, k), 0)*dilate(a < .98, 2)
    F[..., on] -= spill[..., None]
    F = np.clip(F, 0, 255)
    return (a[..., None]*F+(1-a)[..., None]*WHITE).astype(np.float32), a


def edit(path, rest, pad_top):
    """An edit of R0-rest on the layers' canvas, shifted and colour-matched onto
    it, and its own alpha when it was drawn on the coloured page (else None)."""
    size = (rest.shape[1], rest.shape[0]-pad_top)
    keyed = key_page(load(path, 0, size))
    if keyed is None:
        v = load(path, pad_top, size)
        v, shift, _ = align(v, rest)
        v, _ = match_colours(v, rest)
        return v, float(np.hypot(*shift)), None
    v, a = keyed
    v = np.concatenate([np.full((pad_top,)+v.shape[1:], WHITE, np.float32), v], 0)
    a = np.concatenate([np.zeros((pad_top, a.shape[1]), np.float32), a], 0)
    v, shift, _ = align(v, rest)
    M = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
    a = cv2.warpAffine(a, M, a.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    fit = colour_fit(v, rest)
    v, _ = apply_colour_fit(v, fit)
    if fit is not None:
        # the fit is made on the figure and moves white too: the page, and the
        # page's share of an edge, go back to white
        w = np.float32([WHITE*g+b for g, b in fit])
        v = np.clip(v+(1-a)[..., None]*(WHITE-w), 0, 255)
    return v, float(np.hypot(*shift)), a


def pose_layer(v, rest, figure, body, allowed, reach=None, hair_holes=None, hair=None, now=None, keyed=None,
               skin=None):
    """The body where the edit did not change it, the edit where it did: a
    colour change, or the figure moving over the page (a pale palm is close
    to the page's white). reach: where else the arm may go (over long hair
    behind the body); a change there counts only where it carries on from
    the change inside allowed. now: the layers as they are, where they
    changed since the edit was made from rest. keyed: the edit's own alpha, when
    it was drawn on the coloured page; the page is then known, not found by its
    white (where a white sleeve moved off, the page is as white as it was)."""
    d = cv2.GaussianBlur(np.abs(v-rest).max(2), (0, 0), 3)        # line jitter averages out, a redrawn arm does not
    if now is not None:
        # an edit made from an older rest either keeps the old drawing there or
        # redraws it like the layers now, give or take a few px (a gap in the
        # collar, painted over by the image model with a neck of its own): a
        # change is what is like neither
        now, since = now
        e = np.full(d.shape, 255., np.float32)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                e = np.minimum(e, np.abs(v-np.roll(now, (dy, dx), (0, 1))).max(2))
        d = np.where(since, np.minimum(d, cv2.GaussianBlur(e, (0, 0), 3)), d)
    # page white the fill cannot reach (closed in by a raised arm and the
    # hair) is still page where it was page at rest and the edit did not draw
    # over it (a white sleeve's flat inside is within what it redrew)
    paper = (v.min(2) > 246) & (np.ptp(v, 2) < 6)
    drawn = fill_holes(keep_large(d > 25, 3000), 20000)
    # a pixel or two of paper white lodged in an outline the edit drew is not
    # page (here and below): as page it lets the page into the white sleeve
    # behind that outline, and the sleeve's brightest pixels fade
    page = keep_large(paper & (figure < .5) & ~drawn, 10)
    if hair_holes is not None:
        # the curls of the hair behind the body, uncovered as an arm moves off them
        # where an arm moved off: small gaps of page white the edit left between
        # strands of hair (a third or more of what is round them dark hair; a white cuff has its
        # sleeve round it, kept)
        holes, behind = hair_holes
        page |= paper & holes
        dark = v.mean(2) < 120
        for c in components(paper & (body[1] > .5), 10):
            ring = dilate(c, 3) & ~c
            if c.sum() < 800 and dark[ring].mean() > .3:
                page |= c
    # fixed: a pale garment is not page; part: nor is white the figure had
    # there at rest (a white shirt closed in by its outlines, not an arm moved off)
    part = (figure > .5) & (rest.min(2) > 240)
    if keyed is not None:
        fa = keyed
    else:
        fa = figure_alpha(v, fixed=True, page=page, part=part)
        # white the figure had at rest and the edit kept as it was is still there:
        # the page runs into a white shirt through a line the edit dropped (the end
        # of a collar), and the matte calls it page
        fa = np.where(part & (d < 25), np.maximum(fa, figure), fa)
    # specks closed in by the figure (the brightest pixels of a white sleeve
    # next to its outline, matted as half page) are solid
    fa = np.where(fill_holes(fa > .9, 60), np.maximum(fa, 1.), fa)
    moved = cv2.GaussianBlur(np.abs(fa-figure), (0, 0), 3)
    raw = (d > 25) | (moved > .5)
    changed = fill_holes(keep_large(raw & allowed, 3000), 20000) & allowed
    # a gesture moves what joins the body; a change apart from it is the edit
    # redrawing something else (the loose strands round the hair)
    on_body = dilate(body[1] > .5, 3)
    changed &= np.logical_or.reduce([c for c in components(changed, 1) if (c & on_body).any()] or [np.zeros(changed.shape, bool)])
    page_at_rest = allowed
    if reach is not None:
        wide = fill_holes(keep_large(raw & reach, 3000), 20000) & reach
        _, lab = cv2.connectedComponents(wide.astype(np.uint8))
        hit = np.unique(lab[changed & wide])
        changed |= np.isin(lab, hit[hit > 0])
        allowed = reach
    if hair is not None and hair.any():
        # a gesture carries no hair: by the hair (and hat), where the body is not
        # at rest, only what the edit drew thick (a hand, a sleeve: fingers are
        # wide, strands are lines), not in the nearest hair's colour and not page
        # white where the page was, stays, with its outline. The edit redraws the
        # outline of the hair beside a raised hand; in the pose layer it stays put
        # when the head turns. Where the body is at rest (an arm hanging by long
        # hair, moved off) it stays as it was: dropped, the old arm would show
        _, lab = cv2.distanceTransformWithLabels((~hair).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(hair)
        hairlike = np.abs(v-rest[ys[lab-1], xs[lab-1]]).max(2) < 40
        pale = (v.min(2) > 235) & (np.ptp(v, 2) < 10) & (figure < .5)
        solid = (fa > .5) & changed & ~hairlike & ~pale
        thick = dilate(cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, disk(4)) > 0, 4)
        changed &= ~(dilate(hair, 20) & ~thick & (body[1] < .5))
        if keyed is not None:
            # on open page (no hair or clothes there at rest) a broad patch the
            # edit drew, joined to the arm, is arm whatever its colour: a pale
            # cuff by hair with a light sheen matched the sheen and went full of
            # holes (蓝贝雷帽: lavender on navy). Strands drawn there are thin
            # and the page shows between them
            # (only what is not arm already: a hair lock lying against the sleeve
            # is broad with it, not alone)
            loose = (fa > .5) & ~pale & page_at_rest & (body[1] < .5) & ~changed
            broad = cv2.morphologyEx(loose.astype(np.uint8), cv2.MORPH_OPEN, disk(ARM_BROAD)) > 0
            near = dilate(changed, 2)
            for c in components(broad, 30):
                if (c & near).any():
                    changed |= c
            # a patch the edit drew that the arm closes in on nearly all sides
            # (cut free of 1 px links) is arm too, though a strand lay across it
            # at rest (蓝贝雷帽: a triangle of cuff under a strand's path)
            loose = (fa > .5) & ~pale & (body[1] < .5) & ~changed
            cut = cv2.morphologyEx(loose.astype(np.uint8), cv2.MORPH_OPEN, disk(1)) > 0
            for c in components(cut, 30):
                if changed[dilate(c, 2) & ~c].mean() > ARM_SURROUND:
                    hemmed = dilate(c, 1) & loose
                    changed |= hemmed
                    allowed = allowed | dilate(hemmed, 2)
            if skin is not None:
                # the hand where hair or the hat lay at rest, grown from the arm
                # through skin-coloured pixels like the hand beside them: a thumb
                # tip where the ribbon hung was cut off flat (蓝贝雷帽). Hair
                # beside a dark sleeve is as near its colour, so skin only
                # (and only where the edit drew it over something else: a neck
                # the same skin at rest is not the hand; corn-绿底手势)
                cand = ((fa > .5) & ~pale & ~changed & (body[1] < .5) & (np.abs(v-skin).max(2) < ARM_SKIN)
                        & (np.abs(v-rest).max(2) > ARM_REDRAWN))
                grown = changed.copy()
                for _ in range(ARM_GROW):
                    g = grown.astype(np.float32)
                    # (a step may jump a shading line across the thumb: the gap
                    # fill below closes it)
                    k = 2*ARM_JUMP+3
                    n = cv2.blur(g, (k, k))
                    mean = cv2.blur(v*g[..., None], (k, k))/np.maximum(n, 1e-3)[..., None]
                    ok = dilate(grown, ARM_JUMP) & cand & ~grown & (n > 0) & (np.abs(v-mean).max(2) < ARM_LIKE)
                    if not ok.any():
                        break
                    grown |= ok
                add = cv2.morphologyEx((grown & ~changed).astype(np.uint8), cv2.MORPH_OPEN, disk(2)) > 0
                changed |= add
                allowed = allowed | dilate(add, 2)
            # the arm is whole where thin hair lay over it at rest (a strand
            # across a raised finger): the hair sways and turns off it and its
            # wisps are see-through, so the page showed through hair-shaped gaps
            # (蓝贝雷帽). Only what the edit drew there not in the hair's colour:
            # a strand the edit drew again between two changes stays hair
            shut = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, disk(ARM_GAP)) > 0
            # (a gap the arm closes all round is arm in any colour: the cuff's
            # lavender is as near the hair's sheen as a strand is)
            enclosed = fill_holes(changed, ARM_HOLE) & ~changed
            bridged = ((shut & ~hairlike) | enclosed) & ~changed & (fa > .5) & ~pale & (body[1] < .5)
            changed |= bridged
            allowed = allowed | dilate(bridged, 2)
            # the arm's outline, where a strand crossed it at rest (蓝贝雷帽: the
            # knuckle's edge went soft, notched once the strand swung off)
            # (not the hair or ribbon the edit drew against it, in the colour it
            # had there at rest)
            rim = dilate(changed, ARM_RIM) & ~changed & (fa > .5) & ~pale & (body[1] < .5) & ~hairlike
            changed |= rim
            allowed = allowed | rim
    w = cv2.GaussianBlur(dilate(changed, 4).astype(np.float32), (0, 0), 2)*allowed
    fv = np.clip((v-(1-fa)[..., None]*WHITE)/np.maximum(fa, .05)[..., None], 0, 255)
    fv = nearest_fill(fv, fa > .98, (fa > 0) & (fa < .5))           # a faint edge takes the colour just inside
    b_rgb, b_a = body
    A = w*fa+(1-w)*b_a
    P = (w*fa)[..., None]*fv+((1-w)*b_a)[..., None]*b_rgb
    rgb = P/np.maximum(A, 1e-4)[..., None]
    return rgb, A.astype(np.float32), changed


def pose_front(a, changed, hair_above, body_rest):
    """The part of a gesture in front of the hair: its alpha, or None. The
    model draws the side locks, bangs and hat above the body and its poses,
    so a hand raised beside the head had the strands hanging there across
    it (蓝贝雷帽). Where the edit redrew the arm over that hair, and no
    clothes lay there at rest (the hair stays over the shoulder), a copy of
    the pose goes above the hair."""
    m = changed & dilate(hair_above > .02, FRONT_REACH) & (body_rest < .5) & (a > .02)
    m = keep_large(m, FRONT_MIN)
    if not m.any():
        return None
    w = np.clip(cv2.GaussianBlur(dilate(m, 2).astype(np.float32), (0, 0), 1.), 0, 1)
    return (a*w).astype(np.float32)


def flush_layers(v, rest, face, face_shows, centre_x, eyes=None):
    """A flat deep-blush colour over each cheek, its opacity an elliptical
    falloff fitted to how much pinker the edit is where the cheek shows: soft
    all round, and it carries on under the hair instead of stopping at its
    edge. eyes: the open eyes' mask; the flush fades out toward them (drawn
    up to the lower lashes, it reddened the rim of the eye: 蓝贝雷帽)."""
    d = v-rest
    m = keep_large((cv2.GaussianBlur(np.abs(d).max(2), (0, 0), 2) > 10) & face_shows, 300)
    if not m.any():
        return None
    strength = np.abs(d).max(2)*m
    C = np.median(v[strength >= np.percentile(strength[m], 90)], axis=0)
    den = ((C-rest)**2).sum(2)
    solved = np.clip((d*(C-rest)).sum(2)/np.maximum(den, 400.), 0, 1)*dilate(m, 6)*face_shows
    H, W = solved.shape
    ys, xs = np.mgrid[:H, :W].astype(np.float32)
    out, fits = {}, {}
    for side, half in (('L', xs < centre_x), ('R', xs >= centre_x)):
        w = solved*half
        if w.sum() < 50:
            continue
        mx, my = (w*xs).sum()/w.sum(), (w*ys).sum()/w.sum()
        dx, dy = xs-mx, ys-my
        cov = np.array([[(w*dx*dx).sum(), (w*dx*dy).sum()], [(w*dx*dy).sum(), (w*dy*dy).sum()]])/w.sum()
        inv = np.linalg.inv(cov)
        g = np.exp(-.5*(inv[0, 0]*dx*dx+2*inv[0, 1]*dx*dy+inv[1, 1]*dy*dy))
        seen = face_shows & half
        peak = (solved*g)[seen].sum()/max((g*g)[seen].sum(), 1e-6)
        fits[side] = (g, peak)
    # a blush is as deep on both cheeks: one measured fainter where the art
    # already had pink hatching there (蓝贝雷帽 0.74 and 1.0) takes the other's
    top = max((p for _, p in fits.values()), default=0)
    for side, half in (('L', xs < centre_x), ('R', xs >= centre_x)):
        if side not in fits:
            continue
        g, _ = fits[side]
        a = np.clip(top*g, 0, 1)*face
        if eyes is not None and (eyes & half).any():
            ys_e = np.nonzero((eyes & half).any(1))[0]
            d = cv2.distanceTransform((~eyes).astype(np.uint8), cv2.DIST_L2, 5)
            ramp = FLUSH_EYE_RAMP*(ys_e.max()-ys_e.min()+1)
            t = np.clip((d-FLUSH_EYE_GAP)/ramp, 0, 1)
            a = a*t*t*(3-2*t)
            # nor above the eye's lower edge, carried on flat past its corners:
            # beside the inner corner it rose up the nose toward the brow (蓝贝雷帽)
            e = eyes & half
            cols = np.nonzero(e.any(0))[0]
            low = np.full(W, np.nan, np.float32)
            low[cols] = H-1-np.argmax(e[::-1, cols], 0)
            low = np.interp(np.arange(W), cols, low[cols]).astype(np.float32)
            # the lowest lash tips nearby, not each one (a notch per lash)
            low = cv2.dilate(low[None, :], np.ones((1, 2*FLUSH_EYE_SPAN+1), np.uint8))[0]
            t = np.clip((ys-low[None, :]-FLUSH_EYE_GAP)/ramp, 0, 1)
            a = a*t*t*(3-2*t)
        out[f'Cheek_Flush_{side}'] = (np.broadcast_to(C, v.shape).astype(np.float32), np.where(a < .02, 0., a).astype(np.float32))
    return out, C


def _centre_x(L, names):
    for n in names:
        if n in L and (L[n][1] > .5).any():
            return float(np.nonzero(L[n][1] > .5)[1].mean())
    return None


def save(folder, doc, name, group, rgb, a, after):
    rgba = np.dstack([np.clip(rgb, 0, 255), np.clip(a, 0, 1)*255]).round().astype(np.uint8)
    Image.fromarray(rgba).save(folder/'parts'/f'{name}.png')
    layers = [l for l in doc['layers'] if l['name'] != name]
    i = max(k for k, l in enumerate(layers) if l['name'] in after)+1
    layers.insert(i, dict(name=name, texture=f'parts/{name}.png', group=group, visible=False))
    doc['layers'] = layers


def run(art, folder, log=print):
    art, folder = Path(art), Path(folder)
    doc, L = read(folder)
    W, H = doc['width'], doc['height']
    pad_top = H-Image.open(art/'A0-base.png').size[1]
    base = [n for n in visible(doc) if not n.startswith(('Pose_', 'Cheek_Flush_'))]
    rest, figure = over(base, L)
    rest_png, key_png = art/f'{REST}.png', art/f'{KEY_REST}.png'
    if not rest_png.exists():
        Image.fromarray(np.clip(rest[pad_top:], 0, 255).round().astype(np.uint8)).save(rest_png)
        colour = write_key_rest(key_png, rest, figure, pad_top)
        log(f'已写出 {rest_png.name} 和 {key_png.name}（图层静止合成；手势在{KEY_NAMES[colour]}底上画）。'
            f'下一步：python -m rigkit.variants {art} {" ".join(EDITS)}')
        return
    old = load(rest_png, pad_top)
    off = np.abs(old-rest).max(2)[pad_top:] > 8
    if not key_png.exists() and not any((art/f'{e}.png').exists() for e in POSES):
        if off.sum() > 500:
            log(f'  图层和 {REST}.png 不同，没有写 {key_png.name}：删掉 {REST}.png 重跑一次，两张一起写')
        else:
            colour = write_key_rest(key_png, rest, figure, pad_top)
            log(f'  已写出 {key_png.name}（手势在{KEY_NAMES[colour]}底上画）')
    # the layers changed since the edits were made (the clothes reordered): what
    # an edit changed is measured against R0-rest, which it was made from; the
    # rest of the pose is the body as it is now. Against the new rest, the
    # parts that changed would count as redrawn by every edit, and a gesture
    # would bring the old drawing of them back
    ref = rest
    changed_since = None
    if off.sum() > 500:
        changed_since = np.zeros(rest.shape[:2], bool)
        changed_since[pad_top:] = off
        changed_since = dilate(changed_since, 4)
        ref = np.where(changed_since[..., None], old, rest)
        log(f'  图层和 {REST}.png 有 {int(off.sum())} px 不同：那里变体改了哪里按 {REST}.png 算，画面用现在的图层')

    group = {l['name']: l['group'] for l in doc['layers']}
    # a dangle stays on top of every pose with its own swing
    body = [n for n in base if group[n] == 'body' and not n.startswith('Dangle_')]
    first, last = base.index(body[0]), base.index(body[-1])
    _, below = over(base[:first], L)
    _, above = over(base[last+1:], L)
    body_flat = flat(body, L)
    allowed = (above < .5) & ((body_flat[1] > .5) | (below < .5))      # at rest the body or the page shows here
    reach = None
    hanging = [n for n in L if n.startswith(('Hair_Back', 'Hair_Tail_'))]
    if hanging and 'Neck' in L:
        rows = lambda n: np.nonzero((L[n][1] > .5).any(1))[0]
        if max(rows(n).max() for n in hanging) > rows('Neck').max():
            reach = above < .5                                          # long hair: a raised arm goes over it
    # page closed in by the hair behind the body, and that hair; a loop of
    # loose strands nearly shut at rest counts (an edit may shut it)
    shut = cv2.morphologyEx((below > .5).astype(np.uint8), cv2.MORPH_CLOSE, disk(7)) > 0
    hair_holes = (fill_holes(shut, 20000) & (below < .1) & (figure < .5), below > .5)
    hair = over([n for n in base if n.startswith(('Hair_', 'Hat'))], L)[1] > .5
    _, hair_above = over([n for n in base[last+1:] if n.startswith(('Hair_', 'Hat'))], L)
    made, checks = [], []
    for edit_name, layer in POSES.items():
        if not (art/f'{edit_name}.png').exists():
            continue
        v, drift, keyed = edit(art/f'{edit_name}.png', rest, pad_top)
        now = None
        if changed_since is not None:
            # a gap the layers had when R0-rest was made, page white there and so
            # in the edit, since filled (the collar of a white shirt): where the
            # edit kept it as page, it shows the layers as they are now, or the
            # page would run through it into the shirt; where the image model
            # painted over the gap, what is like the layers now is no change
            filled = changed_since & (old.min(2) > 240) & (np.ptp(old, 2) < 8) & (figure > .5)
            v = np.where((filled & (np.abs(v-old).max(2) < 25))[..., None], rest, v)
            now = (rest, dilate(filled, 8))
        skin = (np.median(L['Face_Skin'][0][L['Face_Skin'][1] > .98], 0) if 'Face_Skin' in L else None)
        rgb, a, changed = pose_layer(v, ref, figure, body_flat, allowed, reach, hair_holes, hair, now, keyed, skin)
        save(folder, doc, layer, 'pose', rgb, a, after=body+[p for p in POSES.values()])
        L[layer] = (rgb, a)
        made.append(layer)
        log(f'  {layer}：对位 {drift:.1f} px，重画 {changed.mean()*100:.1f}% 画面')
        front = pose_front(a, changed, hair_above, body_flat[1])
        shown = base[:first]+[layer]+base[last+1:]
        if front is not None:
            save(folder, doc, layer+FRONT, 'pose', rgb, front, after=[l['name'] for l in doc['layers']])
            L[layer+FRONT] = (rgb, front)
            shown.append(layer+FRONT)
            made.append(layer+FRONT)
            log(f'  {layer+FRONT}：手臂在头发前面的 {int((front > .5).sum())} px，画在头发上面')
        elif any(l['name'] == layer+FRONT for l in doc['layers']):
            doc['layers'] = [l for l in doc['layers'] if l['name'] != layer+FRONT]
            (folder/'parts'/f'{layer+FRONT}.png').unlink(missing_ok=True)
        model, _ = over(shown, L)
        checks.append((edit_name, v, model))
    if (art/f'{BLUSH}.png').exists() and 'Face_Skin' in L:
        v, drift, _ = edit(art/f'{BLUSH}.png', rest, pad_top)
        i = base.index('Face_Skin')
        _, on_face = over(base[i+1:], L)
        face_shows = erode((L['Face_Skin'][1] > .5) & (on_face < .02), 2)
        cx = _centre_x(L, ['Nose', 'Mouth_Closed', 'Face_Skin'])
        eye_parts = [n for n in L if n.startswith(('Eye_White_', 'Eye_Open_', 'Eye_Lower_'))]
        eyes = np.logical_or.reduce([L[n][1] > .3 for n in eye_parts]) if eye_parts else None
        res = flush_layers(v, ref, L['Face_Skin'][1], face_shows, cx, eyes)
        if res is None:
            log(f'  {BLUSH}：脸上没有找到变化，没有生成脸红层')
        else:
            layers, C = res
            for n, (rgb, a) in layers.items():
                save(folder, doc, n, 'head', rgb, a, after=['Face_Skin', 'Cheek_Flush_L'])
                L[n] = (rgb, a)
                made.append(n)
            model, _ = over(base[:i+1]+list(layers)+base[i+1:], L)
            checks.append((BLUSH, v, model))
            log(f'  脸红：对位 {drift:.1f} px，颜色 {tuple(int(c) for c in C)}')
    (folder/'layout.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2)+'\n')
    missing = [e for e in EDITS if not (art/f'{e}.png').exists()]
    if missing:
        log(f'  还没有：{" ".join(missing)}（python -m rigkit.variants {art} {" ".join(missing)}）')
    if checks:
        check_sheet(checks, rest, folder/'手势和脸红.png')
    log(f'已加入 {folder/"layout.json"}：{"、".join(made) or "无"}')
    return made


def check_sheet(checks, rest, path, cell=520):
    """Per edit: the model at rest | the edit | the model with it on."""
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc', 22)
    except OSError:
        font = None
    h = int(cell*rest.shape[0]/rest.shape[1])
    out = Image.new('RGB', (3*cell, len(checks)*(h+34)), 'white')
    dr = ImageDraw.Draw(out)
    for r, (name, v, model) in enumerate(checks):
        y = r*(h+34)
        for k, (img, cap) in enumerate([(rest, '静止'), (v, f'{name}（变体）'), (model, '模型里')]):
            im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((cell, h), Image.LANCZOS)
            out.paste(im, (k*cell, y+34)); dr.text((k*cell+8, y+6), cap, fill=(80, 40, 40), font=font)
    out.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('art'); ap.add_argument('layers')
    a = ap.parse_args()
    run(a.art, a.layers)


if __name__ == '__main__':
    main()
