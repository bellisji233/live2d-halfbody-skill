"""Soft cheeks: the lower cheek and its contour lag behind a head turn,
bounce on a nod, and the trailing cheek squashes while the leading one
stretches. Eyes, nose, mouth, the chin tip and the ear roots stay put.
Three parameters, driven by two pendulums. The idea (the lower cheek
lagging and bouncing, the features held) comes from Furinaaa's Live2D work.

The field is in rest canvas pixels and runs before the head turn, so the
cheek wobbles on the face wherever the turn takes it.
"""
import numpy as np

from .rig import Rig

CHEEK = ['ParamCheekSwayX', 'ParamCheekSwayY', 'ParamCheekSquash']
TARGETS = ('Face_Skin', 'Blush_L', 'Blush_R', 'Cheek_Flush_L', 'Cheek_Flush_R')
# px at parameter 1
GAIN = dict(x=3.5, y=3.0, soft=1.4, squash=.035)
EAR_HOLD = 4.     # px around the ear layers held still
EAR_VISIBLE_ONLY = True  # ... around the part of them that shows (not under the face)
BACK_HOLD = True  # ... and kept from swinging in where the face's outline has only the background behind it
# soft cheeks (character.json "cheek_sway": {"soft": true}): the moving area one
# round bump along the face's outline (round_weight; the old one bent the
# outline into a point where the temple is held), the sway easing into
# the ends of its range (KNEE: half the parameter is three quarters of the way;
# a pendulum clipped at the end stopped dead, then sprang back) and no squash
# parameter (SOFT never drives it)
ROUND = .05
BUMP = (.15, .97)        # from (or from just above the bottom of the ear that shows) to (eye line 0, chin 1)
RADIAL = (.5, .95)       # eases in from half way to the middle to just inside the outline
KNEE = ([0., .5, 1.], [0., .75, 1.])


def _s(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def knee(x):
    return np.sign(x)*np.interp(np.abs(x), *KNEE)


def ear_hold(v, ear_dist, rx):
    xi = np.clip(np.round(v[:, 0]).astype(int), 0, ear_dist.shape[1]-1)
    yi = np.clip(np.round(v[:, 1]).astype(int), 0, ear_dist.shape[0]-1)
    return _s((ear_dist[yi, xi]-EAR_HOLD)/(.17*rx))


def round_weight(head, ear_dist, face_alpha, step=2.):
    """One round bump along the face's outline: a cosine bump down each side
    (BUMP, in eye-to-chin units: from just above the bottom of the ear that
    shows on that side, where the face holds on to it, to the chin), full on the outline and
    easing off inwards to nothing half way to the middle (RADIAL, as a share of
    the face's half width at that height), so the outline bends as one smooth
    curve and the eyes, nose and mouth stay put. A slight blur (ROUND x the
    face's half width) rounds what is left. On a grid: (map, x0, y0, step)."""
    import cv2
    f = head['face']; rx = f['rx']; cx = f['centre'][0]
    feat = head['features']
    eye = .5*(feat['eye_L'][1]+feat['eye_R'][1]); chin = f['centre'][1]+f['ry_down']
    x0, y0 = cx-1.8*rx, eye-.6*(chin-eye)
    xs = np.arange(x0, cx+1.8*rx, step); ys = np.arange(y0, chin+.6*(chin-eye), step)
    X, Y = np.meshgrid(xs, ys)
    # the face's edge each side, per row (rows past the face: the nearest row)
    fa = face_alpha > 128
    n, lab, st, _ = cv2.connectedComponentsWithStats(fa.astype(np.uint8))
    if n > 1:
        fa = lab == 1+np.argmax(st[1:, cv2.CC_STAT_AREA])
    rows = np.nonzero(fa.any(1))[0]
    left = np.array([np.nonzero(fa[r])[0].min() for r in rows], float)
    right = np.array([np.nonzero(fa[r])[0].max() for r in rows], float)
    yy = np.clip(ys, rows[0], rows[-1])
    eL = np.interp(yy, rows, left)[:, None]; eR = np.interp(yy, rows, right)[:, None]
    half = np.where(X < cx, cx-eL, eR-cx); half = np.maximum(half, .2*rx)
    r = np.abs(X-cx)/half
    tt = (Y-eye)/(chin-eye)
    t0, t1 = {}, BUMP[1]
    for side, m in (('L', X < cx), ('R', X >= cx)):
        t0[side] = BUMP[0]
        if ear_dist is not None:
            ys_, xs_ = np.nonzero(ear_dist < 1)
            k = (xs_ < cx) if side == 'L' else (xs_ >= cx)
            if k.any():
                t0[side] = float(np.clip((ys_[k].max()-eye)/(chin-eye)-.05, BUMP[0], .65))
    tc = np.where(X < cx, .5*(t0['L']+t1), .5*(t0['R']+t1)); h = np.where(X < cx, .5*(t1-t0['L']), .5*(t1-t0['R']))
    bump = np.cos(np.clip((tt-tc)/h, -1, 1)*np.pi/2)**2
    lo, hi = RADIAL
    radial = _s((r-lo)/(hi-lo))*np.exp(-np.maximum(r-1.15, 0)**2/.08)
    w = (bump*radial).astype(np.float32)
    w = cv2.GaussianBlur(w, (0, 0), ROUND*rx/step)
    w /= max(float(w.max()), 1e-6)
    if ear_dist is not None:
        pts = np.c_[X.ravel(), Y.ravel()]
        w *= ear_hold(pts, ear_dist, rx).reshape(X.shape)
    return w, x0, y0, step


def sample(wmap, v):
    m, x0, y0, step = wmap
    gx = np.clip((v[:, 0]-x0)/step, 0, m.shape[1]-1.001); gy = np.clip((v[:, 1]-y0)/step, 0, m.shape[0]-1.001)
    i, j = gy.astype(int), gx.astype(int); fy, fx = gy-i, gx-j
    return (m[i, j]*(1-fx)*(1-fy)+m[i, j+1]*fx*(1-fy)+m[i+1, j]*(1-fx)*fy+m[i+1, j+1]*fx*fy)


def weight(v, head, ear_roots, ear_dist=None):
    f = head['face']
    cx = f['centre'][0]
    rx = f['rx']
    feat = head['features']
    eye = .5*(feat['eye_L'][1]+feat['eye_R'][1])
    chin = f['centre'][1]+f['ry_down']
    x, y = v[:, 0], v[:, 1]
    a = np.abs(x-cx)/rx
    t = (y-eye)/(chin-eye)
    w = _s((a-.37)/.26)*np.exp(-((a-.81)/.55)**2)
    w *= _s((t-.11)/.2)*_s((.86-t)/.27)
    # the outer cheek above the middle is held (ear root, temple)
    w *= 1-_s((a-.81)/.16)*(1-_s((t-.35)/.17))
    # held where it meets the ears (their own layers: the face's edge there
    # stays on the ear), easing off away from them
    if ear_dist is not None:
        xi = np.clip(np.round(x).astype(int), 0, ear_dist.shape[1]-1)
        yi = np.clip(np.round(y).astype(int), 0, ear_dist.shape[0]-1)
        w *= _s((ear_dist[yi, xi]-EAR_HOLD)/(.17*rx))
        return w, np.sign(x-cx), eye+.49*(chin-eye)
    for k in range(0, len(ear_roots)-1, 2):
        a0, a1 = np.asarray(ear_roots[k], float), np.asarray(ear_roots[k+1], float)
        ab = a1-a0
        t_ = np.clip(((x-a0[0])*ab[0]+(y-a0[1])*ab[1])/max(ab@ab, 1.), 0, 1)
        dseg = np.hypot(x-(a0[0]+t_*ab[0]), y-(a0[1]+t_*ab[1]))
        # (fully over the ear layer's band under the face and the face's
        # cut edge, EAR_HOLD px, then easing off)
        w *= _s((dseg-EAR_HOLD)/(.17*rx))
    return w, np.sign(x-cx), eye+.49*(chin-eye)


def field(v, p, head, ear_roots, gain=GAIN, ear_dist=None, bg=None, wmap=None, soft=False):
    v = np.asarray(v, float)
    w, s, ymid = weight(v, head, ear_roots, ear_dist)
    if wmap is not None:
        w = sample(wmap, v)
    X, Y, Q = (p.get(k, 0.) for k in CHEEK)
    if soft:
        X, Y = knee(X), knee(Y)
    dx = gain['x']*X*w+gain['y']*.12*Y*s*w+gain['soft']*Q*s*w
    dy = -gain['x']*.1*X*s*w+gain['y']*Y*w-gain['squash']*Q*s*(v[:, 1]-ymid)*w
    d = np.c_[dx, dy]
    if bg is not None:
        # where only the background is behind the outline it may swing out
        # but not in (that opens a gap): bg = (distance from the background,
        # its gradient), and a move up that gradient is held near it
        dist, gx, gy = bg
        xi = np.clip(np.round(v[:, 0]).astype(int), 0, dist.shape[1]-1)
        yi = np.clip(np.round(v[:, 1]).astype(int), 0, dist.shape[0]-1)
        inward = d[:, 0]*gx[yi, xi]+d[:, 1]*gy[yi, xi] > 0
        hold = _s((dist[yi, xi]-2*EAR_HOLD)/(.17*head['face']['rx']))
        d = d*np.where(inward, hold, 1.)[:, None]
    return d


def ear_roots(char, meshes):
    """Top and bottom of each ear's inner edge (where it meets the face)."""
    cx = char['head']['face']['centre'][0]
    out = []
    for m in meshes:
        if m['name'] in ('Ear_L', 'Ear_R'):
            v = np.asarray(m['vertices'], float)
            inner = v[np.argsort(np.abs(v[:, 0]-cx))[:max(8, len(v)//6)]]
            out += [inner[inner[:, 1].argmin()], inner[inner[:, 1].argmax()]]
    return out


class CheekRig(Rig):
    def __init__(self, char, names, meshes, gain=GAIN):
        self._meshes = meshes
        super().__init__(char, names)
        self.ear_roots = ear_roots(char, meshes)
        self.gain = gain
        # distance from the ear layers, if the ears are layers of their own
        self.ear_dist = None
        self.bg = None
        ears = [m['name'] for m in meshes if m['name'] in ('Ear_L', 'Ear_R')]
        if ears:
            import cv2
            a = None
            for nm in ears:
                im = cv2.imread(str(char.part(nm)), cv2.IMREAD_UNCHANGED)
                if im is None or im.shape[2] < 4:
                    continue
                al = im[:, :, 3] > 64
                # only the ear that shows: an ear layer under the face runs
                # on under the face's edge down the cheek, and holding the
                # cheek there keeps the outline still on that side
                if EAR_VISIBLE_ONLY and 'Face_Skin' in names and names.index(nm) < names.index('Face_Skin'):
                    face = cv2.imread(str(char.part('Face_Skin')), cv2.IMREAD_UNCHANGED)
                    if face is not None and face.shape[2] == 4:
                        al &= face[:, :, 3] <= 128
                        # (the band under the face sticks out past its edge by a px or two)
                        al = cv2.morphologyEx(al.astype(np.uint8), cv2.MORPH_OPEN,
                                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
                a = al if a is None else (a | al)
            if a is not None:
                self.ear_dist = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
        # where the face's outline has nothing behind it (the jaw over the
        # background) swinging in opens a gap: see field
        if BACK_HOLD and 'Face_Skin' in names:
            import cv2
            i = names.index('Face_Skin')
            face = cv2.imread(str(char.part('Face_Skin')), cv2.IMREAD_UNCHANGED)[:, :, 3] > 128
            back = np.zeros_like(face)
            for k, nm in enumerate(names):
                if nm == 'Face_Skin' or nm.startswith('Pose_') or (k > i and not nm.startswith(('Hair', 'Hat'))):
                    continue
                im = cv2.imread(str(char.part(nm)), cv2.IMREAD_UNCHANGED)
                if im is not None and im.ndim == 3 and im.shape[2] == 4 and im.shape[:2] == face.shape:
                    back |= im[:, :, 3] > 128
            dist = cv2.distanceTransform((back | face).astype(np.uint8), cv2.DIST_L2, 5)
            sm = cv2.GaussianBlur(dist, (0, 0), 2.)
            gx, gy = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
            self.bg = (dist, gx, gy)
        self.soft = bool((char.get('cheek_sway') or {}).get('soft', True))
        self.wmap = None
        if self.soft:
            import cv2
            self.wmap = round_weight(char['head'], self.ear_dist, cv2.imread(str(char.part('Face_Skin')), cv2.IMREAD_UNCHANGED)[:, :, 3])

    def _cheek(self):
        # (the rig's own __init__ asks for the parameters before soft is set)
        return CHEEK[:2] if getattr(self, 'soft', False) or (self.char.get('cheek_sway') or {}).get('soft', True) else CHEEK

    def _params(self):
        keys = [-1., -.5, 0., .5, 1.] if len(self._cheek()) == 2 else [-1., 0., 1.]
        return super()._params()+[(k, keys, 0.) for k in self._cheek()]

    def _axes(self, L):
        axes = super()._axes(L)
        if L.name in TARGETS and not L.copy_of:
            i = next((k for k, a in enumerate(axes) if a.startswith('ParamAngle')), len(axes))
            axes = axes[:i]+self._cheek()+axes[i:]
        return axes

    def _own(self, L, vertices, p, visible):
        v, op = super()._own(L, vertices, p, visible)
        if L.name in TARGETS and any(p.get(k, 0) for k in CHEEK):
            v = v+field(vertices, p, self.char['head'], self.ear_roots, self.gain, self.ear_dist, self.bg,
                        self.wmap, getattr(self, 'soft', False))
        return v, op


# SOFT (12-09, with "cheek_sway": {"soft": true} and gain x1.86): a swing damped
# and scaled so a fast turn (25 deg in .2 s) stays inside the range: normal turn
# 3.6 px, fast 6.5, looking side to side not held at the ends; bounce 37%.
# The pendulums are built like the hair's (vts.physics: one point LENGTH below
# the root, inputs +-10); mobility, delay and scale fitted (12-10) so the sway
# follows turns and nods of five speeds as the soft cheeks approved in VTS did
# (peaks within 1-5%)
SOFT = dict(mob=(.93, .93), delay=(1., 1.), scale=(1.46, 1.52))
SOFT_GAIN = 1.86   # x GAIN for SOFT
LENGTH, ACCEL = 7., 1.2


def physics_settings(mob, delay, scale):
    """Two pendulums on the head angles: the turn swings the cheeks sideways,
    the nod (reflected, as the hair's pitch) up and down. Higher mobility and
    delay swing longer and slower."""
    def one(pid, inp, reflect, out, m, d, sc):
        return {
            'Id': pid,
            'Input': [{'Source': {'Target': 'Parameter', 'Id': inp}, 'Weight': 100, 'Type': 'X', 'Reflect': reflect}],
            'Output': [{'Destination': {'Target': 'Parameter', 'Id': out}, 'VertexIndex': 1, 'Scale': sc,
                        'Weight': 100, 'Type': 'Angle', 'Reflect': False}],
            'Vertices': [
                {'Position': {'X': 0, 'Y': 0}, 'Mobility': 1., 'Delay': 1., 'Acceleration': 1., 'Radius': 0.},
                {'Position': {'X': 0, 'Y': LENGTH}, 'Mobility': m, 'Delay': d, 'Acceleration': ACCEL, 'Radius': LENGTH}],
            'Normalization': {'Position': {'Minimum': -10, 'Default': 0, 'Maximum': 10},
                              'Angle': {'Minimum': -10, 'Default': 0, 'Maximum': 10}}}
    return [one('CheekSwayX', 'ParamAngleX', False, 'ParamCheekSwayX', mob[0], delay[0], scale[0]),
            one('CheekSwayY', 'ParamAngleY', True, 'ParamCheekSwayY', mob[1], delay[1], scale[1])]
