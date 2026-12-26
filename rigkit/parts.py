"""Per-part 3-D head turn (12-02, round 2).

Every head layer gets its own place on one 3-D head and is turned and
projected by itself, the way a hand-made XY rig gives each part its own
deformer, instead of all layers sampling one shared displacement field.
Inside a layer the motion stays continuous (no seams within a layer).

Head: horizontal sections per canvas row. Half-widths come from the
layers' own outlines, front depth and section centre from a plain head
(eye-level half-width = 1). Yaw turns about the neck's
vertical axis, pitch about a horizontal axis at the neck top, then the
head is projected straight on.

  face skin   front of the head; its outline goes to the projected section
              silhouette (far side: where the cheek folds away, near side:
              the full section, so the near cheek widens with skin instead
              of uncovering what is behind). Ears in the layer turn about
              their root: the near ear widens, the far one narrows.
  features    each rides the face as one piece with its own depth (nose
              most, eyes set in), plus the hand-rigging rules.
  bangs/side  the face shell plus a hair offset (bangs move more than the
              forehead); beyond the face edge the hair tilts back like the
              ears (near side widens, far side narrows).
  back hair   the back half of the head: moves against the turn, near
              side widens and far side narrows (Mao: 1.31 / 0.80). With
              nothing over the crown the layer is most of the hairdo: the
              crown turns as a closed shell and beside the face the hair
              keeps up with the face's edge (open_crown).
  hat         a closed shell: outline stays on its silhouette, the pattern
              flows across it.
  glasses     a rigid plane in front of the eyes.
  neck        a cylinder twisting toward the chin, outline fixed.
"""
import numpy as np
import cv2

from .rig import Rig, _rotate
from .context import smooth
from . import cheek, hairwarp

# the head's side profile, in eye-level half-widths (a plain head; a measured
# anime head's profile turned the parts about 1 px differently): below the
# eyes the face's front stands FRONT before the section centre, which goes back
# in a straight line to CENTRE_CHIN at the chin; above them the crown is round
FRONT, CENTRE_CHIN = .9, .8


def _alpha(char, name):
    a = cv2.imread(str(char.part(name)), -1)
    return a[:, :, 3].astype(np.float32)/255


def _smooth1d(v, sigma):
    if sigma <= 0:
        return v
    k = int(3*sigma)+1
    x = np.arange(-k, k+1)
    w = np.exp(-x*x/(2*sigma*sigma)); w /= w.sum()
    pad = np.r_[np.full(k, v[0]), v, np.full(k, v[-1])]
    return np.convolve(pad, w, 'valid')


class Outline:
    """Left/right half-widths of a layer around x = cx, per canvas row,
    smoothed; rows outside the layer repeat the nearest edge row."""

    def __init__(self, a, cx, sigma=3., thr=.5):
        on = a > thr
        H, W = on.shape
        rows = np.where(on.any(1))[0]
        self.y0, self.y1 = int(rows[0]), int(rows[-1])
        xl = on[rows].argmax(1).astype(float)
        xr = (W-1-on[rows][:, ::-1].argmax(1)).astype(float)
        L = np.interp(np.arange(H), rows, cx-xl)
        R = np.interp(np.arange(H), rows, xr-cx)
        self.L = np.maximum(_smooth1d(L, sigma), 4.)
        self.R = np.maximum(_smooth1d(R, sigma), 4.)
        self.cx = cx

    def half(self, dx, y):
        yy = np.clip(y, 0, len(self.L)-1)
        r = np.interp(yy, np.arange(len(self.R)), self.R)
        l = np.interp(yy, np.arange(len(self.L)), self.L)
        return np.where(dx >= 0, r, l)


def _hermite(t, p0, p1, m0, m1):
    t2, t3 = t*t, t*t*t
    return (2*t3-3*t2+1)*p0+(t3-2*t2+t)*m0+(-2*t3+3*t2)*p1+(t3-t2)*m1


def turn_rows(dx, R, c, d, phi, near_follow=0., u0=.8, back=False, far_closed=False,
              k_near=None, k_far=None, annulus=True, u0_near=None, d_sil=None):
    """Yaw of points on horizontal sections.

    dx: x from the axis; R: half-width of the section on the point's side;
    c: section centre depth; d: half-depth (front half z = c + d*sqrt(1-u^2),
    back half z = c - d*sqrt(1-u^2)). The outline (u = +-1) goes to the
    section silhouette; between u0 and the outline the points ease into it.
    near_follow: 0 keeps the near outline on the full-section silhouette,
    1 lets it rotate with the front edge. Points past the outline carry on
    from it, scaled by k_near / k_far (default: cos phi).
    Returns x' (from the axis) and the depth after the yaw."""
    dx = np.asarray(dx, float)
    if phi < 0:
        x, z1 = turn_rows(-dx, R, c, d, -phi, near_follow, u0, back, far_closed, k_near, k_far, annulus, u0_near, d_sil)
        return -x, z1
    R = np.broadcast_to(np.asarray(R, float), dx.shape)
    c = np.broadcast_to(np.asarray(c, float), dx.shape)
    d = np.broadcast_to(np.asarray(d, float), dx.shape)
    cp, sp = np.cos(phi), np.sin(phi)
    sg = -1. if back else 1.
    over = dx/R
    u = np.clip(over, -1, 1)

    def g(uu):
        return R*uu*cp+(c+sg*d*np.sqrt(np.clip(1-uu*uu, 0, 1)))*sp

    def dg(uu):
        return R*cp-sg*d*uu/np.sqrt(np.clip(1-uu*uu, 1e-6, 1))*sp

    z = c+sg*d*np.sqrt(1-u*u)
    x = g(u)
    Ds = d if d_sil is None else np.broadcast_to(np.asarray(d_sil, float), dx.shape)
    S = np.sqrt((R*cp)**2+(Ds*sp)**2)
    sil_far, sil_near = c*sp+S, c*sp-S
    edge_far, edge_near = R*cp+c*sp, -R*cp+c*sp
    if back:
        far = sil_far if far_closed else edge_far
        near = sil_near
    else:
        far = sil_far
        near = sil_near+near_follow*(edge_near-sil_near)
    if annulus and phi > 0:
        uf = R*cp/np.maximum(np.sqrt((R*cp)**2+(d*sp)**2), 1e-6)    # |u| where the surface folds
        a0 = np.minimum(u0, .95*uf)
        # far side (front shell folds here; back shell only if closed)
        if not back or far_closed:
            m = u > a0
            if m.any():
                p0 = g(a0); D = np.maximum(far-p0, 1e-6)
                t = (u-a0)/(1-a0)
                m0 = np.clip(dg(a0)*(1-a0), 0, 3*D); m1 = .35*D
                x = np.where(m, _hermite(t, p0, far, m0, m1), x)
        # near side (back shell folds here; front shell eases to the
        # silhouette over a wide band, so the near cheek widens evenly)
        a0 = a0 if u0_near is None else np.minimum(u0_near, .95*uf)
        m = u < -a0
        if m.any():
            p0 = g(-a0); D = np.maximum(p0-near, 1e-6)
            t = (-u-a0)/(1-a0)
            # the front shell's last band moves with its outline unstretched
            # (the drawn contour and hair edge there keep their width); the
            # widening goes to the middle of the cheek
            m0 = np.clip(dg(-a0)*(1-a0), 0, 3*D); m1 = .35*D if back else np.clip((1-a0)*R, 0, 3*D)
            x = np.where(m, p0-_hermite(t, 0, D, m0, m1), x)
    else:
        far, near = (edge_far, edge_near) if not annulus else (far, near)
    kn = cp if k_near is None else k_near
    kf = cp if k_far is None else k_far
    x = np.where(over > 1, far+(dx-R)*kf, x)
    x = np.where(over < -1, near+(dx+R)*kn, x)
    z1 = -dx*sp+z*cp
    return x, z1


class Head3D:
    """The head the parts sit on, measured from the character's layers."""

    def __init__(self, char, yaw=25., pitch=12., depth=1., edge=.12, near_follow=.25,
                 ear_slope=.6, hair_slope=(0., .35), back_slope=(.9, .1),
                 bang=.13, side=.07, hat=.12, back_depth=.95, nape_depth=.55,
                 pivot_back=.3, nose=.22, mouth=.08, brow=.06, eye=-.03, rigid=.7,
                 eye_far=.06, eye_near=.02, corner=.08, twist=.8, u0_near=.45, crown=1.7, smooth_px=10.,
                 axis_back=0., hair_hold=1.2, ear_near_max=1., clamp=.05, iris_par=.15,
                 pitch_down=None, eye_w=None, brow_w=None, pitch_up_r=None, pitch_down_r=None, feat_r=None,
                 face_r=None, ear_far_w=None, side_r=None, ear_r=None, bang_r=None):
        h = char['head']
        f = h['face']
        self.char = char
        self.cx = float(f['centre'][0])
        self.yaw, self.pitch = np.deg2rad(yaw), np.deg2rad(pitch)
        self.pitch_down = self.pitch if pitch_down is None else np.deg2rad(pitch_down)
        # target widths at full turn (near, far), x the rest width; None keeps
        # what the surface gives
        self.eye_wt, self.brow_wt = eye_w, brow_w
        # where the features go across, as a ratio of the nose's shift
        # (eye_near, eye_far, mouth; brows follow their eye); None: the surface
        self.feat_r = feat_r
        # where the face's outline and middle go, as a ratio of the nose's
        # shift (near, middle, far), as in the official samples: the face
        # slides and keeps its width; None: the surface
        self.face_r = face_r
        self._corr = True
        # far ear width at full turn (official samples x.85); None: it closes
        self.ear_far_w = ear_far_w
        # side locks and ears under the face, as a ratio of the nose's shift
        # (near, far); official samples: locks go with the outline (.40/.31),
        # ears lag behind it (.30/.16)
        self.side_r, self.ear_r = side_r, ear_r
        # bangs and side locks as one mass of hair (official samples): the
        # middle of the bangs goes bang_r of the nose's shift, falling toward
        # the head's sides to what the outline does there; None: own shells
        self.bang_r = bang_r
        self.feat = {k: np.array(v, float) for k, v in h['features'].items()}
        self.eye_y = .5*(self.feat['eye_L'][1]+self.feat['eye_R'][1])
        self.mouth_y = self.feat['mouth'][1]
        face = _alpha(char, 'Face_Skin')
        # ears in layers of their own (fills.py --ears) count as the face's
        self.ear_split = False
        for nm in ('Ear_L', 'Ear_R'):
            try:
                face = np.maximum(face, _alpha(char, nm))
                self.ear_split = True
            except Exception:
                pass
        self.face = Outline(face, self.cx, 3.)
        self.chin_y = self.face.y1
        # the crown: the face layer often stops at a hat or the hairline, so
        # take the higher of its top and an anime head's proportion
        self.top_y = min(self.face.y0, self.eye_y-crown*(self.chin_y-self.eye_y))
        self._ears(face)
        # eye-level half-width of the head: the unit of the profile
        ye = int(round(self.eye_y))
        self.W = .5*(self.face.L[ye]+self.face.R[ye])
        self.depth, self.edge, self.near_follow = depth, edge, near_follow
        self.ear_slope, self.hair_slope, self.back_slope = ear_slope, hair_slope, back_slope
        self.off = dict(bang=bang, side=side, hat=hat)
        self.hat_tip = 0.     # set by PartRig for a hat over the forehead
        self.hat_ball = 0.
        self.hat_hug = 0.     # set by PartRig for a cap: its lower band goes with the head
        self.crown_open = False  # set by PartRig: nothing over the crown (open_crown)
        self._hug_yb = None
        self._hat_sec = None  # centered smooth cross-sections (y0, y1, xm, rm) for Hat
        self._hair_dome = None  # measured (dome_L, dome_R) for front-hair elliptical profile
        self.back_depth, self.nape_depth = back_depth, nape_depth
        self.bump = dict(nose=nose, mouth=mouth, brow=brow, eye=eye)
        self.rigid = rigid
        self.eye_far, self.eye_near, self.corner = eye_far, eye_near, corner
        self.twist = twist
        self.u0_near = u0_near
        self.temple_y = self.eye_y-.35*(self.eye_y-self.top_y)
        piv = h['pivot']
        self.yp, self.zp = float(piv[1]), -pivot_back*self.W
        self.outlines = {}
        self._grids = {}
        self.smooth_px = smooth_px
        self.eye_w = .25*abs(self.feat['eye_R'][0]-self.feat['eye_L'][0])
        # the neck's turning axis is behind the middle of the head, so the
        # whole head moves toward the turn (Codex view .3W, Hiyori .1W)
        self.axis = axis_back*self.W
        self.hair_hold = hair_hold
        self.ear_near_max = ear_near_max
        self.clamp, self.iris_par = clamp, iris_par
        self.extent = {}          # feature name -> px from its centre to its outer tip
        self.extent_in = {}       # ... and to its inner tip
        # pitch: how far each row moves, as a ratio of the eye line's shift
        # (brow, eye, nose, mouth, chin). In drawn views the chin moves less
        # than the eyes (looking up shows the jaw's underside; looking down
        # the lower face shortens), unlike points on a turning solid.
        self._pk = {}
        for sgn, r, psi in ((1, pitch_up_r, self.pitch), (-1, pitch_down_r, -self.pitch_down)):
            if r is not None:
                self._pk[sgn] = self._pitch_gain(r, psi)

    # ---------------------------------------------------------- the head
    def _ears(self, a):
        """Ears inside the face layer: rows where the outline juts past a
        smooth face line. The root line bridges the face outline across them."""
        o = self.face
        self.ear = {}
        H = len(o.L)
        ys = np.arange(H)
        for side, arr in (('L', o.L), ('R', o.R)):
            lo, hi = int(self.eye_y-.6*(self.chin_y-self.eye_y)), int(self.mouth_y)
            seg = arr[lo:hi]
            # a straight line between the rows just outside the band is the
            # face line; the ear is what sticks out past it
            base = np.interp(np.arange(lo, hi), [lo, hi-1], [arr[lo], arr[hi-1]])
            out = seg-base > 8
            if not out.any():
                continue
            idx = np.where(out)[0]
            y0, y1 = lo+idx[0]-6, lo+idx[-1]+2
            root = arr.copy()
            root[y0:y1+1] = np.interp(ys[y0:y1+1], [y0, y1], [arr[y0], arr[y1]])
            self.ear[side] = (y0, y1, root)
            if side == 'L':
                o.L = root
            else:
                o.R = root

    def rows(self, y):
        """Front depth, section centre (px) on rows y."""
        t = (y-self.eye_y)/(self.chin_y-self.eye_y)
        s = (self.eye_y-y)/(self.eye_y-self.top_y)
        down = t >= 0
        front = np.where(down, FRONT, FRONT*np.sqrt(np.clip(1-s*s, 0, 1)))
        centre = np.where(down, CENTRE_CHIN*np.clip(t, 0, None), 0.)
        # the face edge sits a little in front of the head's widest line
        # between the brows and the mouth (the near cheek line moves in)
        bell = np.exp(-((y-.5*(self.eye_y+self.mouth_y))/(.75*(self.mouth_y-self.top_y)/2))**2)
        centre = centre+self.edge*bell
        k = self.W*self.depth
        return front*k, centre*k

    def dsil(self, y, R, d):
        """Silhouette depth: above the eyes the head is round, so its outline
        stays put as it turns; lower down the face's own section decides."""
        w = smooth(1.5*(self.eye_y-y)/(self.eye_y-self.face.y0))
        return d+(np.maximum(R, d)-d)*w

    def _pitch_gain(self, r, psi):
        """Per-row factor on the depth that drives the pitch, so that at the
        full pitch psi the brows, eyes, nose, mouth and chin move by the
        ratios r of the eyes' shift (each measured where it sits: the eyes
        off the centre line, the nose standing out of the face)."""
        F = self.feat
        pts = [(.5*(F['brow_L'][0]+F['brow_R'][0]), .5*(F['brow_L'][1]+F['brow_R'][1]), self.bump['brow']),
               (F['eye_L'][0], self.eye_y, self.bump['eye']),
               (F['nose'][0], F['nose'][1], self.bump['nose']),
               (F['mouth'][0], self.mouth_y, self.bump['mouth']),
               (self.cx, self.chin_y-3, 0.)]
        x, ys, e = (np.array(v, float) for v in zip(*pts))
        dx = x-self.cx
        R = self.face.half(dx, ys)
        f, c = self.rows(ys)
        z = c+(f-c)*np.sqrt(np.clip(1-(dx/R)**2, 0, 1))
        sp = np.sin(psi)
        cos_t = (ys-self.yp)*(np.cos(psi)-1)
        extra = -e*self.W*sp
        eye = cos_t[1]-(z[1]-self.zp)*sp+extra[1]
        return ys, (cos_t+extra-np.asarray(r, float)*eye)/((z-self.zp)*sp)

    def _pitch(self, y, z1, psi):
        if not psi:
            return y
        yr, zr = y-self.yp, z1-self.zp
        g = self._pk.get(1 if psi > 0 else -1)
        if g is not None:
            zr = zr*np.interp(y, g[0], g[1])
        return self.yp+yr*np.cos(psi)-zr*np.sin(psi)

    def angles(self, yaw, pitch):
        return self.yaw*yaw, (self.pitch if pitch > 0 else self.pitch_down)*pitch

    def _ax(self, x, z1, phi, hold=1.):
        """The turn is about the neck axis, axis_back behind the head's
        middle: everything on the head also shifts toward the turn."""
        a = self.axis*hold
        return x+a*np.sin(phi), z1+a*(np.cos(phi)-1)

    def _hold(self, y):
        """Hair hanging below the chin is handed over to the body: the
        head's shift fades out over hair_hold x (chin - eye line)."""
        return 1-smooth((y-self.chin_y)/(self.hair_hold*(self.chin_y-self.eye_y)))

    # ---------------------------------------------------------- the face
    def face_map(self, v, phi, psi, ears=True, annulus=True, extra=0.):
        """The face map, sampled on a 2 px grid and smoothed mostly up and
        down: row by row the outline lands on the silhouette, but where the
        outline runs nearly flat (the jaw) neighbouring rows shift by
        different amounts and would shear the drawn line into steps."""
        v = np.asarray(v, float)
        if not (phi or psi) or not annulus:
            return self._face_map(v, phi, psi, ears, annulus, extra)
        key = (round(float(phi), 6), round(float(psi), 6), ears, bool(self.face_r) and self._corr)
        if key not in self._grids:
            x0, x1 = self.cx-self.face.L.max()-60, self.cx+self.face.R.max()+60
            y0, y1 = self.face.y0-30, self.chin_y+40
            gx, gy = np.arange(x0, x1+2, 2.), np.arange(y0, y1+2, 2.)
            X, Y = np.meshgrid(gx, gy)
            P = np.c_[X.ravel(), Y.ravel()]
            D = (self._face_map(P, phi, psi, ears, annulus, 0.)-P).reshape(len(gy), len(gx), 2)
            D = cv2.GaussianBlur(D.astype(np.float32), (0, 0), sigmaX=1., sigmaY=self.smooth_px/2)
            self._grids[key] = (gx, gy, D)
            if len(self._grids) > 64:
                self._grids.pop(next(iter(self._grids)))
        gx, gy, D = self._grids[key]
        fx = np.clip((v[:, 0]-gx[0])/2, 0, len(gx)-1.001); fy = np.clip((v[:, 1]-gy[0])/2, 0, len(gy)-1.001)
        i, j = fy.astype(int), fx.astype(int); ty, tx = (fy-i)[:, None], (fx-j)[:, None]
        d = (D[i, j]*(1-tx)*(1-ty)+D[i, j+1]*tx*(1-ty)+D[i+1, j]*(1-tx)*ty+D[i+1, j+1]*tx*ty)
        out = v+d
        inside = (v[:, 0] > gx[0]) & (v[:, 0] < gx[-1]) & (v[:, 1] > gy[0]) & (v[:, 1] < gy[-1])
        if not inside.all():
            out[~inside] = self._face_map(v[~inside], phi, psi, ears, annulus, 0.)
        if extra:
            out = self._extra(v, out, phi, psi, extra)
        return out

    def _extra(self, v, out, phi, psi, e):
        """A part standing e px further out of the face (nose, brows)."""
        out = out.copy()
        out[:, 0] += e*np.sin(phi)*np.cos(psi)
        out[:, 1] -= e*np.cos(phi)*np.sin(psi)
        return out

    def _face_map(self, v, phi, psi, ears=True, annulus=True, extra=0.):
        v = np.asarray(v, float)
        dx, y = v[:, 0]-self.cx, v[:, 1]
        R = self.face.half(dx, y)
        f, c = self.rows(y)
        d = np.maximum(f-c, 1.)
        z_extra = extra
        x, z1 = turn_rows(dx, R, c, d, phi, self.near_follow, annulus=annulus, u0_near=self.u0_near,
                          d_sil=self.dsil(y, R, d))
        if ears and self.ear:
            # past the root line in the ear rows: the ear plate tilts back
            # from its root (slope .6: at a full turn the near ear widens x1.12,
            # the far one narrows x.8-.85, as in the official samples), so it widens on the near side and
            # narrows on the far side, hinged at the moved root
            cp, sp = np.cos(phi), np.sin(phi)
            for side, (y0, y1, root) in self.ear.items():
                sgn = -1. if side == 'L' else 1.
                e = sgn*dx-np.interp(y, np.arange(len(root)), root)
                w = smooth((y-y0)/12)*smooth((y1-y)/14)
                m = (e > 0) & (sgn*dx > 0) & (w > 0)
                if not m.any():
                    continue
                R0 = np.interp(y[m], np.arange(len(root)), root)
                xr, zr = turn_rows(np.full(m.sum(), sgn*R0), R0, c[m], d[m], phi, self.near_follow, annulus=annulus,
                                   u0_near=self.u0_near, d_sil=self.dsil(y[m], R0, d[m]))
                k = sgn*cp-self.ear_slope*sp
                if (phi > 0) == (sgn > 0):
                    if self.ear_far_w is not None and self.ear_split:
                        # far ear: narrows on its root and moves with the
                        # outline (official samples: x.85 at full turn)
                        k = sgn*(1-(1-self.ear_far_w)*abs(sp)/np.sin(self.yaw))
                    else:
                        # far ear: goes behind the cheek; the layer cannot put it
                        # under the face, so it closes onto its root by full turn
                        k = sgn*abs(cp)*max(0., 1-abs(sp)/np.sin(self.yaw))
                else:
                    # near ear: turns toward the viewer but keeps its size
                    # (Codex view, Hiyori: x1.0)
                    k = sgn*min(abs(k), self.ear_near_max)
                xe = xr+e[m]*k
                ze = zr-e[m]*(self.ear_slope*cp+sgn*sp)
                x[m] = x[m]+(xe-x[m])*w[m]
                z1[m] = z1[m]+(ze-z1[m])*w[m]
        x = x+z_extra*np.sin(phi)
        z1 = z1+z_extra*np.cos(phi)
        x, z1 = self._ax(x, z1, phi)
        if self.face_r and phi and self._corr:
            x = x+self._slide(dx, y, R, phi, psi)
        y2 = self._pitch(y, z1, psi)
        return np.c_[x+self.cx, y2]

    def nose_shift(self, phi, psi):
        """The nose's shift on the turning solid: the turn's amplitude, which
        the face_r / feat_r ratios are taken of."""
        old, self._corr = self._corr, False
        try:
            n = self.feat['nose']
            return self.face_map(n[None], phi, psi, ears=False, extra=self.bump['nose']*self.W)[0, 0]-n[0]
        finally:
            self._corr = old

    def _slide(self, dx, y, R, phi, psi):
        """Row by row, move the near outline, the middle and the far outline
        to their share of the nose's shift (a parabola across the row, flat
        past the outline). Toward the chin the outline joins the middle."""
        s = 1. if phi > 0 else -1.
        N = self.nose_shift(phi, psi)
        rn, rc, rf = self.face_r
        ys, inv = np.unique(np.round(y), return_inverse=True)
        Rn = self.face.half(np.full(len(ys), -s), ys)
        Rf = self.face.half(np.full(len(ys), s), ys)
        old, self._corr = self._corr, False
        try:
            P = np.r_[np.c_[self.cx-s*Rn, ys], np.c_[np.full(len(ys), self.cx), ys], np.c_[self.cx+s*Rf, ys]]
            D = self._face_map(P, phi, 0., ears=False)[:, 0]-P[:, 0]
        finally:
            self._corr = old
        n = len(ys)
        dn, dc, df = D[:n], D[n:2*n], D[2*n:]
        k = np.clip(.5*(Rn+Rf)/(.6*self.W), 0, 1)
        cn = (rc+(rn-rc)*k)*N-dn
        cc = rc*N-dc
        cf = (rc+(rf-rc)*k)*N-df
        cn, cc, cf = cn[inv], cc[inv], cf[inv]
        u = np.clip(s*dx/np.maximum(R, 1.), -1, 1)       # -1 near outline, +1 far
        # above the eyes the head stays round (hat, bangs and back hair ride
        # it): the slide fades out toward the temples
        w = smooth((y-self.temple_y)/(self.eye_y-self.temple_y))
        return (cc+.5*(cf-cn)*u+.5*(cf+cn-2*cc)*u*u)*w

    def front_hair(self, v, phi, psi):
        """Across shift of the hair in front of the face (bangs and side
        locks), one smooth field of the rest position, so where See-through
        cut one strand into two layers both halves move alike. Across a row
        the shift follows a 3-D elliptical dome profile sqrt(1-(k*u)^2) over
        the front hair's own width (not bare skin width, which caves in the
        side hair on big turns), easing back toward the face width below the
        mouth so neck-held strands never bunch."""
        v = np.asarray(v, float)
        dx, y = v[:, 0]-self.cx, v[:, 1]
        N = self.nose_shift(phi, psi)
        sd = np.where(dx >= 0, 1., -1.)
        ye = int(round(self.eye_y))
        Rf = np.where(dx >= 0, self.face.R[ye], self.face.L[ye])
        if self._hair_dome is not None:
            Rd_top = np.where(dx >= 0, self._hair_dome[1], self._hair_dome[0])
            low = smooth((y-self.mouth_y)/max(self.chin_y-self.mouth_y, 1.))
            Rs = Rd_top+(Rf-Rd_top)*low
        else:
            Rs = Rf
        u = np.clip(dx/np.maximum(Rs, 1.), -1, 1)
        edge = np.c_[self.cx+sd*Rf, np.full_like(y, float(ye))]
        re = (self.face_map(edge, phi, psi, ears=False)[:, 0]-edge[:, 0])/N
        e0 = np.sqrt(1.-HAIR_ELL_K*HAIR_ELL_K)
        ell = (np.sqrt(np.clip(1.-(HAIR_ELL_K*u)**2, 0., 1.))-e0)/(1.-e0)
        if self._hair_dome is not None:
            ell = ell+(1.-u*u-ell)*low
        r = re+(self.bang_r-re)*ell
        return r*N*self._hold(y)

    def _brim(self, char):
        """Lowest row of the hat in each column (nan where there is none)."""
        if not hasattr(self, '_brim_y'):
            a = _alpha(char, 'Hat') > .5
            rows = np.arange(a.shape[0])[:, None]
            yb = np.where(a.any(0), np.where(a, rows, -1).max(0), np.nan).astype(float)
            ok = ~np.isnan(yb)
            ys = yb.copy()
            ys[ok] = _smooth1d(yb[ok], 2.)
            self._brim_y = ys
        return self._brim_y

    def under_brim(self, char, v, out, phi, psi, L=.6):
        """Hair under a hat's brim goes with the brim (official Mao: bangs
        top and brim .7-1.0 of the eyes' shift looking up); below it, over L
        x W, the hair's own motion takes over."""
        v = np.asarray(v, float)
        yb_col = self._brim(char)
        xi = np.clip(np.round(v[:, 0]).astype(int), 0, len(yb_col)-1)
        yb = yb_col[xi]
        has = ~np.isnan(yb)
        if not has.any():
            return out
        pts = np.c_[v[has, 0], yb[has]-2]
        dh = self.closed(pts, phi, psi, self.outline(char, 'Hat', 10.), self.off['hat'])-pts
        w = 1-smooth((v[has, 1]-yb[has])/(L*self.W))
        out = out.copy()
        d = out[has]-v[has]
        out[has] = v[has]+d+(dh-d)*w[:, None]
        return out

    def edge_slide(self, dx, phi, psi):
        """The slide of the outline on each point's side at the eye line:
        side locks hang in front of it and go with it."""
        if not (self.face_r and phi):
            return np.zeros(len(dx))
        n = len(dx)
        return self._slide(np.where(np.asarray(dx) >= 0, 1e6, -1e6), np.full(n, self.eye_y), np.ones(n), phi, psi)

    def feature(self, v, name, phi, psi):
        """A part that moves as one piece on the face: the face map's local
        affine at its centre (rigid share), its own depth, and the
        hand-rigging rules."""
        kind = name.split('_')[0]
        cen = self.feat[name]
        e = self.bump.get(kind, 0.)*self.W
        h = 2.
        P = np.array([cen, cen+[h, 0], cen-[h, 0], cen+[0, h], cen-[0, h]])
        M = self.face_map(P, phi, psi, ears=False, extra=e)
        m0 = M[0]
        jx = (M[1]-M[2])/(2*h); jy = (M[3]-M[4])/(2*h)
        q = np.asarray(v, float)-cen
        I = np.eye(2)
        J = np.c_[jx, jy]
        A = I+self.rigid*(J-I)
        out = m0+q@A.T
        s = np.sign(phi)
        far = (cen[0]-self.cx)*s > 0
        if phi and self.feat_r:
            # the turn spec: each feature crosses this share of the nose's shift
            ns = self.nose_shift(phi, psi)
            side = 'far' if far else 'near'
            r = (1. if kind == 'nose' else self.feat_r['mouth'] if kind == 'mouth' else
                 self.feat_r.get(f'brow_{side}', self.feat_r[f'eye_{side}']) if kind == 'brow' else self.feat_r[f'eye_{side}'])
            d = cen[0]+r*ns-m0[0]
            m0 = m0+[d, 0]
            out[:, 0] += d
        if not phi or kind not in ('eye', 'brow'):
            return out
        t = np.sin(abs(phi))/np.sin(self.yaw)
        k = 1.
        wt = self.eye_wt if kind == 'eye' else self.brow_wt
        ext, ext_in = self.extent.get(name), self.extent_in.get(name)
        if wt is not None and ext:
            # rescale about the centre to the target width (lash tip to tip)
            sc = 1. if cen[0] > self.cx else -1.
            tips = np.array([[cen[0]+sc*ext, cen[1]], [cen[0]-sc*ext_in, cen[1]]])
            q = m0+(tips-cen)@A.T
            now = abs(q[0, 0]-q[1, 0])/(ext+ext_in)
            target = 1+((wt[1] if far else wt[0])-1)*t
            k = target/max(now, 1e-3)
            out[:, 0] = m0[0]+(out[:, 0]-m0[0])*k
        elif kind == 'eye':
            k = 1-(self.eye_far if far else self.eye_near)*t
            out[:, 0] = m0[0]+(out[:, 0]-m0[0])*k
        if kind == 'eye' and far:
            outer = np.clip((np.asarray(v)[:, 0]-cen[0])*s/self.eye_w, 0, 1)
            out[:, 1] -= (out[:, 1]-m0[1])*self.corner*t*outer
        if far and ext and self.clamp is not None:
            # the far eye and brow stay inside the cheek outline (Hiyori's
            # outer corner touches it; in the Codex view the cheek hides it):
            # the outer half is eased in, the inner half is unchanged
            tip = np.array([[cen[0]+s*ext, cen[1]]])
            t_out = s*((m0+(tip-cen)@A.T)[0, 0]-m0[0])*k
            R = self.face.half(np.array([s]), np.array([cen[1]]))[0]
            edge = self.face_map(np.array([[self.cx+s*R, cen[1]]]), phi, psi, ears=False)[0, 0]
            t_lim = s*(edge-m0[0])-self.clamp*self.W
            if 0 < t_lim < t_out:
                a = t_out/t_lim-1
                tt = s*(out[:, 0]-m0[0])
                pos = tt > 0
                u = tt[pos]/t_out
                out[pos, 0] = m0[0]+s*t_out*u/(1+a*u)
        return out

    # ---------------------------------------------------------- shells
    def outline(self, char, name, sigma=6.):
        if name not in self.outlines:
            a = _alpha(char, name)
            if name == 'Hat' and char.part('Hat_Behind').exists():
                a = np.maximum(a, _alpha(char, 'Hat_Behind'))   # the whole hat
            self.outlines[name] = Outline(a, self.cx, sigma)
        return self.outlines[name]

    def hair_front(self, v, phi, psi, off, slope):
        """Bangs: on the face shell plus an offset; past the face edge they
        tilt back like the ears."""
        v = np.asarray(v, float)
        dx, y = v[:, 0]-self.cx, v[:, 1]
        # below the mouth the hair hangs beside the head, not on the jaw
        yy = np.clip(y, self.top_y+8, self.mouth_y)
        R = self.face.half(dx, yy)
        f, c = self.rows(yy)
        d = np.maximum(f-c, 1.)
        cp, sp = np.cos(phi), np.sin(phi)
        kn, kf = cp+slope[0]*abs(sp), cp-slope[1]*abs(sp)
        # near edge rotates with the front (the hair hangs in front of it),
        # far side eases into the fold so the layer never folds over itself
        x, z1 = turn_rows(dx, R, c, d, phi, near_follow=1., k_near=kn, k_far=kf)
        o = off*self.W
        x = x+o*sp
        z1 = z1+o*cp
        x, z1 = self._ax(x, z1, phi)
        return np.c_[x+self.cx, self._pitch(y, z1, psi)]

    def strands(self, v, phi, psi, off, umax=.9, scale=1., follow=True):
        """Side locks hang straight down from the temple as ribbons facing
        forward: every point takes the head's depth at the temple row, and
        past the face edge the depth stays (a lock beside the cheek is as far
        forward as its inner part), so a lock moves almost whole."""
        v = np.asarray(v, float)
        dx, y = v[:, 0]-self.cx, v[:, 1]
        yr = np.full_like(y, self.temple_y)
        R = self.face.half(dx, yr)
        f, c = self.rows(yr)
        u = np.clip(dx/R, -umax, umax)
        z = (c+(f-c)*np.sqrt(1-u*u))*scale+off*self.W
        x = dx*np.cos(phi)+z*np.sin(phi)
        z1 = -dx*np.sin(phi)+z*np.cos(phi)
        x, z1 = self._ax(x, z1, phi, self._hold(y))
        if follow and self.side_r and self.face_r and phi:
            # the lock goes with the outline it hangs in front of
            # (from the eye line down; up at the temple it stays with the
            # head, under the hat or bangs, as the face's slide fades there)
            # up under the hat its top stays with the head's outline there,
            # as the hat's own outline does, so no gap opens between them)
            far = np.sign(dx) == np.sign(phi)
            r = np.where(far, self.side_r[1], self.side_r[0])
            w = smooth((y-self.temple_y)/(self.eye_y-self.temple_y))
            yt = np.clip(y, self.face.y0, self.eye_y)
            sd = np.where(dx >= 0, 1., -1.)
            edge = np.c_[self.cx+sd*self.face.half(sd, yt), yt]
            top = self.face_map(edge, phi, 0., ears=False)[:, 0]-edge[:, 0]
            x = dx+top+(r*self.nose_shift(phi, psi)*self._hold(y)-top)*w
        elif follow:
            x = x+self.edge_slide(dx, phi, psi)*self._hold(y)
        return np.c_[x+self.cx, self._pitch(y, z1, psi)]

    def back(self, v, phi, psi, slope):
        v = np.asarray(v, float)
        dx, y = v[:, 0]-self.cx, v[:, 1]
        yy = np.clip(y, self.top_y+8, None)
        # the back of the head: as wide as the face down to the mouth, then
        # narrowing to the nape; centred on the axis
        Rm = self.face.half(dx, np.full_like(y, self.mouth_y))
        R = np.where(yy <= self.mouth_y, self.face.half(dx, np.minimum(yy, self.mouth_y)), Rm)
        tn = smooth((y-self.mouth_y)/(self.chin_y-self.mouth_y+40))
        dep = self.W*(self.back_depth+(self.nape_depth-self.back_depth)*tn)
        top = smooth((y-self.top_y)/(.5*(self.eye_y-self.top_y)))
        d = dep*(.35+.65*top)
        cp, sp = np.cos(phi), np.sin(phi)
        kn, kf = cp+slope[0]*abs(sp), cp-slope[1]*abs(sp)
        # the far outline stays on the silhouette (what sits on top of it,
        # hat and scalp, keeps its outline too); past it the hair narrows
        x, z1 = turn_rows(dx, R, 0., d, phi, back=True, far_closed=True, k_near=kn, k_far=kf)
        # the top of this layer is the hair over the crown, seen from the
        # front: it rides the scalp (as the face layer's top does) and hands
        # over to the back of the head by the eye line
        ys = np.clip(y, self.face.y0+4, self.mouth_y)
        Rf = self.face.half(dx, ys)
        f, c = self.rows(ys)
        df = np.maximum(f-c, 1.)
        xf, zf = turn_rows(dx, Rf, c, df, phi, self.near_follow, u0_near=self.u0_near,
                           k_near=kn, k_far=kf, d_sil=self.dsil(ys, Rf, df))
        w = smooth((self.eye_y-y)/(self.eye_y-self.face.y0))[:, None][:, 0]
        x = x+(xf-x)*w
        z1 = z1+(zf-z1)*w
        x, z1 = self._ax(x, z1, phi, self._hold(y))
        return np.c_[x+self.cx, self._pitch(y, z1, psi)]

    def open_crown(self, v, out, phi, psi, ol):
        """Back hair with nothing over the crown (no hat or band): the layer
        is most of the hairdo seen from the front, crown and the sides of
        the face, not only what hangs behind the head (corn: 56% of the hair
        seen above the chin; the back rule above left it nearly still while
        the bangs went .82 of the nose's shift, "the back hair does not turn
        with the front"). The crown turns as a closed round shell, as the
        knit hat does; from the temples down, beside the face the hair keeps
        up with the face's edge (no faster: faster, the hair hidden under the
        far cheek shows dark) and stretches to its outline, which goes
        BACK_OUT of the nose's shift (the near side widens). Toward the chin
        it hands back to the back rule. ol: the layer's own outline."""
        v = np.asarray(v, float)
        dx, y = v[:, 0]-self.cx, v[:, 1]
        hold = self._hold(y)
        ys = np.clip(y, self.face.y0, self.mouth_y)      # below the mouth: the head's side line
        Rs = self.face.half(dx, ys)
        wv = 1-smooth((y-self.mouth_y)/(self.chin_y+BACK_LOW*self.W-self.mouth_y))
        inside = (y > self.mouth_y) & (np.abs(dx) < Rs)
        w = wv*np.where(inside, smooth(1-(Rs-np.abs(dx))/(BACK_INNER*self.W)), 1.)
        # the shell, rounder than the scalp up there (without it the crown
        # barely turns: .32 of the nose's shift); deeper than BACK_BALL, the
        # bangs' top that rides this hair (PartRig._seam) uncovers the hairline
        old, self.hat_ball = self.hat_ball, BACK_BALL
        try:
            sh = self.closed(v, phi, psi, ol, BACK_OFF, twist=False)
        finally:
            self.hat_ball = old
        sh = v+(sh-v)*hold[:, None]
        sh = out+(sh-out)*w[:, None]
        band = out
        if phi:
            sd = np.where(dx >= 0, 1., -1.)
            edge = []
            for s in (-1., 1.):
                pts = np.c_[self.cx+s*self.face.half(np.full(len(ys), s), ys), ys]
                edge.append(self.face_map(pts, phi, psi, ears=False)[:, 0]-pts[:, 0])
            el, er = edge
            e = np.where(sd > 0, er, el)
            u = np.clip(dx/Rs, -1, 1)
            far = sd == np.sign(phi)
            bo = np.where(far, BACK_OUT[1], BACK_OUT[0])*self.nose_shift(phi, psi)*hold
            Ro = np.maximum(ol.half(dx, y), Rs+1.)
            t = np.clip((np.abs(dx)-Rs)/(Ro-Rs), 0, 1)
            # under the face from one edge's shift to the other's; past it a
            # straight stretch from the edge's shift to the outline's
            side = np.where(np.abs(dx) <= Rs, el+(er-el)*.5*(u+1), e+(bo-e)*t)*hold
            band = out.copy()
            bx = out[:, 0]-v[:, 0]
            band[:, 0] = v[:, 0]+bx+(side-bx)*w
        wc = (1-smooth((y-self.temple_y)/(self.eye_y-self.temple_y)))[:, None]
        return band+(sh-band)*wc

    def closed(self, v, phi, psi, ol, off, twist=True):
        """A closed shell with its own outline (hat): the outline stays on
        the projected silhouette, the surface flows across it. For Hat,
        centered continuous cross-sections (xm, rm) are used so tilted or
        asymmetric hats never have a depth discontinuity across x = cx."""
        v = np.asarray(v, float)
        dx, y = v[:, 0]-self.cx, v[:, 1]
        f, c = self.rows(np.clip(y, self.top_y, self.chin_y))
        if self._hat_sec is not None and ol is self.outlines.get('Hat'):
            y0, _, xm, rm = self._hat_sec
            yy = np.clip(y, 0, len(xm)-1)
            xmc = np.interp(yy, np.arange(len(xm)), xm)
            R = np.interp(yy, np.arange(len(rm)), rm)
            mx = xmc-self.cx
            lx = v[:, 0]-xmc
            d = np.minimum(R, f+off*self.W)
            if self.hat_ball:
                d = np.maximum(d, self.hat_ball*np.maximum(R, 1.))
            x_loc, z1_loc = turn_rows(lx, R, 0., d, phi, near_follow=0., d_sil=R, u0_near=self.u0_near)
            x = mx*np.cos(phi)+x_loc
            z1 = -mx*np.sin(phi)+z1_loc
            top_ref = y0
        else:
            R = ol.half(dx, y)
            d = np.minimum(R, f+off*self.W)
            if self.hat_ball:
                # a knit hat over the forehead is a round volume of its own above
                # the head: its surface flows across it as on a ball
                # (the whole hat alike, so its vertical ribs stay straight)
                d = np.maximum(d, self.hat_ball*np.maximum(R, 1.)*np.ones_like(y))
            # the surface is as deep as the head under it plus the knit; the
            # outline is the silhouette of a round shell, so it stays put
            x, z1 = turn_rows(dx, R, 0., d, phi, near_follow=0., d_sil=R, u0_near=self.u0_near)
            top_ref = ol.y0
        x, z1 = self._ax(x, z1, phi)
        if twist and self.hat_tip and phi:
            # a hat pulled down over the forehead: what rises above the head
            # slouches back, so its top turns the other way (Mao: tip -.17)
            s = smooth((self.top_y-y)/max(self.top_y-top_ref, 1.))
            x = x+self.hat_tip*self.nose_shift(phi, psi)*s
        if self.hat_hug and phi and ol is self.outlines.get('Hat'):
            # a cap's lower band lies on the head: across, it goes most of the
            # way as the hair in front of the face does (official Mao: the
            # brim beside the locks .16-.72 of the nose's shift, the locks
            # .31/.40; our shell gave .5-.8 there and pulled the locks into a
            # bow); up the cap, over HAT_HUG_SPAN x W, its own shell takes over
            xi = np.clip(np.round(v[:, 0]).astype(int), 0, len(self._hug_yb)-1)
            w = self.hat_hug*(1-smooth((self._hug_yb[xi]-y)/(HAT_HUG_SPAN*self.W)))
            x = x+(dx+self.front_hair(v, phi, psi)-x)*w
        return np.c_[x+self.cx, self._pitch(y, z1, psi)]

    def plane(self, v, phi, psi, depth):
        v = np.asarray(v, float)
        dx, y = v[:, 0]-self.cx, v[:, 1]
        z = depth*self.W
        x = dx*np.cos(phi)+z*np.sin(phi)
        z1 = -dx*np.sin(phi)+z*np.cos(phi)
        x, z1 = self._ax(x, z1, phi)
        return np.c_[x+self.cx, self._pitch(y, z1, psi)]

    def neck(self, v, phi, psi, ol, chin_dx):
        """The neck turns like a cylinder about its own axis: the outline
        stays, what is painted on it slides toward the chin, most at the top."""
        v = np.asarray(v, float)
        L, R = ol.half(-np.ones(len(v)), v[:, 1]), ol.half(np.ones(len(v)), v[:, 1])
        xn = self.cx+.5*(R-L)
        rn = np.maximum(.5*(R+L), 8.)
        u = np.clip((v[:, 0]-xn)/rn, -1, 1)
        th = np.arcsin(u)
        top = self.chin_y-10
        base = top+1.6*np.median(rn)
        w = 1-smooth((v[:, 1]-top)/(base-top))
        a = np.clip(np.arcsin(np.clip(self.twist*chin_dx/rn, -.95, .95)), -.75, .75)*w
        # the shift fades out flat at the outline, so the contour line there
        # keeps its width (1-s^2 would stretch it up to 4x on one side)
        th2 = th+a*(1-(2*th/np.pi)**2)**2
        out = v.copy()
        out[:, 0] = xn+rn*np.sin(th2)
        out[:, 0] += (v[:, 0]-xn)-np.clip(v[:, 0]-xn, -rn, rn)      # past the outline: unchanged offset
        return out


# Two turn strengths after the official samples: the face slides and keeps
# its width, the far eye and brow narrow only to about x.8, both ears stay.
# OA about 15 deg left / right, OB (default) about 25.
_OFFICIAL = dict(axis_back=.4, face_r=(.42, .65, .33), side_r=(.40, .31), ear_r=(.30, .16), bang_r=.88,
                 feat_r=dict(eye_near=.71, eye_far=.61, mouth=.70, brow_near=.81, brow_far=.70),
                 pitch_up_r=(1.03, 1., 1.33, 1.07, .67), pitch_down_r=(1.09, 1., 1.16, .84, .56))
LEVELS = {
    'OA': dict(_OFFICIAL, yaw=15., pitch=11., pitch_down=11.5, eye_w=(1.07, .86), brow_w=(1.07, .86),
               ear_near_max=1.12, ear_far_w=.85, iris_par=.15),
    'OB': dict(_OFFICIAL, yaw=25., pitch=17., pitch_down=14., eye_w=(1.12, .76), brow_w=(1.09, .78), clamp=0.,
               ear_near_max=1.15, ear_far_w=.85, iris_par=.25),
}


DEFAULT_LEVEL = 'OB'     # character.json "turn": {"level": ...}


HAIR_KINDS = ('back', 'side', 'bang', 'sideback', 'underhat')
CONTACT = 1.4        # back hair hands over from the hat's motion to its own over this x W
CONTACT_FRONT = .45  # front hair (bangs/side) stays locked right by the brim without drooping flaps denting the head ellipse
HAT_RIM_OUT = .15    # x W outside the hat edge over which _hat_on_hair fades out (keeps empty padding from folding)
HAT_TIP = -.45    # a tall hat pulled over the forehead: its top's extra shift, x the nose's
HAT_BALL = .6     # tall slouch hat's part above the head: a ball this deep, x its half-width
HAT_BALL_FLAT = .35  # flat/tilted beret sitting on the forehead: gentler dome depth, zero pitch fold
HAT_DEEP = .06    # over the forehead: lower edge this far below the crown, x crown-to-eyes
HAT_TALL = .45    # tall-crown threshold above top_y (x crown-to-eyes): knit beanie .64 vs flat beret .31-.39
HAIR_ELL_K = .92  # elliptical horizon factor in front_hair: smooth convex sides without u=1 singularity
HAIR_DOME_MIN, HAIR_DOME_MAX = 1.15, 1.40  # x face half-width for measured front-hair dome
HAT_HUG = .75       # a cap's lower band: this share of the way to the front hair's motion across ...
HAT_HUG_SPAN = 1.   # ... handing over to the shell over this x W above its lowest row ...
HAT_HUG_SMOOTH = .3  # ... a line smoothed over this x W (its sides drop below the brim's arc)
FRONT_ONE_FIELD = True  # with HAT_HUG: bangs and side locks fitted as one field
BAND_THIN = .1    # a headband: where it lies on the hair it is thinner than this x W (half) ...
BAND_SHARE = .15  # ... over at least this share of it (the bands .27-.34, the caps 0)
BOW_GIVE = .7     # a band's bow takes this much of the hair's stretch under it (all of it: x1.23 near side)
BOW_BACK = .3     # x W: hair behind a band's bow goes with the bow this close to it
ROOT_SPAN = .35   # x W: a hairline's roots go with the forehead, handing over to the hair's own motion over this
CLIP_RING = 15.   # px around a clip over which the hair hands over to it
RIBBON_BLEND = 40.   # px below the cut over which Hat_Ribbon hands over from the hat's turn to its knot's
HAIR_FIELD = True  # each hair layer's turn as one smooth field (hairwarp.Field)
HAIR_SWAY = True   # the swing bends the whole lock from its root (official sway)
HAT_BAND = True    # a headband pulls no hair to its nearest point; it goes with the hair under it
CROWN = .45        # no cap: the crown's share of the front hair's shift, rising to all of it at the temples
SEAM_SPAN = .6     # x W: no hat or band: down from where the bangs meet the back hair, they hand over from the back hair's motion to their own
CROWN_OPEN = True  # no hat or band over the crown: the back hair turns with the head (Head3D.open_crown)
BACK_BALL = .45    # its crown a round shell at least this deep, x its half-width (knit hat .6)
BACK_OFF = .12     # x W: the shell's depth over the head's (the hat's)
BACK_OUT = (.15, .3)  # its outline beside the face goes this share of the nose's shift (near, far)
BACK_LOW = .35     # x W: below the mouth row it hands back to the back rule by chin + this
BACK_INNER = .45   # x W: below the mouth, hair this far inside the head's side line is behind the jaw
GLASS_BRIDGE = .85     # the glasses' bridge, x the nose's shift (Natori .88-.98)
GLASS_DEPTH = 1.6      # the frame narrows as a plane would, turned by asin(shift / (this x W))
GLASS_PERSP = .075     # its far end that much smaller, near end bigger, x shift / W
GLASS_HIDE = .35       # the far temple is gone behind the head at shift / W past this
GLASS_EAR = .5         # the near temple's bit over the ear is folded into its root at this


def _clips(char, name):
    """Clips and pins on a hair layer (fills.accessory_mask): per clip
    points spread over it and the distance of every pixel from it."""
    from . import fills
    path = char.part(name)
    if not path.exists():
        return []                     # made by the build, not drawn
    bgra = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgra is None or bgra.shape[2] < 4:
        return []
    mask = fills.accessory_mask(bgra)
    if mask is None:
        return []
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((17, 17), np.uint8)))
    out = []
    for i in range(1, n):
        m = (lab == i) & (mask > 0)
        if m.sum() < 150:
            continue
        ys, xs = np.nonzero(m)
        dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        pick = np.linspace(0, len(xs)-1, min(len(xs), 80)).astype(int)
        out.append((np.c_[xs[pick], ys[pick]].astype(float), dist))
    return out


# layer name -> part kind (See-through names and the hand-made ones of 初版)
def kind_of(L):
    n = L.name
    if L.role in ('eye_white', 'eye_lash', 'eye_crease', 'iris', 'eye_lower', 'eye_closed',
                  'eye_smile', 'eye_mask'):
        return 'eye'
    if L.role == 'brow':
        return 'brow'
    if L.role in ('nose', 'nose_turn'):
        return 'nose'
    if L.role == 'mouth':
        return 'mouth'
    if L.role == 'neck':
        return 'neck'
    if n == 'Face_Skin':
        return 'face'
    if n.startswith('Ear_'):
        return 'ear'
    if n.startswith('Hair_SideBack'):
        return 'sideback'
    if n.startswith('Hair_UnderHat'):
        return 'underhat'
    if n.startswith(('Hair_Back', 'Hair_Nape', 'Hair_Tail')):
        return 'back'
    if n.startswith('Hair_Bang') or n.startswith('Hair_Brow_Junction'):
        return 'bang'
    if n == 'Hat_Ribbon':
        return 'hat'       # cut off the hat's bow: turns with the hat, swings as its own lock
    if L.role == 'hair':
        return 'side'
    if n in ('Hat', 'Hat_Behind'):
        return 'hat'
    if n == 'Glasses':
        return 'glasses'
    if L.role == 'dangle':
        return 'dangle'
    return 'skin'          # other layers on the face (blush, flush, fills)


class PartRig(cheek.CheekRig):
    """The rig with every head part turned on its own (see the module doc)."""

    def __init__(self, char, names, meshes, gain=cheek.GAIN, iris_travel=(.4, .15), iris_squash=.15, **kw):
        super().__init__(char, names, meshes, gain)
        self.head3d = Head3D(char, **kw)
        # eyeball travel in eye half-widths (Hiyori: about .4 across); the
        # iris narrows a little toward the corners
        self.iris_t, self.iris_squash = iris_travel, iris_squash
        self.neck_ol = Outline(_alpha(char, self.char['neck']['layer']), self.head3d.cx, 4.)
        self.kinds = {nm: kind_of(L) for nm, L in self.layers.items()}
        self._mesh_v = {mm['name']: np.asarray(mm['vertices'], float) for mm in meshes}
        self._fields, self._hair_samples, self._raw = {}, {}, False
        do = {mm['name']: mm['draw_order'] for mm in meshes}
        self.ear_under = {nm: do.get(nm, 0) < do.get('Face_Skin', 0) for nm in self.layers if self.kinds[nm] == 'ear'}
        # each part its own deformer group in the moc
        for nm, L in self.layers.items():
            if L.group != 'head':
                continue
            k = self.kinds[nm]
            if k in ('back', 'bang', 'side', 'sideback', 'underhat'):
                L.warp = 'Hair_'+k
            elif k in ('hat', 'glasses'):
                L.warp = k.title()
            elif k == 'skin':
                L.warp = 'Face'
        # a hat pulled down over the forehead (its lower edge in the middle
        # well below the crown) AND rising tall above the crown slouches back
        # (knit beanie); a flat/tilted beret sits snugly on the dome without
        # backward crown shear
        if 'Hat' in self.layers:
            H = self.head3d
            a = _alpha(char, 'Hat') > .5
            c = int(round(H.cx))
            yb = [np.nonzero(a[:, x])[0].max() for x in range(c-20, c+21, 10) if a[:, x].any()]
            yt = [np.nonzero(a[:, x])[0].min() for x in range(c-20, c+21, 10) if a[:, x].any()]
            deep = (np.median(yb)-H.top_y)/(H.eye_y-H.top_y) if yb else -1.
            above = (H.top_y-np.median(yt))/(H.eye_y-H.top_y) if yt else 0.
            slouch = (deep > HAT_DEEP) and (above > HAT_TALL)
            H.hat_tip = self.char['head'].get('hat_tip', HAT_TIP if slouch else 0.)
            H.hat_ball = HAT_BALL if slouch else (HAT_BALL_FLAT if deep > HAT_DEEP else 0.)
            H._hat_sec = self._build_hat_sections(char, H)
        # measure front-hair dome half-width at temple..eye rows for elliptical front_hair()
        H = self.head3d
        a_front = None
        for nm in self.layers:
            if self.kinds[nm] in ('bang', 'side') and char.part(nm).exists():
                af = _alpha(char, nm)
                a_front = af if a_front is None else np.maximum(a_front, af)
        if a_front is not None:
            ye = int(round(H.eye_y))
            lo_r, hi_r = int(round(H.temple_y)), ye
            band = a_front[lo_r:hi_r+1] > .5
            if band.any():
                cols = np.where(band.any(0))[0]
                dL = np.clip(H.cx-cols[0], H.face.L[ye]*HAIR_DOME_MIN, H.face.L[ye]*HAIR_DOME_MAX)
                dR = np.clip(cols[-1]-H.cx, H.face.R[ye]*HAIR_DOME_MIN, H.face.R[ye]*HAIR_DOME_MAX)
                H._hair_dome = (float(dL), float(dR))
        # how far each pixel is from the hat (all of it, sides included)
        self._hat_dist = self._hat_in = None
        self._hat_band, self._hat_host = False, None
        if 'Hat' in self.layers:
            a = _alpha(char, 'Hat')
            if char.part('Hat_Behind').exists():
                a = np.maximum(a, _alpha(char, 'Hat_Behind'))
            off = (a <= .5).astype(np.uint8)
            self._hat_dist, lab = cv2.distanceTransformWithLabels(off, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(off == 0)
            pos = np.zeros((lab.max()+1, 2), np.float32)
            pos[lab[ys, xs]] = np.c_[xs, ys]
            self._hat_near = pos[lab]
            # how deep inside the hat each pixel is (its rim rests on the hair)
            self._hat_in = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
        self._order = do
        self.head3d.crown_open = CROWN_OPEN and 'Hat' not in self.layers
        if self._hat_in is not None:
            self._hat_band, self._hat_host = self._band(char)
            if not self._band_on() and HAT_HUG:
                H = self.head3d
                yb = H._brim(char).copy()
                ok = ~np.isnan(yb)
                idx = np.arange(len(yb))
                yb[~ok] = np.interp(idx[~ok], idx[ok], yb[ok])
                H._hug_yb = _smooth1d(yb, HAT_HUG_SMOOTH*H.W)
                H.hat_hug = HAT_HUG
        self._presence = {}
        # clips and pins on the front hair move whole (official samples: a
        # decoration on its own deformer), the hair around them follows
        self.clips = {nm: _clips(char, nm) for nm in self.layers if self.kinds[nm] in ('bang', 'side')}
        # how far each eye and brow reaches out from its centre at rest
        H = self.head3d
        for nm, L in self.layers.items():
            k = self.kinds[nm]
            if k not in ('eye', 'brow') or L.role in ('eye_closed', 'eye_smile', 'eye_mask') or L.copy_of:
                continue
            key = k+'_'+L.side
            cen = H.feat[key][0]
            a = _alpha(char, nm) > .3
            cols = np.where(a.any(0))[0]
            if not len(cols):
                continue
            s = 1. if cen > H.cx else -1.
            ext = float(max(s*(cols[-1]-cen), s*(cols[0]-cen)))
            H.extent[key] = max(H.extent.get(key, 0.), ext)
            H.extent_in[key] = max(H.extent_in.get(key, 0.), float(min(s*(cols[-1]-cen), s*(cols[0]-cen))*-1))

    def _own(self, L, vertices, p, visible):
        v, op = super()._own(L, vertices, p, visible)
        if L.role == 'iris':
            e = self.char['eyes']
            hw = e['half_width']
            tx0, ty0 = e['iris_travel']
            bx, by = p.get('ParamEyeBallX', 0), p.get('ParamEyeBallY', 0)
            v[:, 0] += (self.iris_t[0]*hw-tx0)*bx
            v[:, 1] += (self.iris_t[1]*hw-ty0)*by
            c = self.head3d.feat['eye_'+L.side][0]+self.iris_t[0]*hw*bx
            v[:, 0] = c+(v[:, 0]-c)*(1-self.iris_squash*abs(bx))
        return v, op

    def apply(self, name, vertices, p, visible=True):
        # hair on its own vertices, not through the shared lattice: each
        # See-through hair layer is a whole piece, and the parts now bend
        # more finely than the 32 px lattice
        L = self.layers[name]
        if L.role == 'hair' and not L.copy_of:
            return self._apply(L, np.asarray(vertices, float), {**self.default, **p}, visible)
        pts, op = super().apply(name, vertices, p, visible)
        if name.startswith('Face_Shade_'):
            # the shadow on the cheek turned away from the viewer
            x = p.get('ParamAngleX', 0.)/30
            op *= float(np.clip(x if L.side == 'R' else -x, 0, 1))
        return pts, op

    def _turn(self, L, v, yaw, pitch):
        if yaw == 0 and pitch == 0:
            return v.copy()
        if L.name == 'Hat_Ribbon' and not getattr(self, '_ribbon_inner', False):
            # a ribbon hanging off the hat: at the cut it goes as the hat does
            # (no seam at the knot); below, it moves whole with the knot. Turned
            # as the hat all the way down, the tails (outside the hat's outline)
            # were squeezed to a sliver on the far side
            knot = self._ribbon_knot()
            self._ribbon_inner = True
            try:
                both = self._turn(L, np.vstack([v, knot]), yaw, pitch)
            finally:
                self._ribbon_inner = False
            out, knot_out = both[:-1], both[-1]
            t = smooth((v[:, 1]-knot[0, 1])/RIBBON_BLEND)[:, None]
            return out+(v+(knot_out-knot[0])-out)*t
        H = self.head3d
        phi, psi = H.angles(yaw, pitch)
        k = self.kinds[L.name]
        if HAIR_FIELD and k in HAIR_KINDS and H.face_r and not self._raw and L.name in self._mesh_v:
            # the rules below give the targets; the layer bends as one
            # smooth field through them (official: a warp per lock)
            f = self._hair_field(L, yaw, pitch)
            out = f(v)
            if k in ('bang', 'side'):
                out = self._clip_hold(L, v, out, f)
            return out
        if k == 'neck':
            chin = np.array([[H.cx, H.chin_y-6]])
            dx = H.face_map(chin, phi, 0.)[0, 0]-chin[0, 0]
            return H.neck(v, phi, psi, self.neck_ol, dx)
        if k in ('eye', 'brow'):
            out = H.feature(v, k+'_'+L.side, phi, psi)
            if L.role == 'iris' and phi:
                # the eyeball sits in front of the eye corners, so the iris
                # moves further than the lids toward the turn
                out[:, 0] += np.sin(phi)/np.sin(H.yaw)*H.iris_par*self.char['eyes']['half_width']
            return out
        if k in ('nose', 'mouth'):
            return H.feature(v, k, phi, psi)
        if k in ('face', 'skin'):
            return H.face_map(v, phi, psi, ears=(k == 'face'))
        if k == 'ear':
            # an ear under the face stays on the turning solid, behind the
            # sliding outline (official samples: ear .30/.16 of the nose's
            # shift, outline .42/.33), so the cheek covers the far one
            if H.ear_r and H.face_r and phi:
                # the near ear's root stays on the outline (its widening
                # outward brings its middle to about .30); left behind, the
                # skin at its root would show past the cheek's contour
                out = H.face_map(v, phi, psi, ears=True)
                far = (np.sign(v[:, 0]-H.cx) == np.sign(phi))
                # only an ear under the face may fall behind its outline (the
                # cheek covers it); one drawn over the face stays on it
                lag = H.ear_r[1]-H.face_r[2] if self.ear_under.get(L.name, True) else 0.
                d_r = np.where(far, lag, 0.)
                out[:, 0] += d_r*H.nose_shift(phi, psi)
                return out
            old, H._corr = H._corr, False
            try:
                return H.face_map(v, phi, psi, ears=True)
            finally:
                H._corr = old
        if k in ('bang', 'side'):
            front = lambda pts: self._seam(L, pts, self._front(L, k, pts, phi, psi), yaw, pitch)
            out = front(v)
            for c, dist in ([] if self._raw else self.clips.get(L.name, [])):
                # the clip goes as the hair under it does on the whole
                # (narrower where that hair is narrower) but stays straight:
                # the affine map nearest the hair's motion over the clip
                Q = front(c)
                A = np.linalg.lstsq(np.c_[c, np.ones(len(c))], Q, rcond=None)[0]
                xi = np.clip(np.round(v[:, 0]).astype(int), 0, dist.shape[1]-1)
                yi = np.clip(np.round(v[:, 1]).astype(int), 0, dist.shape[0]-1)
                w = (1-smooth(dist[yi, xi]/CLIP_RING))[:, None]
                out = out+(np.c_[v, np.ones(len(v))]@A-out)*w
        elif k == 'underhat':
            if H.face_r:
                # goes with the hair in front (it fills where the hat comes
                # off that hair), held inside the hat's moved outline
                out = H.hair_front(v, phi, psi, H.off['bang'], H.hair_slope)
                if H.bang_r and phi:
                    out[:, 0] = v[:, 0]+H.front_hair(v, phi, psi)
                # (points inside the hat's outline on their side of its row;
                # each keeps m px, or what it had, from that edge as moved)
                ol = H.outline(self.char, 'Hat', 10.)
                dx = v[:, 0]-H.cx
                sd = np.where(dx >= 0, 1., -1.)
                half = ol.half(dx, v[:, 1])
                ins = np.abs(dx) < half
                e = np.c_[H.cx+sd*half, v[:, 1]]
                em = H.closed(e, phi, psi, ol, H.off['hat'])[:, 0]
                b = em-sd*np.minimum(half-np.abs(dx), 10.)
                x = out[:, 0]
                out[:, 0] = np.where(ins & (sd*(x-b) > 0), b, x)
            else:
                out = H.back(v, phi, psi, H.back_slope)
        elif k == 'sideback':
            # the inner hair at the side of the head: barely forward of the
            # head's side, so it stays while the lock in front moves
            out = H.strands(v, phi, psi, 0., scale=.3, follow=False)
        elif k == 'back':
            out = H.back(v, phi, psi, H.back_slope)
            if H.crown_open and H.face_r and L.name.startswith('Hair_Back'):
                out = H.open_crown(v, out, phi, psi, H.outline(self.char, L.name, 6.))
        elif k == 'hat':
            out = H.closed(v, phi, psi, H.outline(self.char, 'Hat', 10.), H.off['hat'])
            if self._band_on() and not self._raw:
                # a headband lies on the hair: it goes as the hair under it
                # does; a bow on it moves nearly whole
                out = self._hair_field(self.layers[self._hat_host], yaw, pitch)(v)
                whole = self._bow_whole(v, yaw, pitch)
                if whole is not None:
                    xi = np.clip(np.round(v[:, 0]).astype(int), 0, self._bow.shape[1]-1)
                    yi = np.clip(np.round(v[:, 1]).astype(int), 0, self._bow.shape[0]-1)
                    out = out+(whole-out)*self._bow[yi, xi][:, None]
            elif HAIR_FIELD and H.face_r and self._hat_in is not None and not self._raw:
                out = self._hat_on_hair(v, out, yaw, pitch)
        elif k == 'glasses':
            # the front is a rigid plane; the temples run back to the ears
            out = H.plane(v, phi, psi, .95)
            ex = .5*abs(H.feat['eye_R'][0]-H.feat['eye_L'][0])+1.6*H.eye_w
            t = smooth((np.abs(v[:, 0]-H.cx)-ex)/(.35*H.W))[:, None]
            out = out+(H.face_map(v, phi, psi)-out)*t
            if H.face_r and phi:
                out = self._glasses(L, v, yaw, pitch, phi, psi)
        elif k == 'dangle':
            d = self.char['dangles'][L.name]
            piv = np.array([d['pivot']], float)
            return v+(H.face_map(piv, phi, psi)-piv)
        else:
            out = H.face_map(v, phi, psi)
        if CONTACT and k in HAIR_KINDS and k not in ('bang', 'side') and H.face_r and self._hat_dist is not None \
                and not self._band_on():
            out = self._hat_contact(v, out, phi, psi)
        if self._band_on() and k in HAIR_KINDS and k not in ('bang', 'side'):
            # the hair behind a band's bow (its top shows round the bow) goes with it
            whole = self._bow_whole(v, yaw, pitch)
            if whole is not None:
                xi = np.clip(np.round(v[:, 0]).astype(int), 0, self._bow_dist.shape[1]-1)
                yi = np.clip(np.round(v[:, 1]).astype(int), 0, self._bow_dist.shape[0]-1)
                w = 1-smooth(self._bow_dist[yi, xi]/(BOW_BACK*H.W))
                out = out+(whole-out)*w[:, None]
        if L.role == 'hair' and L.neck_hold != 'none':
            out = self._neck_hold(L, v, out)
        return out

    def _ribbon_knot(self):
        """Where Hat_Ribbon hangs from: the middle of its top rows (its lock's root)."""
        if not hasattr(self, '_knot'):
            a = _alpha(self.char, 'Hat_Ribbon') > .5
            y0 = int(self.locks['Hat_Ribbon']['root'][0])
            ys, xs = np.nonzero(a[y0:y0+8])
            self._knot = np.array([[float(xs.mean()), float(y0)]])
        return self._knot

    def _hair_field(self, L, yaw, pitch):
        # under a cap whose band goes with the head, bangs and side locks are
        # one field: their rules agree point for point, but fitted layer by
        # layer the bangs' edge fell short of the lock beside it and the face
        # showed between them
        group = [L.name]
        if FRONT_ONE_FIELD and self.head3d.hat_hug and self.kinds[L.name] in ('bang', 'side'):
            group = [nm for nm in self.layers if self.kinds[nm] in ('bang', 'side') and nm in self._mesh_v]
        key = ('+'.join(group), round(float(yaw), 6), round(float(pitch), 6))
        f = self._fields.get(key)
        if f is None:
            Ps, Ds, ws = [], [], []
            for nm in group:
                if nm not in self._hair_samples:
                    self._hair_samples[nm] = hairwarp.samples(_alpha(self.char, nm), self._mesh_v[nm])
                P, w = self._hair_samples[nm]
                if self._hat_dist is not None and not self._band_on():
                    # where hair meets the hat it must stay on it: those samples
                    # weigh more, and the field bends further down the lock
                    dist = self._hat_dist
                    xi = np.clip(np.round(P[:, 0]).astype(int), 0, dist.shape[1]-1)
                    yi = np.clip(np.round(P[:, 1]).astype(int), 0, dist.shape[0]-1)
                    w = w*(1+hairwarp.CONTACT_W*(1-smooth(dist[yi, xi]/(hairwarp.CONTACT_SPAN*self.head3d.W))))
                self._raw = True
                try:
                    T = self._turn(self.layers[nm], P, yaw, pitch)
                finally:
                    self._raw = False
                Ps.append(P); Ds.append(T-P); ws.append(w)
            f = hairwarp.Field(np.concatenate(Ps), np.concatenate(Ds), np.concatenate(ws), np.array(hairwarp.KNOT)*self.head3d.W)
            if len(self._fields) > 200:
                self._fields.pop(next(iter(self._fields)))
            self._fields[key] = f
        return f

    # swing -----------------------------------------------------------------
    def _pins(self, lock):
        """Per lock, how much of a sideways move each pixel takes, leaving out
        the root: (free, held at the face), blurred over PIN_BLUR x W so a
        lock leans across a seam or the face edge instead of tearing."""
        if not hasattr(self, '_pin_maps'):
            self._pin_maps = {}
        if lock not in self._pin_maps:
            h = self.char['hair']
            W = self.head3d.W
            masks = {nm: _alpha(self.char, nm) > 0 for nm in h['locks']}
            seamed = [n for n in masks if h['locks'][n].get('seam', True)]
            seam = np.ones(masks[lock].shape, np.float32)
            if lock in seamed and len(seamed) > 1:
                others = np.logical_or.reduce([masks[n] for n in seamed if n != lock])
                d = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 5)
                s0, s1 = h['seam']
                seam = smooth((d-s0)/s1)
            pin = np.ones_like(seam)
            anchor = self.char.part(h['anchor_layer'])
            if anchor.exists() and h['locks'][lock].get('anchor', True):
                ad = cv2.distanceTransform((_alpha(self.char, h['anchor_layer']) == 0).astype(np.uint8), cv2.DIST_L2, 5)
                a0, a1 = h['anchor_pin']
                pin = smooth((ad-a0)/a1)
            self._pin_maps[lock] = (hairwarp.blur(seam, W), hairwarp.blur(seam*pin, W))
        return self._pin_maps[lock]

    def _lock_weight(self, lock, pts, dx):
        if not HAIR_SWAY:
            return super()._lock_weight(lock, pts, dx)
        from rigkit.context import sample
        h = self.char['hair']
        free, held = (sample(m, pts) for m in self._pins(lock))
        if not h.get('anchor_one_way'):
            return held
        off = dx*(pts[:, 0]-self.char['head']['face']['centre'][0]) > 0
        return np.where(off, held+(free-held)*h.get('anchor_keep', 0.), free)

    def _down(self, lock, y):
        """How far down the lock each point is, 0 at its root to 1 at its end."""
        y0, length = self.locks[lock]['root']
        return np.clip((y-y0)/length, 0, 1) if length > 0 else np.clip((y0-y)/-length, 0, 1)

    def _swing(self, L, vertices, v, p):
        if not HAIR_SWAY:
            return super()._swing(L, vertices, v, p)
        h = self.char['hair']
        lk = self.locks[L.lock]
        swing = p.get(lk['param'], 0)
        bend_cfg = h['bend']
        phase = (vertices[:, 0]-bend_cfg['centre_x'])/bend_cfg['width']
        bend = 1+bend_cfg['amount']*np.sin(phase*np.pi)
        t = self._down(L.lock, vertices[:, 1])**hairwarp.SWAY_POW
        dx = lk['swing']*swing*bend
        w = t*self._lock_weight(L.lock, vertices, dx)
        v[:, 0] += dx*w
        side_lift, sag = h['lift']
        # the end rises on its arc as it swings out (a pendulum as long as the lock)
        arc = (dx*w)**2/(2*max(abs(lk['root'][1]), 1.))
        v[:, 1] += (side_lift*phase*swing+sag*swing*swing)*w-arc
        free = self._pins(L.lock)[0 if h.get('anchor_one_way') else 1]
        from rigkit.context import sample
        v[:, 1] += lk['pitch']*p.get('ParamHairPitch', 0)*t*sample(free, vertices)
        return v

    def _segment(self, lock, v, value, k, joint):
        """The lower part of a lock bends on its own from the joint, more and
        more toward the end (u^2: no corner at the joint, no straight end)."""
        if not HAIR_SWAY:
            return super()._segment(lock, v, value, k, joint)
        h = self.char['hair']
        lk = self.locks[lock]
        y0, length = lk['root']
        j = y0+length*joint
        u = np.clip((v[:, 1]-j)/max(y0+length-j, 1.), 0, 1)
        amount = lk['bend'][0 if k == 'mid' else 1]
        phase = (v[:, 0]-h['bend']['centre_x'])/h['bend']['width']
        dx = amount*value*(1+h['bend']['amount']*np.sin(phase*np.pi))
        wt = self._lock_weight(lock, v, dx)*u*u
        out = v.copy()
        out[:, 0] += dx*wt
        out[:, 1] -= (dx*wt)**2/(2*max(y0+length-j, 1.))
        return out

    def _tip(self, lock, v, tip):
        if not HAIR_SWAY:
            return super()._tip(lock, v, tip)
        h = self.char['hair']
        t = h['tips']
        u = np.clip((v[:, 1]-t['from_y'])/t['span'], 0, 1)
        phase = (v[:, 0]-h['bend']['centre_x'])/h['bend']['width']
        dx = t['amount']*tip*(1+h['bend']['amount']*np.sin(phase*np.pi))
        wt = self._lock_weight(lock, v, dx)*u*u
        out = v.copy()
        out[:, 0] += dx*wt
        out[:, 1] -= (dx*wt)**2/(2*max(t['span'], 1.))
        return out

    def _band(self, char):
        """Is the hat a headband (a strip lying on the hair, maybe with a bow)
        rather than a cap over the head, and which hair layer it lies on.
        A cap holds the hair under and beside it; a band holds none: the hair
        keeps its own motion and the band goes with it. Told by how thin the
        hat is where it lies on the hair (head.hat_band overrides)."""
        H = self.head3d
        hat = _alpha(char, 'Hat') > .5
        hair = {nm: _alpha(char, nm) > .5 for nm, k in self.kinds.items() if k in HAIR_KINDS and k != 'underhat'}
        if not hair:
            return False, None
        on = np.logical_or.reduce(list(hair.values())) & hat
        r = max(int(round(.12*H.W)), 1)
        local = cv2.dilate(self._hat_in, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1)))
        share = (local[on] < BAND_THIN*H.W).mean() if on.any() else 0.
        band = bool(self.char['head'].get('hat_band', share > BAND_SHARE))
        # its thick part (a bow, wing tips and all: what is left when the
        # strip is opened away) moves nearly whole; the strip bends with the hair
        d = 2*int(round(1.5*BAND_THIN*H.W))+1
        core = cv2.morphologyEx(hat.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
        bow = np.clip(cv2.GaussianBlur(core.astype(np.float32), (0, 0), .04*H.W)*1.5, 0, 1)*hat
        # the mesh's padding past the drawing goes with the nearest drawn part
        nr = self._hat_near.astype(int)
        bow = np.where(hat, bow, bow[nr[..., 1], nr[..., 0]])
        self._bow = cv2.GaussianBlur(bow.astype(np.float32), (0, 0), .08*H.W)
        ys, xs = np.nonzero(self._bow[::6, ::6] > .5)
        self._bow_pts = np.c_[xs, ys].astype(float)*6
        self._bow_dist = cv2.distanceTransform((core == 0).astype(np.uint8), cv2.DIST_L2, 5)
        # the front-most layer under or along a good part of it (See-through
        # often leaves the hair under a band only in the back hair)
        near = cv2.dilate(hat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))) > 0
        over = {nm: (m & near).sum() for nm, m in hair.items()}
        host = max((nm for nm in over if over[nm] >= .3*max(over.values())), key=lambda nm: self._order.get(nm, 0))
        return band, host

    def _bow_whole(self, v, yaw, pitch):
        """Where a band's bow takes v: the host hair's field over the bow as
        one affine map, taking BOW_GIVE of its stretch."""
        if len(self._bow_pts) <= 3:
            return None
        key = ('bow', round(float(yaw), 6), round(float(pitch), 6))
        if key not in self._fields:
            B = self._bow_pts
            f = self._hair_field(self.layers[self._hat_host], yaw, pitch)
            A = np.linalg.lstsq(np.c_[B, np.ones(len(B))], f(B), rcond=None)[0]
            c = B.mean(0)
            self._fields[key] = (c, np.eye(2)+(A[:2]-np.eye(2))*BOW_GIVE, np.r_[c, 1.]@A)
        c, lin, t = self._fields[key]
        return (np.asarray(v, float)-c)@lin+t

    def _roots(self, L, v, out, phi, psi):
        """A hairline without bangs: the roots grow from the forehead and go
        with it (the face layer has a strip of hair painted along its top,
        which would show if the hair slid over it); up the head, over
        ROOT_SPAN x W, the hair's own motion takes over; down past the
        temples (locks hanging beside the cheeks) the rule fades out."""
        H = self.head3d
        if not hasattr(self, '_skin_dist'):
            self._skin_dist = {}
        if L.name not in self._skin_dist:
            skin = (_alpha(self.char, 'Face_Skin') > .5) & (_alpha(self.char, L.name) < .5)
            self._skin_dist[L.name] = cv2.distanceTransform((~skin).astype(np.uint8), cv2.DIST_L2, 5)
        d = self._skin_dist[L.name]
        xi = np.clip(np.round(v[:, 0]).astype(int), 0, d.shape[1]-1)
        yi = np.clip(np.round(v[:, 1]).astype(int), 0, d.shape[0]-1)
        w = (1-smooth(d[yi, xi]/(ROOT_SPAN*H.W)))*(1-smooth((v[:, 1]-H.temple_y)/(H.eye_y-H.temple_y)))
        return out+(H.face_map(v, phi, psi, ears=False)-out)*w[:, None]

    def _band_on(self):
        return HAIR_FIELD and HAT_BAND and self._hat_band and self.head3d.face_r

    def _seam(self, L, v, out, yaw, pitch):
        """No hat or band holds the front hair at the crown: where its top
        edge lies on the back hair it goes as the back hair does there (the
        crown is near the turning axis), handing over to its own motion over
        SEAM_SPAN x W down the hair. Otherwise the front hair slides over the
        back hair as one sheet (corn at full turn: the bangs' top 53-58 px,
        the back hair under it 17-22). Bangs only: a side lock's top lies
        under the bangs, and held there the lock is drawn across the cheek."""
        if self.kinds[L.name] != 'bang' or 'Hat' in self.layers or self._band_on() or not self.head3d.face_r:
            return out
        back = next((nm for nm in self.layers if self.kinds[nm] == 'back' and nm.startswith('Hair_Back')
                     and nm in self._mesh_v), None)
        if back is None:
            return out
        if not hasattr(self, '_tops'):
            self._tops = {}
        if L.name not in self._tops:
            a = _alpha(self.char, L.name) > .5
            self._tops[L.name] = np.where(a.any(0), np.argmax(a, 0), a.shape[0]).astype(float)
        top = self._tops[L.name]
        xi = np.clip(np.round(v[:, 0]).astype(int), 0, len(top)-1)
        w = smooth((v[:, 1]-top[xi])/(SEAM_SPAN*self.head3d.W))
        raw = self._raw
        try:
            b = self._hair_field(self.layers[back], yaw, pitch)(v)
        finally:
            self._raw = raw
        return b+(out-b)*w[:, None]

    @staticmethod
    def _build_hat_sections(char, H, sigma=14.):
        """Centered smooth cross-sections (y0, y1, xm, rm) of the hat layer
        (including Hat_Behind). Filters out isolated thin tips (<25% max span,
        e.g. a single leaf above a beret) and keeps the dome centre steady on
        lower open-arch rows where only one hanging side rim remains."""
        a = _alpha(char, 'Hat')
        if char.part('Hat_Behind').exists():
            a = np.maximum(a, _alpha(char, 'Hat_Behind'))
        on = a > .5
        Hh, Ww = on.shape
        rows_all = np.where(on.any(1))[0]
        if not len(rows_all):
            return None
        xl_all = on[rows_all].argmax(1).astype(float)
        xr_all = (Ww-1-on[rows_all][:, ::-1].argmax(1)).astype(float)
        spans_all = xr_all-xl_all
        keep = spans_all >= .25*spans_all.max()
        if not keep.any():
            keep = np.ones(len(rows_all), bool)
        rows = rows_all[keep]; xl = xl_all[keep]; xr = xr_all[keep]; spans = spans_all[keep]
        imax = int(np.argmax(spans)); y_max = rows[imax]
        xm_raw = .5*(xl+xr)
        rm_raw = np.maximum(.5*(xr-xl), 4.)
        last_xm = xm_raw[imax]
        for i, r in enumerate(rows):
            if r <= y_max:
                continue
            left_gone = xl[i] > last_xm-.25*H.W
            right_gone = xr[i] < last_xm+.25*H.W
            if left_gone and not right_gone:
                xm_raw[i] = last_xm; rm_raw[i] = max(xr[i]-last_xm, 4.)
            elif right_gone and not left_gone:
                xm_raw[i] = last_xm; rm_raw[i] = max(last_xm-xl[i], 4.)
            else:
                last_xm = xm_raw[i]
        ys = np.arange(Hh)
        xm = _smooth1d(np.interp(ys, rows, xm_raw), sigma)
        rm = np.maximum(_smooth1d(np.interp(ys, rows, rm_raw), sigma), 4.)
        return int(rows[0]), int(rows[-1]), xm, rm

    def _hat_on_hair(self, v, out, yaw, pitch):
        """A hat's rim rests on the hair: within HAT_RIM x W of its edge,
        where hair lies under or beside it, it goes as the (smooth) hair
        that shows there does, so hat and hair keep together without the
        hair being pulled into a fold. Fades out past HAT_RIM_OUT x W outside
        the hat so transparent mesh padding over the face never folds."""
        H = self.head3d
        xi = np.clip(np.round(v[:, 0]).astype(int), 0, self._hat_in.shape[1]-1)
        yi = np.clip(np.round(v[:, 1]).astype(int), 0, self._hat_in.shape[0]-1)
        rim = (1-smooth(self._hat_in[yi, xi]/(hairwarp.HAT_RIM*H.W)))*(
            1-smooth(self._hat_dist[yi, xi]/(HAT_RIM_OUT*H.W)))
        if not (rim > 0).any():
            return out
        hair = sorted((nm for nm in self.layers if self.kinds[nm] in HAIR_KINDS and nm in self._mesh_v),
                      key=lambda nm: -self._order.get(nm, 0))
        num = np.zeros_like(v); cover = np.zeros(len(v))
        for nm in hair:                       # front to back: what shows there leads
            if nm not in self._presence:
                self._presence[nm] = hairwarp.blur(_alpha(self.char, nm), H.W, hairwarp.PRESENCE_BLUR)
            a = np.clip(self._presence[nm][yi, xi]*1.5, 0, 1)*(1-cover)
            if not (a > 1e-3).any():
                continue
            num += a[:, None]*(self._hair_field(self.layers[nm], yaw, pitch)(v)-v)
            cover += a
        w = rim*cover
        dh = num/np.maximum(cover, 1e-6)[:, None]
        return out+(v+dh-out)*w[:, None]

    def _clip_hold(self, L, v, out, f):
        """Clips stay straight: the affine map nearest the hair's motion over
        the clip; the hair around hands over to it within CLIP_RING."""
        for c, dist in self.clips.get(L.name, []):
            Q = f(c)
            A = np.linalg.lstsq(np.c_[c, np.ones(len(c))], Q, rcond=None)[0]
            xi = np.clip(np.round(v[:, 0]).astype(int), 0, dist.shape[1]-1)
            yi = np.clip(np.round(v[:, 1]).astype(int), 0, dist.shape[0]-1)
            w = (1-smooth(dist[yi, xi]/CLIP_RING))[:, None]
            out = out+(np.c_[v, np.ones(len(v))]@A-out)*w
        return out

    def _hat_contact(self, v, out, phi, psi, span=CONTACT):
        """Hair under and beside a hat goes as the hat does (both on the
        head, under one deformer in the hand-made rigs), handing over to its
        own motion over span x W from the hat (front and sides): hat and
        hair never part, and the change is spread wide enough not to bend.
        Outside the hat, the hat's motion is taken at its nearest point (the
        shell's own map is not meant for points off it)."""
        H = self.head3d
        dist, near = self._hat_dist, self._hat_near
        xi = np.clip(np.round(v[:, 0]).astype(int), 0, dist.shape[1]-1)
        yi = np.clip(np.round(v[:, 1]).astype(int), 0, dist.shape[0]-1)
        w = 1-smooth(dist[yi, xi]/(span*H.W))
        m = w > 0
        if not m.any():
            return out
        q = np.where((dist[yi, xi] > 0)[:, None], near[yi, xi], v)[m]
        dh = H.closed(q, phi, psi, H.outline(self.char, 'Hat', 10.), H.off['hat'])-q
        out = out.copy()
        out[m] += (v[m]+dh-out[m])*w[m, None]
        return out

    def _glasses(self, L, v, yaw, pitch, phi, psi):
        """The front of the glasses is one flat, rigid frame: it goes with
        the bridge, narrows as a turned plane does (the far end a little
        smaller, the near end a little bigger) and may come past the far
        cheek. The near temple runs straight from its hinge to the ear's
        root (what the drawing has over the ear folds into it as the turn
        grows); the far one goes behind the head."""
        H = self.head3d
        N = H.nose_shift(phi, psi)
        n = abs(N)/H.W
        dx = v[:, 0]-H.cx
        sd = np.where(dx >= 0, 1., -1.)
        far = sd == np.sign(phi)
        if not hasattr(self, '_gl_rim'):
            # the rims' outer edges: the outermost columns about as tall as
            # a rim's side (a temple drawn thick at its hinge is not); past
            # them only the temples
            g = _alpha(self.char, L.name) > .3
            cols = g.sum(0)
            tall, any_ = np.nonzero(cols > .6*cols.max())[0], np.nonzero(cols)[0]
            self._gl_rim = (H.cx-tall[0], tall[-1]-H.cx)
            self._gl_tip = (H.cx-any_[0], any_[-1]-H.cx)
        h = np.where(dx >= 0, self._gl_rim[1], self._gl_rim[0])
        tip = np.where(dx >= 0, self._gl_tip[1], self._gl_tip[0])
        hm = .5*sum(self._gl_rim)
        s = np.sqrt(max(1-(n/GLASS_DEPTH)**2, .5))
        p = GLASS_PERSP*n*np.sign(phi)
        xc = H.cx+GLASS_BRIDGE*N
        base = H.plane(v, phi, psi, .95)
        yc = H.plane(np.array([[H.cx, H.eye_y]]), phi, psi, .95)[0, 1]
        # a plane in perspective: x and y about its centre shrink together
        k = 1/(1+p*np.clip(dx, -h, h)/hm)
        x = xc+s*dx*k
        y = yc+(base[:, 1]-yc)*k
        # the temples, from the hinge to the drawing's tip on the ear
        a = np.abs(dx)
        tem = a > h
        if tem.any():
            hinge = xc+s*sd*h/(1+p*sd*h/hm)
            pts = np.c_[H.cx+sd*tip, v[:, 1]]
            d_ear = np.empty(len(v))
            for side, m in (('L', dx < 0), ('R', dx >= 0)):
                if not m.any():
                    continue
                nm = 'Ear_'+side
                if nm in self.layers:
                    d_ear[m] = self._turn(self.layers[nm], pts[m], yaw, pitch)[:, 0]-pts[m, 0]
                else:
                    d_ear[m] = H.face_map(pts[m], phi, psi)[:, 0]-pts[m, 0]
            span = np.maximum(sd*(pts[:, 0]+d_ear-hinge), 0.)
            span = span*np.clip(1-n/GLASS_HIDE, 0, 1)
            t = np.clip((a-h)/np.maximum(tip-h, 1.), 0, 1)
            x_far = hinge+sd*span*t
            # near side: straight to the ear's root (the face outline on that
            # row), where the temple goes into the head; the bit drawn over
            # the ear folds into the root as the turn grows
            ro = H.face.half(dx, np.clip(v[:, 1], H.face.y0, H.face.y1))
            edge = np.c_[H.cx+sd*ro, v[:, 1]]
            root = H.face_map(edge, phi, psi, ears=False)[:, 0]
            end = root+sd*np.maximum(tip-ro, 0.)*np.clip(1-n/GLASS_EAR, 0, 1)
            x_near = hinge+sd*np.maximum(sd*(end-hinge), 0.)*t
            y_face = H.face_map(v, phi, psi)[:, 1]
            x = np.where(tem, np.where(far, x_far, x_near), x)
            y = np.where(tem, y+(y_face-y)*t, y)
        return np.c_[x, y]

    def _front(self, L, k, v, phi, psi):
        """Bangs and side locks before their clips are held whole."""
        H = self.head3d
        if k == 'bang':
            out = H.hair_front(v, phi, psi, H.off['bang'], H.hair_slope)
        else:
            out = H.strands(v, phi, psi, H.off['side'])
        if H.bang_r and H.face_r and phi:
            out[:, 0] = v[:, 0]+H.front_hair(v, phi, psi)
        if self._band_on():
            # no cap holds this hair (a band lies on it): the crown is near
            # the turning axis, so up the head the hair turns less (a cap's
            # shell does this for capped heads; following the band's shell
            # instead folds the hair under a bow), and the hairline goes
            # with the forehead
            if k == 'side':
                c = CROWN+(1-CROWN)*smooth((v[:, 1]-H.top_y)/(H.temple_y-H.top_y))
                out = self._roots(L, v, v+(out-v)*c[:, None], phi, psi)
            return out
        if H.face_r and 'Hat' in self.layers:
            out = H.under_brim(self.char, v, out, phi, psi)
        if CONTACT_FRONT and H.face_r and self._hat_dist is not None:
            out = self._hat_contact(v, out, phi, psi, span=CONTACT_FRONT)
        return out

    def _neck_hold(self, L, v, out):
        """Strands beside the neck stay with the (fixed) neck (as the rig does)."""
        from rigkit.context import sample
        n = self.char['neck']
        dn = sample(self.ctx.neck_dist, v)
        h0, h1 = n['hair_hold']
        c0, c1 = n['hair_face_clear']
        w = np.clip(1-(dn-h0)/h1, 0, 1)
        w = w*w*(3-2*w)*np.clip((sample(self.ctx.face_dist, v)-c0)/c1, 0, 1)
        if L.neck_hold == 'behind_jaw':
            near = np.clip(1-(dn-h0)/h1, 0, 1)
            y0, band = n['behind_jaw_from']
            low = np.clip((v[:, 1]-y0)/band, 0, 1)
            w = np.maximum(w, near*near*(3-2*near)*low*low*(3-2*low))
        return out+(v-out)*w[:, None]
