"""Hair moves like the official samples' hair (12-04, round 7).

In the official rigs every lock hangs on its own 5x5 warp deformer: however
its motion is designed, it changes slowly across the lock, and a coarse mesh
(edges .15-.45 W) shows it as smooth bends. Ours was built from rules that
hand over within a short span (hair near the hat taken to the hat's nearest
point, pins at the face and at seams, segments starting at a joint), and the
32 px mesh showed each hand-over as a fold.

  Field     a smooth displacement field per layer: the rules' targets on a
            dense sample of the layer, fitted with a cubic B-spline whose
            knots are KNOT x W apart, with a bending penalty (a P-spline):
            whatever the rules ask, a lock bends over at least that span.
  swing     the official sway: the whole lock bends from its root, the
            shift growing as t^SWAY_POW down the lock (Mao: 0, .03, .17,
            .47, 1 at t = .1 .. .9), the tip rising on its arc; pins at the
            face and seams are blurred over PIN_BLUR x W, so a lock leans
            instead of tearing along them.
"""
import numpy as np
import cv2

KNOT = (.3, .4)        # x W between knots across / down a lock
BEND = .1             # bending penalty, per unit of the fit's own weight
SAMPLE = 5            # px between the samples the field is fitted to
SWAY_POW = 2.2
PIN_BLUR = .3
CONTACT_W = 30.     # samples on and right by a hat weigh this much more
CONTACT_SPAN = .15  # x W from the hat
HAT_RIM = .25       # x W in from a hat's edge: the rim that rests on the hair
PRESENCE_BLUR = .08


def _basis(s, n):
    """Cubic B-spline weights of positions s (in knot units) on n control
    points: (first index, 4 weights) per point."""
    s = np.clip(s, 0, n-3-1e-6)
    i = np.floor(s).astype(int)
    u = s-i
    b = np.stack([(1-u)**3, 3*u**3-6*u*u+4, -3*u**3+3*u*u+3*u+1, u**3], 1)/6
    return i, b


class Field:
    """A smooth 2-D displacement field fitted to samples."""

    def __init__(self, P, D, w, h, bend=BEND):
        P = np.asarray(P, float)
        self.h = np.asarray(h, float)
        lo, hi = P.min(0), P.max(0)
        self.o = lo-self.h
        self.n = np.ceil((hi-self.o)/self.h).astype(int)+3
        A = self._design(P)
        nx, ny = self.n
        # second differences of the control grid along x and y
        def d2(n):
            m = np.zeros((max(n-2, 0), n))
            for k in range(n-2):
                m[k, k:k+3] = (1, -2, 1)
            return m
        Dx = np.kron(np.eye(ny), d2(nx))
        Dy = np.kron(d2(ny), np.eye(nx))
        R = Dx.T@Dx+Dy.T@Dy
        Aw = A*w[:, None]
        M = A.T@Aw
        lam = bend*w.sum()/max(len(M), 1)
        M = M+lam*R+1e-8*np.eye(len(M))*max(w.sum(), 1)
        self.c = np.linalg.solve(M, Aw.T@D)

    def _design(self, P):
        nx, ny = self.n
        ix, bx = _basis((P[:, 0]-self.o[0])/self.h[0], nx)
        iy, by = _basis((P[:, 1]-self.o[1])/self.h[1], ny)
        A = np.zeros((len(P), nx*ny))
        rows = np.arange(len(P))
        for a in range(4):
            for b in range(4):
                np.add.at(A, (rows, (iy+b)*nx+ix+a), by[:, b]*bx[:, a])
        return A

    def __call__(self, v):
        v = np.asarray(v, float)
        return v+self._design(v)@self.c


def samples(alpha, verts, step=SAMPLE):
    """Points a layer's field is fitted to, with their weights: the drawn
    pixels on a grid (by opacity) and the mesh's vertices (a little, so the
    field stays tame over the padding)."""
    ys, xs = np.mgrid[0:alpha.shape[0]:step, 0:alpha.shape[1]:step]
    a = alpha[ys, xs]
    m = a > .02
    P = np.c_[xs[m], ys[m]].astype(float)
    w = np.clip(a[m], .1, 1.)
    V = np.asarray(verts, float)
    return np.r_[P, V], np.r_[w, np.full(len(V), .05)]


def blur(a, W, k=PIN_BLUR):
    s = max(k*W, 1.)
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
