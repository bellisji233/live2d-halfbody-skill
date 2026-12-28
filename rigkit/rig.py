"""The rig: parameter table, which parameters move each layer, and where every
vertex goes for any parameter values.

apply(name, vertices, p) is the single source of truth. The MOC writer
samples it at key values and stores the result as a deformer tree; the
preview and the checks call it directly.

Order inside apply, per layer:
  hair tip bend -> mouth corners -> own motion (lids, brows, mouth shapes,
  hair swing) -> head (tilt about the neck; the turn is parts.PartRig's) -> breath scale
  and body tilt about the waist.
Hair is evaluated on a lattice and interpolated, so pieces cut from one
lock move alike along every cut.
"""
from __future__ import annotations
import itertools
import numpy as np

from .config import Character
from .context import Context, sample, smooth

HEAD = ['ParamAngleX', 'ParamAngleY', 'ParamAngleZ']
COMMON = ['ParamBodyAngleZ', 'ParamBreath']
EYE_OPEN_KEYS = [0., .08, .25, .5, .75, 1.]
MOUTH_OPEN_KEYS = [0., .04, .15, .4, 1.]


def mouth_open_keys(start=0.):
    """MOUTH_OPEN_KEYS starting at start instead of 0 (the mouth stays closed below it)."""
    return MOUTH_OPEN_KEYS if not start else [0.]+[round(start+k*(1-start), 4) for k in MOUTH_OPEN_KEYS]
LEGACY_POSE_KEYS = [0., .49, .5, 1.49, 1.5, 2.49, 2.5, 3.]
SWITCH_KEYS = [0., .49, .5, 1.]   # two keys around .5: no crossfade between poses
SIGNED = [-1., 0., 1.]
# mouth width change at form +1 (wide) and -1 (narrow), (closed, fully open):
# official samples, open: Hiyori x1.42 / x.71, Haru x1.37 / x.65; closed less
MOUTH_WIDTH = ((.12, .35), (.12, .3))
MOUTH_CORE = .7    # x the layer's half width: the part that stretches
MOUTH_EVEN = .5    # share of the widening spread evenly over the mouth
MOUTH_CLOSED_FADE = .15  # share of the opening by which the open mouth has come in and the drawn closed
                         # one gone (a key of MOUTH_OPEN_KEYS, the closed one going from the key
                         # before): a webcam reads a closed mouth as a little open
# u, o: past form -MOUTH_ROUND_FROM the narrowed open mouth also rounds, in
# the same mesh (rule 147): the top lip arches, the corners come to half
# height. Fully round at form -1 and an opening of MOUTH_ROUND_BY; a barely
# open round mouth keeps MOUTH_ROUND_HEIGHT of the drawn mouth's height (a
# small round u, not a slit); width:height MOUTH_ROUND_ASPECT, barely to
# fully open, at most MOUTH_ROUND_WIDTH of the drawn width (narrowed as
# plainly, a mouth drawn round stood tall and thin); outline a superellipse
MOUTH_FORM_KEYS = [-1., -.5, 0., 1.]
MOUTH_ROUND_FROM = .25
MOUTH_ROUND_BY = .1
MOUTH_ROUND_HEIGHT = .35
MOUTH_ROUND_ASPECT = (1.3, 1.)
MOUTH_ROUND_WIDTH = .8
MOUTH_ROUND_N = 2.2
# a brow under the front hair shows through it at this share of its opacity
# (brows.through_bangs; 0: hidden as before)
THROUGH_BANGS = .4


def _rotate(v, deg, pivot):
    a = -np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return (v-pivot)@np.array([[c, s], [-s, c]])+pivot


def neck_overlap(v, p, head, spec):
    """Extend the hidden upper neck towards the ears. Keep the collar in body space.

    Intervals use rest-art pixels, not the current deformed bounding box.
    Apply instead of the chin-driven cylindrical turn, before body motion.
    """
    def vector(key, length):
        a = np.asarray(spec.get(key), dtype=float)
        if a.shape != (length,) or not np.isfinite(a).all():
            raise ValueError(f'neck.overlap.{key}: expected {length} finite values')
        return a

    def interval(key):
        a, b = vector(key, 2)
        if b <= a:
            raise ValueError(f'neck.overlap.{key}: expected an increasing interval')
        return a, b

    if not isinstance(spec, dict):
        raise ValueError('neck.overlap must be an object')
    left, right = interval('span_x')
    top, base = interval('band_y')
    start, stop = interval('tilt_y')
    lift = vector('lift', 4)
    near, far = vector('shift', 2)
    if min(lift) < 0 or not 0 <= near <= far:
        raise ValueError('neck.overlap: lift must be nonnegative and 0 <= near <= far')
    yaw, pitch, roll = np.clip([p.get(k, 0.) / 30 for k in HEAD], -1., 1.)
    x, y = np.asarray(v, float).T
    rise = (lift[1] if yaw > 0 else lift[0])*abs(yaw) + lift[2]*max(pitch, 0.) + lift[3]*abs(roll)
    t = np.clip((base-y)/(base-top), 0., 1.)
    weight = t*t*(2.-t)
    side = np.clip((x-left)/(right-left), 0., 1.)
    dx = yaw*weight*(near+(far-near)*(side if yaw > 0 else 1.-side))
    local = np.column_stack([x+dx, y-rise*weight])
    if not roll:
        return local
    tilted = _rotate(local, roll*head['tilt_deg'], np.asarray(head['pivot'], float))
    follow = 1.-smooth((y-start)/(stop-start))
    return local + follow[:, None]*(tilted-local)


class Rig:
    def __init__(self, char: Character, names):
        self.char = char
        self.layers = char.layers(names)
        self.ctx = Context(char)
        self.locks = char['hair']['locks']
        self.params = self._params()
        self.keys = {a: v for a, v, _ in self.params}
        self.default = {a: d for a, _, d in self.params}
        self.axes = {nm: self._axes(L) for nm, L in self.layers.items()}
        poses = char.get('poses', {})
        self.pose_layers = [nm for nm, _ in poses.get('layers', [])]
        self.pose_switch = dict(poses.get('layers', []))
        self.masks = {nm: ['Eye_Mask_'+L.side] for nm, L in self.layers.items()
                      if L.role in ('iris', 'eye_white') and 'Eye_Mask_'+L.side in self.layers}

    # ------------------------------------------------------------ parameters
    def _params(self):
        c = self.char
        P = [(a, [-30., 0., 30.], 0.) for a in HEAD]
        # with the drawn closed eye, keys at both ends of the swap: it is all but
        # instant, so no half-faded double lash shows while the eye is narrowed
        eye_keys = sorted(set(EYE_OPEN_KEYS)|{float(k) for k in c['eyes'].get('closed_swap', [])})
        P += [('ParamBodyAngleZ', [-10., 0., 10.], 0.), ('ParamBreath', [0., 1.], 0.),
              ('ParamEyeLOpen', eye_keys, 1.), ('ParamEyeROpen', eye_keys, 1.),
              ('ParamEyeSmile', [0., 1.], 0.), ('ParamEyeBallX', SIGNED, 0.), ('ParamEyeBallY', SIGNED, 0.),
              ('ParamBrowForm', SIGNED, 0.), ('ParamMouthOpenY', mouth_open_keys(c['mouth'].get('open_from', 0.)), 0.),
              ('ParamMouthVariant', sorted({0.}|{float(k) for k in c['mouth']['variants']}), 0.)]
        poses = c.get('poses', {})
        if poses.get('legacy_param'):
            P.append((poses['legacy_param'], LEGACY_POSE_KEYS, 0.))
        P += [(lk['param'], SIGNED, 0.) for lk in self.locks.values()]
        P.append(('ParamHairPitch', SIGNED, 0.))
        switch = dict(poses.get('layers', []))
        P += [(switch[nm], SWITCH_KEYS, 0.) for nm in poses.get('priority', [])]
        P += [('ParamBodyAngleX', [-10., 0., 10.], 0.), ('ParamBodyAngleY', [-10., 0., 10.], 0.)]
        P += [(lk['tip'], SIGNED, 0.) for lk in self.locks.values() if lk.get('tip')]
        P += [(lk['mid'], SIGNED, 0.) for lk in self.locks.values() if lk.get('mid')]
        P.append(('ParamMouthForm', MOUTH_FORM_KEYS if self.char['mouth'].get('round', True) else SIGNED, 0.))
        if c.get('cheek'):
            P.append((c['cheek']['param'], [0., 1.], 0.))
        P += [(d['param'], SIGNED, 0.) for d in c.get('dangles', {}).values()]
        return P

    def _axes(self, L):
        if L.copy_of:
            return self._axes(self.layers[L.copy_of])
        own = []
        if L.role.startswith(('eye', 'iris')):
            own = ['ParamEye'+L.side+'Open', 'ParamEyeSmile']
            if L.role == 'iris':
                own += ['ParamEyeBallX', 'ParamEyeBallY']
        elif L.role == 'brow':
            own = ['ParamBrowForm']
        elif L.role == 'mouth':
            own = ['ParamMouthOpenY', 'ParamMouthVariant', 'ParamMouthForm']
        elif L.role == 'hair' and L.lock:
            lk = self.locks[L.lock]
            own = [lk['param']]+[lk[k] for k in ('tip', 'mid') if lk.get(k)]+['ParamHairPitch']
        elif L.role == 'cheek':
            own = [self.char['cheek']['param']]
        elif L.role == 'dangle':
            own = [self.char['dangles'][L.name]['param']]
            if L.group == 'body':
                return own+COMMON
        if L.group in ('body', 'pose'):
            poses = self.char.get('poses', {})
            legacy = [poses['legacy_param']] if poses.get('legacy_param') else []
            switch = dict(poses.get('layers', []))
            return legacy+COMMON+[switch[nm] for nm in poses.get('priority', [])]
        return own+(HEAD if L.group in ('head', 'neck') else [])+COMMON

    def combos(self, axes):
        """Every key combination of axes (first axis fastest)."""
        return [dict(zip(axes, reversed(v))) for v in itertools.product(*[self.keys[a] for a in reversed(axes)])]

    @property
    def groups(self):
        return {nm: L.group for nm, L in self.layers.items()}

    @property
    def swing_loose(self):
        return {nm for nm, L in self.layers.items() if L.role == 'hair' and L.lock}

    # ---------------------------------------------------------------- motion
    def through_opacity(self):
        return float(self.char['brows'].get('through_bangs', THROUGH_BANGS))

    def apply(self, name, vertices, p, visible=True):
        L = self.layers[name]
        if L.copy_of:
            pts, op = self.apply(L.copy_of, vertices, p, visible)
            return pts, op*self.through_opacity()
        p = {**self.default, **p}
        if L.role == 'hair':
            moved, op = self._apply(L, self.ctx.lattice.points, p, visible)
            return self.ctx.lattice.interpolate(moved, vertices), op
        pts, op = self._apply(L, vertices, p, visible)
        if L.role in ('nose', 'nose_turn'):
            n = self.char['head']['nose_turn']
            x = p['ParamAngleX']/30*n['strength']
            if L.role == 'nose_turn':
                op = n['show']*max(0, x if L.side == 'R' else -x)
            else:
                op *= 1-n['fade']*abs(x)
        return pts, op

    def _apply(self, L, vertices, p, visible):
        v = np.asarray(vertices, float)
        lock = self.locks.get(L.lock) if L.lock else None
        if lock and lock.get('mid'):
            # three segments: the lower two thirds and the lowest third bend
            # on their own, each a beat after the one above
            for k, joint in (('tip', 2/3), ('mid', 1/3)):
                if p.get(lock[k], 0):
                    v = self._segment(L.lock, v, p[lock[k]], k, joint)
        elif lock and lock.get('tip') and p.get(lock['tip'], 0):
            v = self._tip(L.lock, v, p[lock['tip']])
        v, op = self._own(L, v, p, visible)
        if L.group in ('head', 'neck'):
            v = self._head(L, v, p)
        b = self.char['body']
        pivot = np.array(b['pivot'], float)
        v[:, 1] = pivot[1]+(v[:, 1]-pivot[1])*(1+b['breath']['scale']*p.get('ParamBreath', 0))
        v = _rotate(v, p.get('ParamBodyAngleZ', 0)*b['tilt_deg'], pivot)
        if L.role == 'cheek':
            # the flush is hidden at rest (op 0 there): the parameter alone shows it
            op = float(p.get(self.char['cheek']['param'], 0))
        return v, float(op)

    # own parameters ------------------------------------------------------
    def _own(self, L, vertices, p, visible):
        v = vertices.copy()
        op = 1. if visible else 0.
        if L.group in ('body', 'pose') and L.role != 'dangle':
            pose = int(np.clip(np.floor(self._pose(p)+.5), 0, len(self.pose_layers)))
            selected = self.pose_layers[pose-1] if pose else None
            # a pose's front piece (its hand above the hair) shows with it
            own = L.name[:-len('_Front')] if L.name.endswith('_Front') else L.name
            op = float(own == selected) if L.group == 'pose' else float(pose == 0)
        if L.role.startswith(('eye', 'iris')):
            v, op = self._eye(L, v, p)
        elif L.role == 'brow':
            v, op = self._brow(L, v, p)
        elif L.role == 'mouth':
            v, op = self._mouth(L, v, p, op)
        if L.role == 'hair' and L.lock:
            v = self._swing(L, vertices, v, p)
        elif L.role == 'dangle':
            d = self.char['dangles'][L.name]
            v = _rotate(v, d['deg']*p.get(d['param'], 0), np.array(d['pivot'], float))
        return v, op

    def _pose(self, p):
        """Arm pose: a switch at >= .5 wins, in priority order."""
        poses = self.char.get('poses', {})
        for nm in poses.get('priority', []):
            if p.get(self.pose_switch[nm], 0) >= .5:
                return self.pose_layers.index(nm)+1
        return p.get(poses.get('legacy_param'), 0) if poses.get('legacy_param') else 0

    def _eye(self, L, v, p):
        side = L.side
        ctx = self.ctx
        opening = p.get('ParamEye'+side+'Open', 1.)
        smile = p.get('ParamEyeSmile', 0.)
        x = v[:, 0]
        # eyes.closed_swap [lo, hi]: closing past hi, the drawn closed eye fades in
        # over the lash pressed down to it; below lo it shows alone (a lash
        # pressed flat frays: its strokes and pale fringe squeeze into jags)
        lo_hi = self.char['eyes'].get('closed_swap')
        keep = float(np.clip((opening-lo_hi[0])/(lo_hi[1]-lo_hi[0]), 0, 1)) if lo_hi else 1.
        if L.role == 'eye_lash':
            # the painted lash travels down to the closed line, keeping its ink
            xc, top, bot = ctx.lash_bands[side]
            st = np.interp(x, xc, top); sb = np.interp(x, xc, bot)
            _, _, closed = ctx.eye_contours(x, side)
            scale = np.minimum(1, 8/np.maximum(6, sb-st))
            target = closed+(v[:, 1]-sb)*scale
            v[:, 1] = v[:, 1]*opening+target*(1-opening)
            return v, (1-smile)*keep
        e = self.char['eyes']
        # the lower lid rises only once the eye is this far closed (1: all the way)
        low = min(1., opening/e.get('lower_from', 1.))
        if L.role == 'eye_mask':
            upper, lower, closed = ctx.eye_contours(x, side)
            nu = closed+(upper-closed)*opening
            nl = closed+1+(lower-closed-1)*low
            v[:, 1] = self._eyelid_warp(v[:, 1], upper, lower, nu, nl, side)
            return v, 0.
        if L.role == 'eye_white':
            return v, np.clip(opening/.08, 0, 1)*(1-smile)*keep        # gone once the drawn closed eye shows
        if L.role == 'eye_lower':
            upper, lower, closed = ctx.eye_contours(x, side)
            v[:, 1] += (closed-lower)*(1-low)
            return v, np.clip(opening/.5, 0, 1)*(1-smile)
        if L.role == 'eye_crease':
            centre = self.char['head']['features']['eye_'+side][0]
            fold = np.polyval(ctx.crease_curves[side], (x-centre)/e['half_width'])
            _, _, closed = ctx.eye_contours(x, side)
            v[:, 1] += (closed-12-fold)*(1-opening)
            # the fold fades as the lid comes down (by default only at the very end)
            lo, hi = e.get('crease_fade', [0., .08])
            return v, float(np.clip((opening-lo)/(hi-lo), 0, 1))*(1-smile)
        if L.role == 'iris':
            tx, ty = self.char['eyes']['iris_travel']
            v[:, 0] += tx*p.get('ParamEyeBallX', 0)
            v[:, 1] += ty*p.get('ParamEyeBallY', 0)
            return v, np.clip(opening/.08, 0, 1)*(1-smile)*keep
        if L.role == 'eye_closed':
            xc, top, bot = ctx.lash_bands[side]
            sb = np.interp(x, xc, bot)
            _, _, closed = ctx.eye_contours(x, side)
            v[:, 1] += (sb-closed)*opening
            return v, (1-smile)*(1-keep) if lo_hi else 0.
        if L.role == 'eye_smile':
            return v, smile
        raise ValueError(L.role)

    def _eyelid_warp(self, y, upper, lower, nu, nl, side):
        """Move the lid opening; the lash bands keep their thickness and the
        window around the eye stays put."""
        _, top, _, bottom = self.ctx.eye_window(side)
        out = y.copy()
        anchors = [np.full_like(y, top), upper-30, upper, lower, lower+5, np.full_like(y, bottom)]
        targets = [anchors[0], nu-30, nu, nl, nl+5, anchors[-1]]
        for a, b, c, d in zip(anchors, anchors[1:], targets, targets[1:]):
            mask = (y >= a) & (y <= b)
            out[mask] = (c+(y-a)*(d-c)/np.maximum(b-a, 1))[mask]
        return out

    def _brow(self, L, v, p):
        f = p.get('ParamBrowForm', 0)
        op = float(L.variant == 'Neutral')
        if op:
            # one painted brow bends from the tail toward the inner end
            b = self.char['brows']
            left = L.side == 'L'
            tail_x = b['tail_x'][L.side]
            t = np.clip((v[:, 0]-tail_x)/b['length'] if left else (tail_x-v[:, 0])/b['length'], 0, 1)
            tail = np.clip((t-.2)/.35, 0, 1); tail = tail*tail*(3-2*tail)
            if f < 0:
                v[:, 0] += (-f)*(22*t)*tail*(1 if left else -1)
                v[:, 1] += (-f)*(-3+43*t-4*t*t)*tail
            else:
                v[:, 1] += f*(12-43*t+3*np.sin(np.pi*t))*tail
        return v, op

    def _mouth(self, L, v, p, op):
        m = self.char['mouth']
        # below open_from the mouth stays closed: a webcam reads a closed mouth
        # as slightly open, and a barely open mouth reads as a crooked one
        start = m.get('open_from', 0.)
        o = max(0., p.get('ParamMouthOpenY', 0)-start)/(1-start)
        # mouth.open_max: fully open the mouth opens this share of the drawn
        # one; up to the opening's last key but one it opens as before (a
        # webcam reads ordinary talk as wide open half the time)
        knee = MOUTH_OPEN_KEYS[-2]
        if o > knee:
            o = knee+(o-knee)*(m.get('open_max', 1.)-knee)/(1-knee)
        variant = p.get('ParamMouthVariant', 0)
        selected = {int(k): s for k, s in m['variants'].items()}.get(int(round(variant)))
        tag = L.variant
        if selected:
            op = float(tag == selected)
        elif tag == 'Closed':
            # the open mouth (drawn above) comes in over the drawn closed one,
            # which stays whole until the opening shows, then goes: pressed to
            # a few px the open mouth alone reads as a dotted line
            op = 1-float(np.clip((o-.04)/(MOUTH_CLOSED_FADE-.04), 0, 1))
        else:
            op = min(o/MOUTH_CLOSED_FADE, 1) if tag == 'Open' else 0.
        form = p.get('ParamMouthForm', 0)
        rest = v.copy()
        v = self._mouth_shape(tag, v, o, form, selected)
        if (tag in ('Open', 'Closed') and not selected and form < -MOUTH_ROUND_FROM
                and m.get('round', True)):
            v = self._round(rest, v, o, form, tag == 'Closed')
        return v, op

    def _mouth_shape(self, tag, v, o, form, selected):
        """The mouth pressed toward the drawn closed line by the opening o,
        its corners up or down and narrowed or widened by the form."""
        m = self.char['mouth']
        if tag == 'Open' and not selected:
            # closes onto the drawn closed line along the face's own up-down,
            # the whole mouth pressed by one share (rule 73). Onto a level arc
            # along the screen's vertical, on a tilted face the barely open
            # mouth lay level and the half open one leaned more than the open
            top, bottom = m['open_band']
            u, w = self.ctx.mouth_frame(v)
            closed = self.ctx.closed_w(u)
            target = self.ctx.from_mouth_frame(u, closed+(w-closed)*o)
            wt = np.clip((m['open_half']-np.abs(v[:, 0]-m['open_centre']))/m['open_feather'], 0, 1)
            inside = (v[:, 1] > top) & (v[:, 1] < bottom)
            v[inside] += (target-v)[inside]*wt[inside, None]
        if form:
            # corners up or down after the open mouth is pressed toward the
            # closed line, so both get the same lift there (lifted first, the
            # pressing took it back off the open mouth: two corners showed)
            v = self._mouth_form(v, form)
        if form and not selected:
            # the form widens (i, e) or narrows (u, o) the mouth, more the wider
            # it is open: two parameters give the vowels, as in the official
            # samples. Along the face's left-right, every mouth layer alike (R
            # from each layer's own mesh put the drawn closed mouth's corners
            # and the open one's apart while both show). Widening, part of it
            # in the flat inside only: stretched evenly the side outlines
            # thicken and blur. Narrowing evenly: squeezed in the middle, the
            # top and bottom arcs come to a point
            wide, narrow = m['form'].get('width', MOUTH_WIDTH)
            closed_share, open_share = wide if form > 0 else narrow
            s = 1+form*(closed_share+(open_share-closed_share)*min(o, 1.))
            dx, w = self.ctx.mouth_frame(v)
            R = float(m['open_half'])
            u = np.abs(dx)/R
            even = MOUTH_EVEN if form > 0 else 1.
            widen = lambda x, s: x+np.sign(x)*(s-1)*R*(even*np.abs(x)/R+(1-even)*smooth(np.abs(x)/R/MOUTH_CORE))
            dx = widen(dx, s)
            if tag == 'Open' and form > 0:
                # never wider than the widest smile (the drawn closed mouth
                # at form +1), or than drawn if drawn wider (rule 149): the
                # open mouth widened past the smiling lips looked too big
                keys = self.ctx.mouth_profile[0]
                c0, c1 = self.ctx.closed_extent
                most = max(float(np.diff(widen(np.array([c0, c1]), 1+closed_share))[0]), float(keys[-1]-keys[0]))
                now = float(np.diff(widen(np.array([keys[0], keys[-1]]), s))[0])
                if now > most:
                    dx = dx*most/now
            v = self.ctx.from_mouth_frame(dx, w)
        return v

    def _round(self, rest, v, o, form, closed=False):
        """u, o: the narrowed open mouth v rounds (rule 147). Its drawn top
        and bottom edges go through the same pressing and narrowing; the
        rounded outline is laid over them, and each point moves with the
        edges by where it lies between them as drawn (rest). The drawn
        closed line (closed) narrows with it: going while the rounded mouth
        comes in, wider it showed past both its ends."""
        ctx = self.ctx
        keys, top0, bottom0 = ctx.mouth_profile
        centre0, half0 = (keys[0]+keys[-1])/2, (keys[-1]-keys[0])/2
        X = np.linspace(-1, 1, 41)
        ue = centre0+X*half0
        edges = ctx.from_mouth_frame(np.r_[ue, ue], np.r_[np.interp(ue, keys, top0), np.interp(ue, keys, bottom0)])
        eu, ew = ctx.mouth_frame(self._mouth_shape('Open', edges, o, form, None))
        across, top, bottom = (eu[:41]+eu[41:])/2, ew[:41], ew[41:]
        mid = (top+bottom)/2
        height = float(np.interp(centre0, keys, bottom0)-np.interp(centre0, keys, top0))
        k = smooth(o/MOUTH_ROUND_BY)
        b = max(o*height/2, MOUTH_ROUND_HEIGHT*height/2*k)
        lo, hi = MOUTH_ROUND_ASPECT
        half = (across[-1]-across[0])/2
        a = half+(min(b*(lo+(hi-lo)*min(o, 1.)), MOUTH_ROUND_WIDTH*half0)-half)*k
        # barely open it keeps the closed line's bend, opening it straightens
        spine = mid[20]+(mid-mid[20])*(1-k)
        e = (1-np.abs(X)**MOUTH_ROUND_N)**(1/MOUTH_ROUND_N)
        u0, w0 = ctx.mouth_frame(rest)
        x = np.clip((u0-centre0)/half0, -1, 1)
        t0, b0 = np.interp(u0, keys, top0), np.interp(u0, keys, bottom0)
        lam = np.clip((w0-t0)/np.maximum(b0-t0, 2), 0, 1)
        d_top = np.interp(x, X, spine-b*e-top)
        d_bottom = np.interp(x, X, spine+b*e-bottom)
        d_across = np.interp(x, X, (across[0]+across[-1])/2+X*a-across)
        r = smooth((-form-MOUTH_ROUND_FROM)/(1-MOUTH_ROUND_FROM))
        u, w = ctx.mouth_frame(v)
        if closed:
            c = (across[0]+across[-1])/2
            return ctx.from_mouth_frame(c+(u-c)*(1+r*(a/half-1)), w)
        return ctx.from_mouth_frame(u+r*d_across, w+r*(d_top+(d_bottom-d_top)*lam))

    def _mouth_form(self, v, form):
        """Corners up (form 1) or down (-1); the middle of the lips stays."""
        f = self.char['mouth']['form']
        # up and down along the face's own axis; past the drawn closed mouth's
        # corners the lift stays (falling back to 0 there, an open mouth wider
        # than the closed one smiled in a wave, its tips dipping again)
        du, dw = self.ctx.mouth_frame(v)
        u = np.minimum(np.abs(du)/f['half'], 1)
        corner = u*u
        near = 1-smooth((np.abs(dw)-12)/18)
        dw = dw-(f['lift'] if form > 0 else f['drop'])*form*corner*near
        return self.ctx.from_mouth_frame(du, dw)

    # hair ----------------------------------------------------------------
    def _lock_weight(self, lock, pts, dx):
        """How far each point of a lock follows a sideways move dx. The face
        anchor (hair.anchor_layer) holds the hair near the face. With
        hair.anchor_one_way it holds it only against moving off the face:
        what the hair covers there stays covered (the shadow the hair casts
        on the cheek is painted on the face layer, and uncovered it stays
        behind), while the lock moves onto the face freely;
        hair.anchor_keep is the share of the free move kept moving off."""
        h = self.char['hair']
        pinned = sample(self.ctx.hair_weights[lock], pts)
        if not h.get('anchor_one_way'):
            return pinned
        free = sample(self.ctx.hair_free[lock], pts)
        off = dx*(pts[:, 0]-self.char['head']['face']['centre'][0]) > 0
        return np.where(off, pinned+(free-pinned)*h.get('anchor_keep', 0.), free)

    def _swing(self, L, vertices, v, p):
        h = self.char['hair']
        lk = self.locks[L.lock]
        swing = p.get(lk['param'], 0)
        bend_cfg = h['bend']
        phase = (vertices[:, 0]-bend_cfg['centre_x'])/bend_cfg['width']
        bend = 1+bend_cfg['amount']*np.sin(phase*np.pi)
        w = self._lock_weight(L.lock, vertices, lk['swing']*swing*bend)
        v[:, 0] += lk['swing']*w*swing*bend
        side_lift, sag = h['lift']
        v[:, 1] += (side_lift*phase*swing+sag*swing*swing)*w
        # up and down the hair slides along the face: nothing comes uncovered
        wp = sample(self.ctx.hair_free[L.lock] if h.get('anchor_one_way') else self.ctx.hair_weights[L.lock], vertices)
        v[:, 1] += lk['pitch']*p.get('ParamHairPitch', 0)*wp
        return v

    def _tip(self, lock, v, tip):
        """The lower part of a lock bends on its own (second physics segment)."""
        h = self.char['hair']
        t = h['tips']
        s = smooth((v[:, 1]-t['from_y'])/t['span'])
        phase = (v[:, 0]-h['bend']['centre_x'])/h['bend']['width']
        wt = self._lock_weight(lock, v, t['amount']*tip*(1+h['bend']['amount']*np.sin(phase*np.pi)))*s
        out = v.copy()
        out[:, 0] += t['amount']*wt*tip*(1+h['bend']['amount']*np.sin(phase*np.pi))
        out[:, 1] -= t['lift']*tip*tip*wt
        return out

    def _segment(self, lock, v, value, k, joint):
        """A lock in three segments: what hangs below the joint (a share of the
        lock's length from its root) bends sideways by value; the bend grows
        from the joint to the lock's end. hair.locks.<lock>.bend: px at the
        end for the middle and the lowest segment."""
        h = self.char['hair']
        lk = self.locks[lock]
        y0, length = lk['root']
        j = y0+length*joint
        s = smooth((v[:, 1]-j)/(y0+length-j))
        amount = lk['bend'][0 if k == 'mid' else 1]
        phase = (v[:, 0]-h['bend']['centre_x'])/h['bend']['width']
        dx = amount*value*(1+h['bend']['amount']*np.sin(phase*np.pi))
        wt = self._lock_weight(lock, v, dx)*s
        out = v.copy()
        out[:, 0] += dx*wt
        out[:, 1] -= h['tips']['lift']*amount/max(h['tips']['amount'], 1e-6)*value*value*wt
        return out

    # head ----------------------------------------------------------------
    def _head(self, L, v, p):
        head = self.char['head']
        pivot = np.array(head['pivot'], float)
        if L.group == 'neck' and 'overlap' in self.char['neck']:
            return neck_overlap(v, p, head, self.char['neck']['overlap'])
        projected = self._turn(L, v, p['ParamAngleX']/30, p['ParamAngleY']/30)
        transformed = _rotate(projected, p.get('ParamAngleZ', 0)*head['tilt_deg']/30, pivot)
        lock = self.locks.get(L.lock) if L.lock else None
        if lock and lock.get('body_from'):
            # long hair: below the jaw it is handed over to the body
            y0, band = lock['body_from']
            t = smooth((v[:, 1]-y0)/band)
            return transformed+(v-transformed)*t[:, None]
        if L.group == 'neck':
            # the neck top follows the head tilt, its base stays on the body
            y0, band = self.char['neck']['tilt_band']
            t = smooth((y0-v[:, 1])/band)
            return projected+(transformed-projected)*t[:, None]
        return transformed

    def _turn(self, L, v, yaw, pitch):
        """The head turn itself: rigkit.parts.PartRig (each part on one 3-D
        head). The base rig only tilts and sways."""
        return v.copy()

    # body ----------------------------------------------------------------
    @property
    def body_extra(self):
        return ['ParamBodyAngleX', 'ParamBodyAngleY']

    @property
    def body_grid(self):
        g = self.char['body']['grid']
        return dict(xs=np.asarray(g['xs'], float), ys=np.asarray(g['ys'], float))

    def body_field(self, pts, values):
        """Body turn (X), lean (Y) and breath on rest canvas points. Above
        the neck base it is a pure translation (the head rides along); the
        torso turns like a cylinder; the waist and below stay put."""
        b = self.char['body']
        p = np.asarray(pts, float)
        x = values.get('ParamBodyAngleX', 0.)/10
        y = values.get('ParamBodyAngleY', 0.)/10
        neck, shoulder, waist = b['neck_y'], b['shoulder_y'], b['waist_y']
        h = smooth((waist-p[:, 1])/(waist-neck))
        q = smooth((p[:, 1]-neck)/(shoulder-neck))
        u = np.clip((p[:, 0]-b['centre_x'])/b['radius'], -1, 1)
        profile = (1-q)+q*(b['side']+(1-b['side'])*np.sqrt(1-u*u))
        dx = h*x*(b['turn']*profile+b['shift'])-(p[:, 0]-b['centre_x'])*b['lean_scale']*y*h*q
        dy = -h*y*b['lean_y']
        out = p+np.stack([dx, dy], 1)
        s = values.get('ParamBreath', 0.)
        if not s:
            return out
        br = b['breath']
        yy = p[:, 1]
        hb = smooth((waist-yy)/(waist-shoulder))
        rise = np.where(yy < shoulder, br['head']+(br['shoulder']-br['head'])*q, br['shoulder']*hb)
        out = out.copy()
        out[:, 1] -= s*rise
        out[:, 0] += s*br['widen']*(p[:, 0]-b['centre_x'])*q*hb
        return out


