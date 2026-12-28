import itertools
from types import SimpleNamespace
import unittest
import numpy as np
from rigkit.rig import HEAD, Rig, neck_overlap


class TestNeck(unittest.TestCase):
    def setUp(self):
        self.head = dict(pivot=[50, 120], tilt_deg=10)
        self.spec = dict(span_x=[10, 90], band_y=[20, 96], tilt_y=[42, 100],
                         lift=[15, 10, 8, 2], shift=[2, 5])
        self.v = np.array([[10., 20.], [90., 20.], [10., 100.], [90., 120.]])

    def test_root_and_neutral(self):
        for pose in itertools.product((-30, 0, 30), repeat=3):
            out = neck_overlap(self.v, dict(zip(HEAD, pose)), self.head, self.spec)
            np.testing.assert_array_equal(out[2:], self.v[2:])
            if not any(pose):
                np.testing.assert_array_equal(out, self.v)

    def test_turn_and_lift(self):
        for x, expected in [(-30, [[5, -3], [88, -3]]), (30, [[12, 2], [95, 2]])]:
            p = dict(ParamAngleX=x, ParamAngleY=30)
            np.testing.assert_allclose(neck_overlap(self.v, p, self.head, self.spec)[:2], expected)
        np.testing.assert_array_equal(neck_overlap(self.v, {HEAD[1]: -30}, self.head, self.spec), self.v)

    def test_isolated_opt_in(self):
        rig = Rig.__new__(Rig)
        rig.char = dict(head=self.head, neck=dict(tilt_band=[95, 30]))
        rig._turn = lambda layer, v, yaw, pitch: v + 1
        pose = dict(ParamAngleX=30, ParamAngleY=0)
        neck = SimpleNamespace(group='neck', lock=None)
        np.testing.assert_allclose(rig._head(neck, self.v, pose), self.v + 1)
        rig.char['neck']['overlap'] = self.spec
        np.testing.assert_allclose(rig._head(neck, self.v, pose), neck_overlap(self.v, pose, self.head, self.spec))
        face = SimpleNamespace(group='head', lock=None)
        np.testing.assert_allclose(rig._head(face, self.v, pose), self.v + 1)

    def test_invalid_config(self):
        for change in [dict(span_x=[1, 1]), dict(lift=[0]*3), dict(tilt_y=[2, 1]),
                       dict(band_y=[0, np.nan]), dict(shift=[2, 1])]:
            with self.assertRaises(ValueError):
                neck_overlap(self.v, {}, self.head, {**self.spec, **change})


class TestContour(unittest.TestCase):
    def test_straight_and_bent(self):
        from rigkit.neckcheck import contour
        mask = np.zeros((30, 16))
        mask[:, 4:12] = 1
        self.assertEqual(contour(mask, 100, (100, 130)), [0, 0])
        mask[15, 2:4] = 1
        self.assertEqual(contour(mask, 100, (100, 130)), [2, 0])
        mask[14, :] = 0
        with self.assertRaises(ValueError):
            contour(mask, 100, (100, 130))
