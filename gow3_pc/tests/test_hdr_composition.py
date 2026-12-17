"""HDR composition invariants: scene brightness survives UI-white rebasing and PQ encoding."""
import math
from pathlib import Path
import unittest


def encode(v):
    a = abs(v)
    return math.copysign(12.92*a if a < 0.0031308 else 1.055*a**(1/2.4)-0.055, v)


def decode(v):
    a = abs(v)
    return math.copysign(a/12.92 if a <= 0.04045 else ((a+0.055)/1.055)**2.4, v)


def pq(nits):
    """SMPTE ST 2084 inverse EOTF (nits -> PQ signal)."""
    m1, m2 = 0.1593017578125, 78.84375
    c1, c2, c3 = 0.8359375, 18.8515625, 18.6875
    y = min(max(nits, 0.0) / 10000.0, 1.0) ** m1
    return ((c1 + c2*y) / (1.0 + c3*y)) ** m2


class CompositionTests(unittest.TestCase):
    def test_scene_luminance_survives_ui_white_changes(self):
        for game in (48, 80, 194, 203, 500):
            for ui in (48, 80, 196, 203, 500):
                for scene in (0, 0.0001, 0.002, 0.18, 1, 4, 20):
                    # Scene is linear, rebased from game white to UI white, stored sRGB,
                    # decoded at presentation and multiplied by UI white.
                    rebased = scene * game / ui
                    stored = encode(rebased)
                    presented = decode(stored) * ui
                    self.assertAlmostEqual(scene * game, presented,
                                           delta=max(1e-9, scene * game * 1e-9))

    def test_opaque_ui_white_tracks_ui_nits(self):
        for ui in (48, 80, 196, 203, 500):
            self.assertAlmostEqual(decode(encode(1.0)) * ui, ui, places=10)

    def test_transparent_ui_blends_in_linear_light(self):
        game, ui, scene = 194, 500, 0.18
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            rebased = scene * game / ui
            blended = alpha * 1.0 + (1.0 - alpha) * rebased
            presented = decode(encode(blended)) * ui
            expected = (alpha * 1.0 + (1.0 - alpha) * scene * game / ui) * ui
            self.assertAlmostEqual(expected, presented, places=9)

    def test_pq_reference_white_and_peak(self):
        # ITU-R BT.2408 reference white and common HDR10 peak values.
        self.assertAlmostEqual(pq(100.0), 0.5080784215, places=8)
        self.assertAlmostEqual(pq(203.0), 0.5806888810, places=8)
        self.assertAlmostEqual(pq(1000.0), 0.7518270965, places=8)

    def test_peak_clamps_bright_ui_output(self):
        peak = 1000.0

        def encode_pq(linear, white_nits):
            nits = min(linear * white_nits, peak)
            return pq(nits)

        self.assertAlmostEqual(encode_pq(1.0, 500.0), pq(500.0), places=10)
        self.assertAlmostEqual(encode_pq(4.0, 500.0), pq(1000.0), places=10)
        self.assertLessEqual(encode_pq(100.0, 500.0), pq(peak) + 1e-15)

    def test_sdr_post_process_keeps_the_hdr_path_out(self):
        # The SDR presentation pipeline must stay the pre-HDR shader: the HDR10 branches and
        # helpers live only in post_process.frag, used by the lazily built HDR pipeline.
        shaders = Path(__file__).resolve().parent.parent / 'gpu/shadps4/video_core/host_shaders'
        sdr = (shaders / 'post_process_sdr.frag').read_text()
        hdr = (shaders / 'post_process.frag').read_text()
        self.assertNotIn('hdr_common.glsl', sdr)
        self.assertNotIn('Hdr10FromLinear', sdr)
        self.assertIn('Hdr10FromLinear', hdr)


if __name__ == '__main__':
    unittest.main()
