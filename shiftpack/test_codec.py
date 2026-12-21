"""Check the equivalence relation, wide jumps and an intentionally corrupted knot."""
from copy import deepcopy
import lzma
import unittest

import numpy as np

from .build import verify
from .codec import Layer, MODES, decode_page, encode_layer


def layer():
    return Layer('DW0_LSB', np.ones((2, 1), np.uint8),
                 [np.array(a, np.int16) for a in ([-128, 127, -128, 0], [2, 8, 9, 7])],
                 np.array([0], np.int16))


class CodecTest(unittest.TestCase):
    def test_round_trip_extreme_deltas(self):
        origin = layer()
        for mode in MODES:
            blob = lzma.compress(encode_layer(origin, mode))
            layers = decode_page(blob, [(origin.name, 2, 1)], mode)
            self.assertEqual(verify([origin], layers), 8)
            if not mode.startswith('pool'):
                for a, b in zip(origin.curves, layers[0].curves):
                    np.testing.assert_array_equal(a, b)

    def test_gauge_and_wrong_query(self):
        a = layer()
        a.curves[0] //= 2
        b = deepcopy(a)
        b.curves[0] += 27
        b.curves[1] -= 27
        self.assertEqual(encode_layer(a, 'pool2'), encode_layer(b, 'pool2'))
        self.assertNotEqual(encode_layer(a, 'row2'), encode_layer(b, 'row2'))
        verify([a], [b])
        b.curves[0][1] += 1
        with self.assertRaisesRegex(ValueError, 'address-dependent'):
            verify([a], [b])

    def test_bias_must_precede_rounding(self):
        # Half-to-even: round(0.5 + 0.5) != round(0.5) + round(0.5).
        a = layer()
        a.curves = [np.array(v, np.int16) for v in ([1, 2, 2, 1], [0, 0, 0, 0])]
        b = decode_page(lzma.compress(encode_layer(a, 'pool1')), [(a.name, 2, 1)], 'pool1')[0]
        mean = b.expanded()[:, 0, 1].sum() / 128
        bias = b.bias[0] / 2
        self.assertEqual(round(mean + bias), 1)
        self.assertEqual(round(mean) + round(bias), 0)
        b.bias = np.zeros_like(b.bias)
        with self.assertRaisesRegex(ValueError, 'DC sum'):
            verify([a], [b])


if __name__ == '__main__':
    unittest.main()
