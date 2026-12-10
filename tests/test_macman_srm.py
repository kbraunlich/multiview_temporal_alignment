"""Reference values from macman_srm with nltools.DetSRM substituted for nltools.SRM."""

import unittest

import numpy as np

from mvta import cross_species_loss, decode_methods


class MacmanSRMParity(unittest.TestCase):
    def test_unfiltered_loss_and_decoding(self):
        # Unequal voxel and group counts exercise rank selection and subject averaging.
        rng = np.random.default_rng(4)
        runs = np.repeat(np.arange(4), 32)
        views = [rng.normal(size=(128, n)) for n in (5, 6, 9, 8, 7)]
        bold, mion = views[:2], views[2:]
        kernel = np.array([0.4, 0.6, -0.1])
        loss = cross_species_loss(kernel, bold, mion, runs, objective="macman_srm")
        self.assertAlmostEqual(loss, 1.992444416709111, places=10)

        scores = decode_methods(
            bold, mion, runs, {"fixed": kernel}, protocol="macman_srm",
            n_components=5, win_size=4, verbose=False,
        )
        # macman_srm returns raw accuracy first and accuracy minus chance second.
        np.testing.assert_allclose(
            scores["fixed"],
            [0.022660098522167486, 0.029802955665024628, 0.019088669950738917, -0.009482758620689657],
            atol=1e-12, rtol=0,
        )
