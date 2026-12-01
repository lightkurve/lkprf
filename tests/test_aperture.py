"""Test the Aperture class."""

import numpy as np
import pytest

from lkprf.aperture import Aperture
from lkprf.utils import LKPRFWarning


def _gaussian_prf(shape=(11, 11), center=(5.0, 5.0), sigma=1.2):
    r, c = np.mgrid[: shape[0], : shape[1]]
    prf = np.exp(-0.5 * (((r - center[0]) ** 2 + (c - center[1]) ** 2) / sigma**2))
    return prf / prf.sum()


def test_aperture_init_and_metrics():
    model_prf = np.array([_gaussian_prf()])
    ap = Aperture(model_prf, mission="TESS")

    full_mask = np.ones(ap.image_shape, dtype=bool)
    assert np.isclose(ap.compute_CROWDSAP(full_mask), 1.0)
    assert np.isclose(ap.compute_FLFRCSAP(full_mask), 1.0)

    with pytest.raises(ValueError):
        Aperture(model_prf, target_index=2)

    with pytest.raises(ValueError):
        Aperture(model_prf, source_mag=[10.0, 11.0])

    # Custom model_flux bypasses magnitude-to-flux conversion
    model_flux = model_prf * 1e4
    ap_flux = Aperture(model_prf, model_flux=model_flux)
    assert np.allclose(ap_flux.scene_flux_cube, model_flux.reshape(1, -1))
    assert np.isclose(ap_flux.compute_CROWDSAP(full_mask), 1.0)

    # Unknown mission warns when model_flux is not provided
    with pytest.warns(LKPRFWarning):
        Aperture(model_prf, source_mag=[10.0], mission="unknown")


def test_aperture_methods():
    model_prf = np.array(
        [
            _gaussian_prf(center=(4.0, 4.0)),
            _gaussian_prf(center=(7.0, 7.0)),
        ]
    )
    ap = Aperture(model_prf, source_mag=[10.0, 11.0], target_index=0, mission="TESS")

    mask_simple, crowd_simple = ap.simple_aperture(completeness=0.9)
    assert mask_simple.shape == ap.image_shape
    assert mask_simple.dtype == bool
    assert ap.compute_FLFRCSAP(mask_simple) >= 0.9
    assert np.isclose(crowd_simple, 0.975941)
    assert np.isclose(ap.compute_CROWDSAP(mask_simple), 0.975941)

    mask_snr, crowd_snr = ap.SNR_aperture(read_noise=5.0)
    assert mask_snr.shape == ap.image_shape
    assert mask_snr.dtype == bool
    assert mask_snr.any()
    assert 0.0 < crowd_snr <= 1.0

    mask_bal, crowd_bal = ap.balanced_aperture(
        crowding_metric=0.7, fluxfrac_metric=0.95
    )
    assert mask_bal.shape == ap.image_shape
    assert mask_bal.dtype == bool
    assert crowd_bal > 0.7
    assert ap.compute_FLFRCSAP(mask_bal) < 0.95

    with pytest.raises(ValueError):
        ap.simple_aperture(completeness=1.5)
    with pytest.raises(ValueError):
        ap.simple_aperture(completeness=-0.1)
    with pytest.raises(ValueError):
        ap.balanced_aperture(crowding_metric=1.2)
    with pytest.raises(ValueError):
        ap.balanced_aperture(fluxfrac_metric=-0.1)
