import copy
import pytest

import numpy as np
from astropy.io import fits

from ..desaturation import pixel_desaturation


# Build a customized HDU_list for testing
@pytest.fixture
def hdu_list():
    # Create random image
    rng = np.random.default_rng(0)
    image = rng.random((1, 60, 50, 1))
    # 100 random pixel indices to set as NaN
    flat_indices = np.random.choice(image.size, size=100, replace=False)
    coords = np.unravel_index(flat_indices, image.shape)
    image[coords] = np.nan

    hdus = list()
    # Primary HDU
    hdu = fits.PrimaryHDU(image)
    hdu.header["NWIN"] = 3
    hdu.header["EXTNAME"] = "Ne VIII 77.0nm"
    hdu.header["PIXLISTS"] = "SATPIXLIST[Ne VIII 77.0nm]"
    hdu.header["LEVEL"] = "L2"
    hdus.append(hdu)
    # Other HDU (no table for desaturation)
    hdu = fits.PrimaryHDU(image)
    hdu.header["EXTNAME"] = "Ne VIII 78.0nm"
    hdus.append(hdu)
    # Other HDU (non-existant table)
    hdu = fits.PrimaryHDU(image)
    hdu.header["EXTNAME"] = "C III"
    hdu.header["PIXLISTS"] = "SATPIXLIST[C III]"
    hdus.append(hdu)
    # Other HDU (not a SPICE window)
    hdu = fits.ImageHDU(image)
    hdu.header["EXTNAME"] = "Whatever1"
    hdus.append(hdu)
    # Other HDU (not a SPICE window)
    hdu = fits.ImageHDU(image)
    hdu.header["EXTNAME"] = "WCSDVARR"
    hdus.append(hdu)
    # Build the Table HDU for only 80 NaN pixels
    chosen_idx = np.random.choice(len(flat_indices), size=80, replace=False)
    xx = coords[1][chosen_idx]
    yy = coords[2][chosen_idx]
    col0 = np.ones_like(xx)
    col1 = yy + 1
    col2 = xx + 1
    col3 = np.ones_like(xx)
    col4 = np.random.random(size=len(xx))
    col5 = 0.5 * np.ones_like(xx)
    col5[0] = 0.7
    cols = fits.ColDefs(
        [
            fits.Column(name="DIM1", format="J", array=col0),
            fits.Column(name="Y", format="J", array=col1),
            fits.Column(name="X", format="J", array=col2),
            fits.Column(name="DIM2", format="J", array=col3),
            fits.Column(name="VALUE", format="E", array=col4),
            fits.Column(name="THR", format="E", array=col5),
        ]
    )
    hdu = fits.BinTableHDU.from_columns(cols, name="SATPIXLIST[Ne VIII 77.0nm]")
    hdus.append(hdu)
    # Other HDU (not a Primary or Image HDU)
    hdu = copy.deepcopy(hdu)
    hdu.header["EXTNAME"] = "Whatever2"
    hdus.append(hdu)
    return fits.HDUList(hdus)


@pytest.fixture
def hdu_list_l1():
    rng = np.random.default_rng(0)
    image = rng.random((1, 60, 50, 1))
    flat_indices = np.random.choice(image.size, size=100, replace=False)
    coords = np.unravel_index(flat_indices, image.shape)
    image[coords] = np.nan
    hdu = fits.PrimaryHDU(image)
    hdu.header["NWIN"] = 3
    hdu.header["EXTNAME"] = "Ne VIII 77.0nm"
    hdu.header["PIXLISTS"] = "SATPIXLIST[Ne VIII 77.0nm]"
    hdu.header["LEVEL"] = "L1"
    return fits.HDUList([hdu])


@pytest.fixture
def hdu_list_3d():
    rng = np.random.default_rng(0)
    image = rng.random((1, 60, 50))
    hdu = fits.PrimaryHDU(image)
    hdu.header["NWIN"] = 1
    hdu.header["EXTNAME"] = "Ne VIII 77.0nm"
    hdu.header["LEVEL"] = "L2"
    return fits.HDUList([hdu])


@pytest.fixture
def hdu_list_empty():
    return fits.HDUList([])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_desaturation_l2(hdu_list):
    assert np.isnan(hdu_list[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdu_list[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, threshold=0.8)
    assert np.isnan(hdu_list[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdu_list[1].data[0, :, :, 0]).sum() == 100
    assert type(hdutest_corr) is fits.HDUList
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 20
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index=[0], threshold=0.8)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 20
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index=0, threshold=0.8)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 20
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(
        hdu_list, hdu_index="Ne VIII 77.0nm", threshold=0.8
    )
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 20
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index=0, threshold=0.6)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 21
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index=1, threshold=0.6)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index=2, threshold=0.6)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index=3, threshold=0.6)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index=5, threshold=0.6)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index="O VI", threshold=0.6)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, hdu_index="WCSDVARR", threshold=0.6)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list, threshold=1.1)
    assert np.isnan(hdu_list[0].data[0, :, :, 0]).sum() == 100
    assert np.isnan(hdu_list[1].data[0, :, :, 0]).sum() == 100
    assert type(hdutest_corr) is fits.HDUList
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 20
    assert np.isnan(hdutest_corr[1].data[0, :, :, 0]).sum() == 100


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_desaturation_not_4d_l2(hdu_list_empty, hdu_list_l1, hdu_list_3d):
    hdutest_corr = pixel_desaturation(hdu_list_l1, hdu_index=0, threshold=0.8)
    assert np.isnan(hdutest_corr[0].data[0, :, :, 0]).sum() == 100
    hdutest_corr = pixel_desaturation(hdu_list_empty, hdu_index=0, threshold=0.8)
    assert len(hdutest_corr) == 0
    with pytest.raises(ValueError):
        hdutest_corr = pixel_desaturation(hdu_list_3d, hdu_index=0, threshold=0.8)
