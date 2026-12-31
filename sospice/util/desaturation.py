import copy
import warnings
import numpy as np

from astropy.io import fits


def _is_valid_spectral_hdu_index(hdu_list, index_value):
    """
    Check that index_value is a valid spectral window HDU index.

    Note: the case of an (extname, version) tuple is not fully analyzed.

    Parameters
    ----------
    index_value: HDUList index (int or str)

    Return
    ------
    bool: True if valid.
    """
    try:
        hdu = hdu_list[index_value]
    except (KeyError, IndexError, TypeError):
        warnings.warn(f"Wrong HDU index {index_value}, will be ignored")
        return False
    if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)):
        warnings.warn(
            f"HDU {index_value} is not a not a PrimaryHDU or ImageHDU, as spectral windows should be; will be ignored"
        )
        return False
    if (type(index_value) is int) and (index_value >= hdu_list[0].header["NWIN"]):
        warnings.warn(
            f"HDU index {index_value} is greater than number of spectral windows, will be ignored"
        )
        return False
    for not_spectral_hdu in [
        "VARIABLE_KEYWORDS",
        "WCSDVARR",
        "SATPIXLIST",
        "SPIKPIXLIST",
    ]:
        if hdu.header.get("EXTNAME", "").startswith(not_spectral_hdu):
            warnings.warn(
                f"HDU index {index_value} is not a spectral window name, will be ignored"
            )
            return False
    return True


def pixel_desaturation(hdu_list, hdu_index=None, threshold=0.5):
    """
    Replace NaN values in pixels affected by saturation by an estimated value.

    Please note that this does not remove saturation, it is simply a different way, compared to
    the official L1 to L2 pipeline, of getting values of L2 pixels, when these pixels are *partially*
    affected by saturated pixels in L1 files, following the remapping between L1 and L2 pixel arrays.

    Parameters
    ----------
    hdu_list: HDUList
        List of FITS files HDUs
    hdu_index: HDUList index (int, str, or (str, int)) or list of such HDUList indices
        Index or indices of the HDU(s) to be processed.
        Default is to process all HDUs with spectral windows.
    threshold: float between 0 and 1
        Pixels are replaced only if the saturated elements contribution is under or equal to the
        threshold (default: 0.5, i.e. pixels affected at ≤50% by saturated L1 pixels are
        processed)

    Return
    ------
    HDUList
        A copy of the input L2 HDU list, in which the pixels affected by saturation in the
        selected HDUs have been processed.
    """
    if len(hdu_list) == 0:
        warnings.warn("HDU list is empty")
        return copy.deepcopy(hdu_list)
    level = hdu_list[0].header["LEVEL"]
    if level != "L2":
        warnings.warn(
            f"This file is level {level} while L2 is expected, desaturation will not be done"
        )
        return hdu_list
    hdu_list_corr = copy.deepcopy(hdu_list)  # TODO copy should be optional?
    if hdu_index is None:
        hdu_index = list(range(hdu_list[0].header["NWIN"]))
    if type(hdu_index) is not list:
        hdu_index = [hdu_index]
    if (threshold < 0.0) or (threshold > 1.0):
        warnings.warn(
            f"Threshold {threshold} should be between 0 and 1; clipping it to [0, 1]"
        )
        threshold = np.clip(threshold, 0.0, 1.0)

    for index_value in hdu_index:
        if not _is_valid_spectral_hdu_index(hdu_list, index_value):
            continue
        hdu = hdu_list_corr[index_value]
        if hdu.header["NAXIS"] != 4:
            raise ValueError(
                f"NAXIS for HDU {hdu.header['EXTNAME']} is {hdu.header["NAXIS"]} but should be 4"
            )
        if "PIXLISTS" not in hdu.header:
            warnings.warn(f"No saturated pixels list for HDU {index_value}")
            continue
        table_name = hdu.header["PIXLISTS"].split(";")[0]
        if table_name not in hdu_list_corr:
            warnings.warn(
                f"Missing table HDU {table_name} for HDU {index_value}, HDU will be ignored"
            )
            continue
        for pix in hdu_list_corr[table_name].data:
            if pix["THR"] <= threshold:
                hdu.data[
                    int(pix["DIM2"]) - 1,
                    int(pix["X"]) - 1,
                    int(pix["Y"]) - 1,
                    int(pix["DIM1"]) - 1,
                ] = pix["VALUE"]
    return hdu_list_corr
