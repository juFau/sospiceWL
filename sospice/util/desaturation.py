from astropy.io import fits
import copy
import warnings


def pixel_desaturation(hdu_list, nbHdu=None, hduName=None, threshold=None):
    """
    Replace NaN values in pixels affected by saturation by an estimated value.

    Please note that this does not remove saturation, it is simply a different way, compared to
    the official L1 to L2 pipeline, of getting values of L2 pixels, when these pixels are *partially*
    affected by saturated pixels in L1 files, following the remapping between L1 and L2 pixel arrays.

    Parameters
    ----------
    hdu_list: List of FITS files HDUs
    nbHdu: (optionnal) None or List of int
            nbHdu or hduName, will only process nbHdu if both
            Indicates the numbers of the hdus that must be processed (starting from 0)
            Processes all hdus if None
    hduName: (optionnal) None or List of string
            nbHdu or hduName, will only process nbHdu if both
            Indicates the names of the hdus that must be processed
    threshold: (optionnal) None or float between 0 and 1
            Pixels are replaced only if the saturated elements contribution is under or equal to the threshold
            if None the threshold is set to 1 (all pixels are retrieved)

    Return
    ------
    HDUList
        A new hdu list with the desaturated pixels
        Contains only 1 hdu (the one processed) if the nbHdu option is selected
    """

    hdu_list_corr = copy.deepcopy(hdu_list)

    if nbHdu is not None:
        if all(0 <= i < len(hdu_list) for i in nbHdu):
            hdu_list_corr = [hdu_list_corr[nbH] for nbH in nbHdu]
        else:
            warnings.warn("Wrong Hdu number, full hdu list processed")
    elif hduName is not None:
        try:
            hdu_list_corr = [hdu_list_corr[name] for name in hduName]
        except KeyError:
            warnings.warn("Unknown hdu name, full hdu list processed")

    if threshold is None or threshold < 0:
        threshold = 1  # takes all estimated pixels

    for ii, hdu in enumerate(hdu_list_corr):

        # Select only Image HDU
        if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)):

            Head = hdu.header

            if "PIXLISTS" in Head:

                print("PIX saturation detected")

                tabName = Head["PIXLISTS"].split(";")[0]
                if tabName in hdu_list:
                    table_hdu = hdu_list[tabName]

                    dataTab = table_hdu.data

                    for pix in dataTab:
                        if pix[5] <= threshold:
                            hdu.data[
                                int(pix[3]) - 1,
                                int(pix[2]) - 1,
                                int(pix[1]) - 1,
                                int(pix[0]) - 1,
                            ] = pix[4]
                else:
                    warnings.warn("Missing associated table")

            else:
                warnings.warn("No saturated pixel")

    return hdu_list_corr
