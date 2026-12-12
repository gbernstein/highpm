"""Fit full five-parameter PM/parallax model to detections."""

from typing import Optional, Tuple

import numpy as np
import scipy.stats as sps

from .utils import MJD_REF_DEFAULT


def singleFit(
    xy_in: np.ndarray,
    cov_xy: np.ndarray,
    t: np.ndarray,
    par_xy: np.ndarray,
    parallax_prior: Optional[float] = None,
    solve_color: bool = False,
    dxy_dcolor: Optional[np.ndarray] = None,
    color_prior: Optional[float] = None,
    pm_prior: Optional[float] = None,
    parallax_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[
    np.ndarray, Optional[float], Optional[float], np.ndarray, np.ndarray, np.ndarray
]:
    """Fits astrometric parameters to input positions with optional priors and
    color terms.

    Parameters
    ----------
    xy_in : np.ndarray
        Array of observed positions with shape (N, 2).
    cov_xy : np.ndarray
        Covariance matrices for each position, shape (N, 3) where columns are
        [var_x, var_y, cov_xy].
    t : np.ndarray
        Array of time values for each observation, shape (N,).
    par_xy : np.ndarray
        Parallax factors for each observation, shape (N, 2).
    parallax_prior : Optional[float], optional
        Standard deviation of Gaussian prior on parallax. If None, no prior is
        applied.
    parallax_bounds : (float, float), optional
        Flat bounds on parallax (lo, hi), in arcsec. The fit is the exact
        least-squares minimum with parallax restricted to [lo, hi]: if the
        free solution falls outside, parallax is fixed at the nearer bound and
        the other parameters are re-solved. The returned alpha is the free
        fit's (no bound), so errors are not shrunk by the bound.
    solve_color : bool, optional
        If True, fit an additional color term using dxy_dcolor.
    dxy_dcolor : Optional[np.ndarray], optional
        Derivative of position with respect to color, shape (N, 2). Required if
        solve_color is True.
    color_prior : Optional[float], optional
        Standard deviation of Gaussian prior on color term. Used only if
        solve_color is True.
    pm_prior : Optional[float], optional
        Standard deviation of Gaussian prior on proper motion.
    Returns
    -------
    p : np.ndarray
        Best-fit parameters. If `solve_color` is True, returns first 5
        parameters.
    color : Optional[float]
        Best-fit color term if `solve_color` is True, else None.
    color_err : Optional[float]
        Uncertainty on color term if `solve_color` is True, else None.
    fit : np.ndarray
        Fitted positions, shape (N, 2).
    chisq : np.ndarray
        Chi-squared value per observation, shape (N,).
    alpha : np.ndarray
        Covariance or normal matrix for the fit parameters. If `solve_color` is
        True, returns the 5x5 submatrix for astrometric parameters.
    Raises
    ------
    ValueError
        If `solve_color` is True and `dxy_dcolor` is not provided.
    Notes
    -----
    The function centers the input positions for numerical stability and
    restores the mean after fitting. Priors are implemented as additional
    diagonal terms in the normal matrix.
    """

    # Remove means from xy for numerical stability
    xyMean = np.mean(xy_in, axis=0)
    xy = xy_in - xyMean
    # Build matrices
    npts = xy.shape[0]
    one = np.ones(npts, dtype=float)
    zero = np.zeros(npts, dtype=float)

    if solve_color:
        if dxy_dcolor is None:
            raise ValueError("dxy_dcolor must be provided when solve_color is True")

        A = np.array(
            [
                [one, zero, t, zero, par_xy[:, 0], dxy_dcolor[:, 0]],
                [zero, one, zero, t, par_xy[:, 1], dxy_dcolor[:, 1]],
            ]
        )
    else:
        # Build 2 x N x 5 matrix of coefficients
        A = np.array(
            [
                [one, zero, t, zero, par_xy[:, 0]],
                [zero, one, zero, t, par_xy[:, 1]],
            ]
        )

    A = np.swapaxes(A, 1, 2)

    # xy is the 2 x N "x" vector
    # Build 2 x 2 x N vector of inverse covariances:
    det = cov_xy[:, 0] * cov_xy[:, 1] - cov_xy[:, 2] * cov_xy[:, 2]
    invC = (
        np.array([[cov_xy[:, 1], -cov_xy[:, 2]], [-cov_xy[:, 2], cov_xy[:, 0]]]) / det
    )

    # Now the solution - contract over first two dimensions of A
    alpha = np.einsum("ikm,ijk,jkn", A, invC, A)
    beta = np.einsum("ikm,ijk,kj", A, invC, xy)

    if pm_prior is not None:
        # Add prior on PM
        alpha[2, 2] += pm_prior**-2
        alpha[3, 3] += pm_prior**-2

    # Add parallax prior
    if parallax_prior is not None:
        alpha[4, 4] += parallax_prior**-2
    if solve_color and color_prior is not None:
        alpha[5, 5] += color_prior**-2
    # Solve for 5 parameters
    p = np.linalg.solve(alpha, beta)

    # The objective is a convex quadratic, so with parallax confined to an
    # interval the minimum is the free one or lies on the violated bound.
    if parallax_bounds is not None:
        lo, hi = parallax_bounds
        if not lo <= p[4] <= hi:
            plx = min(max(p[4], lo), hi)
            free = np.arange(len(p)) != 4
            p_free = np.linalg.solve(
                alpha[np.ix_(free, free)], beta[free] - alpha[free, 4] * plx
            )
            p = np.empty_like(p)
            p[free] = p_free
            p[4] = plx

    # Calculate fit and chisq per point
    fit = np.dot(A, p).T
    resid = xy - fit
    chisq = np.einsum("ki,ijk,kj->k", resid, invC, resid)

    # Put mean back into position
    p[:2] += xyMean

    if solve_color:
        color = p[5]

        cov = np.linalg.inv(alpha)
        color_err = np.sqrt(cov[5, 5])

        return p[:5], color, color_err, fit, chisq, alpha[:5, :5]

    return p, None, None, fit, chisq, alpha


def err2cov(temp_cat):
    """Read the per-detection fit covariance.

    Parameters
    ----------
    temp_cat : np.ndarray
        Input catalog. Must contain 'BEST_RA_ERR', 'BEST_DEC_ERR', and
        'BEST_RA_DEC_CORR'.
    Returns
    -------
    cov_xy : numpy.ndarray
        Array of shape (N, 3): (cov_xx, cov_yy, cov_xy) in the fit's (xi,
        eta) frame, for each entry of `temp_cat`.
    Notes
    -----
    BEST_RA_ERR/BEST_DEC_ERR/BEST_RA_DEC_CORR already carry the full combined
    covariance -- the ERRWIN ellipse plus the GPR/turbulence term -- rotated
    into the fit's (xi, eta) frame at packing time (see
    highpm.detection_packaging.rotate_covariances_to_healpix_frame). The
    off-diagonal is stored as a correlation coefficient (dimensionless, in
    [-1, 1]) rather than a raw covariance, since it reads less ambiguously
    next to the two per-axis errors -- so it's converted back to a covariance
    here.
    """
    ra_err = np.array(temp_cat["BEST_RA_ERR"], dtype=np.float64)
    dec_err = np.array(temp_cat["BEST_DEC_ERR"], dtype=np.float64)
    corr = np.array(temp_cat["BEST_RA_DEC_CORR"], dtype=np.float64)
    return np.array(
        [ra_err**2, dec_err**2, corr * ra_err * dec_err], dtype=np.float64
    ).T


def error_size(temp_cat):
    """Per-detection linear error-size estimate: det(covariance)^(1/4).

    err2cov() returns the full combined ERRWIN+GPR covariance (cov_xx, cov_yy,
    cov_xy) in arcsec^2. sqrt(det(cov)) = ra_err*dec_err*sqrt(1-corr^2) is
    proportional to the 1-sigma error-ellipse area (units arcsec^2) -- to get
    a linear (arcsec) size comparable to a single axis error, take the sqrt
    again: det(cov)^(1/4). Properly accounts for the RA/Dec correlation term,
    unlike a naive quadrature sum of the two axis errors.

    Parameters
    ----------
    temp_cat : np.ndarray
        Catalog with 'BEST_RA_ERR', 'BEST_DEC_ERR', 'BEST_RA_DEC_CORR'.

    Returns
    -------
    np.ndarray of float64, shape (len(temp_cat),)
        Error-size estimate in arcsec, one per row of temp_cat.
    """
    cov = err2cov(temp_cat)
    det = cov[:, 0] * cov[:, 1] - cov[:, 2] ** 2
    det = np.clip(det, 0, None)
    return det**0.25


def count_seasons(mjd, dt):
    mjd_sorted = np.sort(mjd)

    seasons = 1
    limit = mjd_sorted[0] + dt
    for mjd in mjd_sorted[1:]:
        if mjd > limit:
            seasons += 1
            limit = mjd + dt
    return seasons


def count_seasons_gap(mjd, gap_days):
    """Number of observing seasons, where a new season starts only when two
    consecutive detections are more than gap_days apart. Unlike count_seasons
    (whose window is anchored at each season's first detection, so a run
    longer than the window is split in two), a run with no long break is one
    season however long it lasts."""
    mjd_sorted = np.sort(mjd)
    return 1 + int(np.sum(np.diff(mjd_sorted) > gap_days))


def fit5d(
    indices,
    cat,
    time_sep=1.8,
    chisqClip=11.0,
    reducedChisqMax=3.0,
    parallax_prior=1e-5,
    color_prior=5.0,
    mjd_ref=MJD_REF_DEFAULT,
    minPts=5,
    minSeasons=3,
    t_season=0.25,
    colorFrac=0.9,
    pm_prior=None,
    color_fit_range=(0.5, 3.0),
    parallax_bounds=None,
):
    """Fits a 5-parameter astrometric model to a set of catalog entries, with
    iterative outlier rejection and optional color term solving.

    Parameters
    ----------
    indices : array_like
        The catalog entries to use for fitting.
    cat : np.ndarray
        Catalog containing the data to be fit. Must support row removal and
        column access by name.
    time_sep : float, optional
        Minimum time span (in years) required for a valid fit. Default is 1.8.
    chisqClip : float, optional
        Per-point chi-squared (2 dof) threshold for iterative outlier
        rejection. Default is 11.0.
    reducedChisqMax : float, optional
        Maximum accepted reduced chi-squared (chisqTotal / dof) for the
        overall fit, checked after outlier clipping stops. Default is 3.0.
    parallax_prior : float, optional
        Prior on parallax parameter. Default is 1e-5.
    color_prior : float, optional
        Prior on color term when solving for color. Default is 5.0.
    mjd_ref : float, optional
        Reference Modified Julian Date for time normalization.
        Default is MJD_REF_DEFAULT (Gaia DR4 epoch J2017.5).
    minPts : int, optional
        Minimum number of points required to attempt a fit. Default is 5.
    minSeasons : int, optional
        Minimum number of distinct seasons with detections required for a valid
        fit. Default is 3.
    colorFrac : float, optional
        Fractional threshold for color mode selection. Default is 0.9.
    pm_prior : float or None, optional
        Prior on proper motion parameter. Default is None (no prior).
    color_fit_range : (float, float), optional
        Stars whose modal g-i is not strictly inside this range get the
        6-parameter fit with a color term even when their color is known.
        Default is (0.5, 3.0).
    parallax_bounds : (float, float) or None, optional
        Flat parallax bounds (lo, hi) in arcsec, passed to singleFit; usually
        given with parallax_prior=None. Default None (no bounds).
    Returns
    -------
    tuple or None
        If the fit is successful, returns a tuple containing:
            p : ndarray
                Best-fit parameters.
            alpha : ndarray
                Covariance matrix or fit uncertainties.
            chisqTotal : float
                Total chi-squared of the fit.
            t : ndarray
                Time values used in the fit.
            dof : int
                Degrees of freedom of the fit.
            nClip : int
                Number of points clipped during fitting.
            indices : ndarray
                Indices of the points used in the final fit.
            clips : ndarray
                Indices of the points that were clipped.
            color : float
                Fitted or listed g-i color.
            color_err : float
                Uncertainty in color.
            band_n : int
                Number of points in each band (g, r, i, z).
        Returns None if the fit is unsuccessful or does not meet criteria.
    Raises
    ------
    RuntimeWarning
        If a singular matrix is encountered during fitting.
    Notes
    -----
    This function performs iterative outlier rejection based on chi-squared and
    duplicate exposure numbers, and optionally solves for a color term if the
    photometric data are insufficient.
    """

    bands = ["g", "r", "i", "z"]

    degree = 3600.0  # in arcsec
    day = 1.0 / 365.2425  # in years

    indices = np.array(indices, dtype=int)

    temp_cat = cat[indices]

    # n_seasons = np.sum(
    #     np.histogram(temp_cat["MJD"] * day, range=(155, 170), bins=30)[0] > 0
    # )

    n_seasons = count_seasons(temp_cat["MJD"], t_season * 365.25)

    if (len(temp_cat) < minPts) or (n_seasons < minSeasons):
        # Not enough points to fit
        return None

    # Extract data from catalog
    xy = np.array([temp_cat["XI"], temp_cat["ETA"]]).T * degree
    t = (np.array(temp_cat["MJD"]) - mjd_ref) * day
    par_xy = np.array([temp_cat["PAR_XI"], temp_cat["PAR_ETA"]]).T
    expnum = temp_cat["EXPNUM"]

    # Put covariance into matrix form
    cov_xy = err2cov(temp_cat)

    nClip = 0
    clips = []

    unique_expnum = len(np.unique(expnum)) == len(expnum)

    # Begin fit/clip loop
    while (
        xy.shape[0] >= minPts
        and len(np.unique([round(i) for i in t])) >= time_sep
        and n_seasons >= minSeasons
    ):
        try:
            p, *_, chisq, alpha = singleFit(
                xy,
                cov_xy,
                t,
                par_xy,
                parallax_prior=parallax_prior,
                parallax_bounds=parallax_bounds,
                pm_prior=pm_prior,
            )
        except np.linalg.LinAlgError:
            # Without a parallax prior a degenerate time sampling can leave
            # the normal matrix singular; treat it like any other failed fit.
            return None

        if not unique_expnum:
            unique, counts = np.unique(expnum, return_counts=True)
            if np.any(counts > 1):
                not_unique = unique[counts > 1][0]
                inu = np.argwhere(expnum == not_unique)
                iClip = inu[np.argmax(chisq[inu])][0]
                clips += [indices[iClip]]
                temp_cat = np.delete(temp_cat, iClip, axis=0)
                indices = np.delete(indices, iClip)

                t = np.delete(t, iClip)
                xy = np.delete(xy, iClip, axis=0)
                cov_xy = np.delete(cov_xy, iClip, axis=0)
                par_xy = np.delete(par_xy, iClip, axis=0)
                expnum = np.delete(expnum, iClip)
                nClip = nClip + 1
                continue

        # See if anything is clipped
        if (
            xy.shape[0] > minPts
            and np.max(chisq) > chisqClip
            and n_seasons >= minSeasons
        ):
            iClip = np.argmax(chisq)
            clips += [indices[iClip]]
            temp_cat = np.delete(temp_cat, iClip, axis=0)
            indices = np.delete(indices, iClip)

            t = np.delete(t, iClip)
            xy = np.delete(xy, iClip, axis=0)
            cov_xy = np.delete(cov_xy, iClip, axis=0)
            par_xy = np.delete(par_xy, iClip, axis=0)
            nClip = nClip + 1

            # n_seasons = np.sum(
            #     np.histogram(temp_cat["MJD"] * day, range=(155, 170), bins=15)[0] > 0
            # )

            n_seasons = count_seasons(temp_cat["MJD"], t_season * 365.25)

        else:
            # Fit is finished
            chisqTotal = np.sum(chisq)
            dof = 2 * xy.shape[0] - 5
            if chisqTotal / dof < reducedChisqMax and (max(t) - min(t)) > time_sep:
                # Each detection already carries the color (and which system it
                # came from, or -1 if none was known/GPR assumed the default)
                # used in its own GPR fit, so use that directly instead of
                # re-deriving a color from mode coadd magnitudes. Fit for a
                # color term unless (a) at least colorFrac of the detections
                # have a known color, AND (b) among those, colorFrac agree on
                # the same color value -- i.e. both checks use the same
                # threshold as the old mag-mode check did.
                frac_known_color = np.mean(temp_cat["COLOR_SOURCE"] != -1)
                color_err = 0.0
                use_fixed_color = frac_known_color >= colorFrac
                if use_fixed_color:
                    color, color_mode_n = sps.mode(temp_cat["COLOR"])
                    use_fixed_color = color_mode_n >= colorFrac * len(temp_cat)

                dxy_dcolor = (
                    np.array([temp_cat["DXI_DCOLOR"], temp_cat["DETA_DCOLOR"]]).T
                    * degree
                )
                unknown = temp_cat["COLOR_SOURCE"] == -1
                xy_fit = xy
                if use_fixed_color:
                    # Known but extreme color: fit a color offset anyway. Refer
                    # every detection to the modal color first, so one term
                    # describes them all. Needs real derivatives (fakes and
                    # older catalogs have zeros for known-color rows).
                    base_color = color
                    lo, hi = color_fit_range
                    if not lo < color < hi and np.any(dxy_dcolor != 0):
                        use_fixed_color = False
                        dcolor = np.array(temp_cat["COLOR"]) - color
                        xy_fit = xy - dxy_dcolor * dcolor[:, np.newaxis]
                else:
                    # Known-color rows are already at their own color.
                    dxy_dcolor[~unknown] = 0.0
                    base = temp_cat["COLOR"][unknown] if np.any(unknown) else temp_cat["COLOR"]
                    base_color = sps.mode(base).mode

                if not use_fixed_color:
                    try:
                        p, color, color_err, _, chisq, alpha = singleFit(
                            xy_fit,
                            cov_xy,
                            t,
                            par_xy,
                            parallax_prior=parallax_prior,
                            parallax_bounds=parallax_bounds,
                            solve_color=True,
                            dxy_dcolor=dxy_dcolor,
                            color_prior=color_prior,
                            pm_prior=pm_prior,
                        )

                    except np.linalg.LinAlgError:
                        RuntimeWarning(
                            "Singular matrix encountered in fit5d, returning None."
                        )

                        return None

                    # The fitted term is a g-i offset from base_color, the color
                    # the fitted detections were corrected at. They sit at
                    # pos(base) = pos(c_true) - dxy_dcolor*(c_true - base), so
                    # the fitted term is base - c_true and c_true = base - term.
                    # With no default-color rows in an ordinary fit the term is
                    # prior-only (0), leaving the modal COLOR.
                    color = base_color - color

                else:
                    p, *_, chisq, alpha = singleFit(
                        xy,
                        cov_xy,
                        t,
                        par_xy,
                        parallax_prior=parallax_prior,
                        parallax_bounds=parallax_bounds,
                        pm_prior=pm_prior,
                    )

                # Report chi^2/dof of the final fit (6 params when the color
                # term was solved), not the 5-param fit the acceptance cut used.
                chisqTotal = np.sum(chisq)
                dof = 2 * xy.shape[0] - (5 if use_fixed_color else 6)

                band_n = {}
                for band in bands:
                    band_n[band] = len(temp_cat[temp_cat["BAND"] == band])

                return (
                    p,
                    alpha,
                    chisqTotal,
                    t,
                    dof,
                    nClip,
                    np.array(indices, dtype=np.int32),
                    np.array(clips, dtype=np.int32),
                    color,
                    color_err,
                    band_n["g"],
                    band_n["r"],
                    band_n["i"],
                    band_n["z"],
                )
            else:
                return None

    # Get here if fit did not start with enough points
    return None
