from functools import partial
from multiprocessing import get_context
import numpy as np
import tqdm

# =============================================================================
# Multithreading Functions
# =============================================================================

# Worker context set once per pool via the fork-inherited initializer, so the
# (large) catalog is never pickled per task. ponytail: fork-only; would need a
# shared-memory array if a spawn start method is ever used.
_WCTX = {}


def _init_worker(func, cat, config, fitting):
    _WCTX.update(func=func, cat=cat, config=config, fitting=fitting)


def _apply(item):
    if _WCTX["fitting"]:
        return _WCTX["func"](item, cat=_WCTX["cat"])
    return _WCTX["func"](item, cat=_WCTX["cat"], config=_WCTX["config"])


def multithreader(func, lol, cat, config, fitting=False):
    """Executes a function in parallel across multiple processes using a pool.

    Parameters
    ----------
    func : callable
        The function to apply to each element of `lol`. Must accept an element
        from `lol` as its first argument and `cat` as a keyword argument.
    lol : list
        List of elements to process in parallel.
    cat : any
        Additional argument to pass to `func` as a keyword argument.
    config : dict
        Configuration dictionary containing parameters for parallel execution,
        such as the number of cores and chunk size.
    fitting : bool, optional
        If True, the function is assumed to be a fitting function that requires
        additional parameters. If False, it is assumed to be a general function
        that only requires `cat` as a keyword argument.
    Returns
    -------
    ls_out : list
        List of results returned by applying `func` to each element in `lol`.

    Notes
    -----
    Uses `multiprocessing.Pool` for parallel execution and `tqdm` for progress
    display. The function is partially applied with the `cat` argument.
    """
    config_reqs = ["cores", "chunksize"]
    if np.any([key not in config for key in config_reqs]):
        raise ValueError(f"Missing required config keys: {config_reqs}")

    cores = config["cores"]
    # config["chunksize"] is a per-call upper bound, tuned for the biggest job
    # (hundreds of thousands of small items). When a call has few items relative
    # to cores*chunksize (e.g. a filtered "large items" pass), that bound alone
    # collapses the work into fewer chunks than there are workers, leaving most
    # cores idle for the whole call. Rescale down so the work divides evenly
    # across every worker (one chunk per core).
    chunksize = max(1, min(config["chunksize"], -(-len(lol) // cores)))

    # ponytail: `with Pool(...) as pool` calls pool.terminate() on exit, not
    # close()+join() -- terminate() kills worker processes and the internal
    # task/result-handler threads immediately rather than letting them drain
    # and exit cleanly. multithreader() is called many times per run (each
    # modest round dispatches 2-3 fresh Pools), and across ~9-10 Pool
    # generations in one long-lived process, terminate()'s abrupt teardown of
    # those handler threads compounds into a multi-GB leak in the main
    # process (traced via memray to a `recv()`-heavy background thread) even
    # though every individual Pool's own workload is small. close()+join()
    # lets each Pool fully release its resources before the next one starts.
    # Explicit fork context: this module's _WCTX/_init_worker rely on
    # fork's copy-on-write inheritance to avoid pickling `cat` per worker.
    # Python 3.14 changed the Linux default start method to forkserver
    # (gh-84559), which pickles `cat` through a helper-process pipe on every
    # spawn instead -- fragile under load and the source of widespread
    # BrokenPipeError/SemLock crashes when many array jobs ran concurrently.
    pool = get_context("fork").Pool(
        processes=cores,
        initializer=_init_worker,
        initargs=(func, cat, config, fitting),
    )
    try:
        ls_out = list(
            tqdm.tqdm(
                pool.imap_unordered(_apply, lol, chunksize=chunksize),
                total=len(lol),
            )
        )
    finally:
        pool.close()
        pool.join()
    return ls_out


def multi_fit5d(fitter, detections_groups, cat, config):
    """Applies a 5D fitter to groups of detections using multithreading.

    Parameters
    ----------
    fitter : callable
        A function or callable object that performs fitting on a group of
        detections.
    detections_groups : iterable
        An iterable of detection groups to be processed by the fitter.
    cat : object
        Catalog or additional data required by the fitter.
    config : dict
        Configuration dictionary containing fitting parameters, including:
        - 'cores': int
            Number of CPU cores to use for multithreading.
        - 'chunksize': int
            Number of detection groups to process per thread chunk.
        - 'fitting': dict
            Dictionary containing fitting parameters:
            - 'time_sep': float
                Time separation threshold for fitting.
            - 'chisqClip': float
                Chi-squared clipping threshold for fitting.
            - 'reducedChisqMax': float
                Maximum accepted reduced chi-squared for overall fit acceptance.
            - 'parallax_prior': float
                Parallax prior value for fitting.
            - 'color_prior': float
                Color prior value for fitting.
            - 'colorFrac': float
                Color fraction for fitting.
            - 'pm_prior': float
                Proper motion prior value for fitting.
    Returns
    -------
    np.ndarray
        An array of fit results, with failed fits (None) removed. The array has
        dtype=object.
    """
    config_reqs = [
        "cores",
        "chunksize",
        "mjd_ref",
        "time_sep",
        "chisqClip",
        "reducedChisqMax",
        "parallax_prior",
        "color_prior",
        "colorFrac",
        "pm_prior",
    ]
    if np.any(
        [key not in config and key not in config["fitting"] for key in config_reqs]
    ):
        raise ValueError(f"Missing required config keys: {config_reqs}")

    partial_fitter = partial(
        fitter,
        time_sep=config["fitting"]["time_sep"],
        chisqClip=config["fitting"]["chisqClip"],
        reducedChisqMax=config["fitting"]["reducedChisqMax"],
        parallax_prior=config["fitting"]["parallax_prior"],
        color_prior=config["fitting"]["color_prior"],
        colorFrac=config["fitting"]["colorFrac"],
        pm_prior=config["fitting"]["pm_prior"],
        parallax_bounds=config["fitting"].get("parallax_bounds"),
        # Reference epoch of the fitted positions. Without it fit5d silently
        # falls back to its own default, whatever the config says.
        mjd_ref=config["mjd_ref"],
    )

    # Multithreaded application of a 5D fitter to groups of detections
    pm_list = multithreader(
        partial_fitter, detections_groups, cat, config, fitting=True
    )

    # Remove fits that return None
    clean_pm_list = [i for i in pm_list if i is not None]

    # Convert list to array and discard list
    clean_pm_arr = np.array(clean_pm_list, dtype=object)

    return clean_pm_arr