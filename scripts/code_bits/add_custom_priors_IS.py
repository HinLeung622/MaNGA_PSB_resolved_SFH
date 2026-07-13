import numpy as np
import os
import h5py
from copy import deepcopy
import warnings
import json
import time
import sys
import re
import bagpipes as pipes

from scipy.stats import norm
#from scipy.stats import loguniform  # vela does not support a high enough version of scipy

# add some functions into bagpipes to sample from a custom prior through importance sampling
"""
Structure:
Within any free parameter being fitted, the prior is specified through:
As an example:
sfh['massformed'] = (6,13)                 # prior limits
sfh['massformed_prior'] = "Gaussian"       # the functional form of the prior
sfh['massformed_prior_mu'] = 10            # mean of the Gaussian distribution
sfh['massformed_prior_sigma'] = 0.5        # std of the Gaussian distribution

To turn on importance sampling, we pass two additional inputs to the dictionary
# PDF of the custom prior in the form of a callable function with inputs (x,args)
sfh['massformed_prior_IS_func'] = custom_prior
# the arguments that go into the rest of the callable function, in list form
sfh['massformed_prior_IS_params'] = custom_prior_args

For every likelihood evalution, the factor log10(P(theta)/g(theta)) will then be
added to the log likelihood of the data given parameters theta, where
P(theta) is the custom prior's PDF as given, and g(theta) is the PDF of the
uninformatie prior that we are sampling from. In the example, it would be the Gaussian.
"""

from bagpipes.fitting.prior import prior, dirichlet
from bagpipes.fitting import posterior
from bagpipes.fitting.calibration import calib_model
from bagpipes.fitting.noise import noise_model
from bagpipes.models.model_galaxy import model_galaxy

# try:
#     import pymultinest as pmn
#     multinest_available = True
# except (ImportError, RuntimeError, SystemExit):
#     print("Bagpipes: PyMultiNest import failed, fitting with MultiNest will " +
#           "be unavailable.")
#     multinest_available = False
multinest_available = False

try:
    from nautilus import Sampler
    nautilus_available = True
except (ImportError, RuntimeError, SystemExit):
    print("Bagpipes: Nautilus import failed, fitting with nautilus will be " +
          "unavailable.")
    nautilus_available = False

# detect if run through mpiexec/mpirun
try:
    from mpi4py import MPI
    rank = MPI.COMM_WORLD.Get_rank()

except ImportError:
    rank = 0

def loguniform_pdf(x, a, b):
    return 1/(x*np.log(b/a))

def make_IS_weight_func(self):
    func = []
    for i in range(len(self.params)):
        # detect if there is importance sampling for this parameter
        if 'IS_func' in self.hyper_params[i].keys():
            hyper_dict = self.hyper_params[i]
            #print(self_.params[i])
            # set the denominator function as the pdf of the sampled prior
            if self.pdfs[i] == 'uniform':
                g_x = lambda x: 1
            elif self.pdfs[i] == 'log_10':
                g_x = lambda x, bound_i=i: loguniform_pdf(x, self.limits[bound_i][0], self.limits[bound_i][1])
            elif self.pdfs[i] == 'Gaussian':
                g_x = lambda x, bound_i=i: norm.pdf(x, loc=self.hyper_params[bound_i]['mu'],
                                                    scale=self.hyper_params[bound_i]['sigma'])
            # the main function
            func.append(lambda x, bound_g_x=g_x, hyper_dict=hyper_dict: np.log10(hyper_dict['IS_func'](x, *hyper_dict['IS_params'])) -
                        np.log10(bound_g_x(x)))
        else:
            # append dummy functions
            func.append(lambda x: 0)

    #print(len(func))
    # sum of ln probabilities
    self.lnIS_weight = lambda x: np.sum([fi(x[i]) for i,fi in enumerate(func)])

def lnlike_IS(self, x, ndim=0, nparam=0):
    """ Returns the log-likelihood for a given parameter vector. """

    if self.time_calls:
        time0 = time.time()

    # Update the model_galaxy with the parameters from the sampler.
    self._update_model_components(x)

    if self.model_galaxy is None:
        self.model_galaxy = model_galaxy(self.model_components,
                                         filt_list=self.galaxy.filt_list,
                                         spec_wavs=self.galaxy.spec_wavs,
                                         index_list=self.galaxy.index_list)

    self.model_galaxy.update(self.model_components)

    # Return zero likelihood if SFH is older than the universe.
    if self.model_galaxy.sfh.unphysical:
        return -9.99*10**99

    lnlike = 0.

    if self.galaxy.spectrum_exists and self.galaxy.index_list is None:
        lnlike += self._lnlike_spec()

    if self.galaxy.photometry_exists:
        lnlike += self._lnlike_phot()

    if self.galaxy.index_list is not None:
        lnlike += self._lnlike_indices()
        
    ######### add importance sampling weight
    lnlike += self.lnIS_weight(x)

    # Return zero likelihood if lnlike = nan (something went wrong).
    if np.isnan(lnlike):
        print("Bagpipes: lnlike was nan, replaced with zero probability.")
        return -9.99*10**99

    # Functionality for timing likelihood calls.
    if self.time_calls:
        self.times[self.n_calls] = time.time() - time0
        self.n_calls += 1

        if self.n_calls == 1000:
            self.n_calls = 0
            print("Mean likelihood call time:", np.mean(self.times))

    return lnlike

def setup_IS_fit(self):
    self.fitted_model.make_IS_weight_func()
    
def fit_IS(self, verbose=False, n_live=400, use_MPI=True,
           sampler="multinest", n_eff=0, discard_exploration=False,
           n_networks=4, equal_weight_samples=True,
           pool=4, delete_raw_files=True, n_like_max=np.inf):
    """ Fit the specified model to the input galaxy data.

    Parameters
    ----------

    verbose : bool - optional
        Set to True to get progress updates from the sampler.

    n_live : int - optional
        Number of live points: reducing speeds up the code but may
        lead to unreliable results.

    sampler : string - optional
        The sampler to use. Available options are "multinest" and
        "nautilus".

    n_eff : float - optional
        Target minimum effective sample size. Only used by nautilus.

    discard_exploration : bool - optional
        Whether to discard the exploration phase to get more accurate
        results. Only used by nautilus.

    n_networks : int - optional
        Number of neural networks. Only used by nautilus.
        
    equal_weight_samples : bool - optional
        Set to True to save only equal weight posterior samples, otherwise
        saves all samples along with their weights. Only used by nautilus.

    pool : int - optional
        Pool size used for parallelization. Only used by nautilus.
        MultiNest is parallelized with MPI.
        
    delete_raw_files : bool - optional
        Set to True to remove the raw files generated by multinest or
        nautilus after fitting completes.
        
    n_like_max : int - optional
        Maximum total (accross multiple runs) number of likelihood evaluations.
        Regardless of progress, the sampler will not start new likelihood
        computations if this value is reached. Note that this value includes
        likelihood calls from previous runs, if applicable. Default is infinity.
        Only used by nautilus.
    """

    if "lnz" in list(self.results):
        if rank == 0:
            print("Fitting not performed as results have already been"
                  + " loaded from " + self.fname[:-1] + ".h5. To start"
                  + " over delete this file or change run.\n")

        return

    sampler = sampler.lower()

    if (sampler == "multinest" and not multinest_available and
            nautilus_available):
        sampler = "nautilus"
        print("MultiNest not available. Switching to nautilus.")
    elif (sampler == "nautilus" and not nautilus_available and
            multinest_available):
        sampler = "multinest"
        print("Nautilus not available. Switching to MultiNest.")
    elif sampler not in ["multinest", "nautilus"]:
        raise ValueError("Sampler {} not supported.".format(sampler))
    elif not (multinest_available or nautilus_available):
        raise RuntimeError(
            "Neither MultiNest nor nautilus could be loaded.")

    if rank == 0 or not use_MPI:
        print("\nBagpipes: fitting object " + self.galaxy.ID + "\n")

        start_time = time.time()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler_success = False

        if sampler == "multinest":
            pmn.run(self.fitted_model.lnlike_IS,
                    self.fitted_model.prior.transform,
                    self.fitted_model.ndim, n_live_points=n_live,
                    importance_nested_sampling=False, verbose=verbose,
                    sampling_efficiency="model",
                    outputfiles_basename=self.fname, use_MPI=use_MPI)
            sampler_success = True

        elif sampler == "nautilus":
            n_sampler = Sampler(self.fitted_model.prior.transform,
                                self.fitted_model.lnlike_IS, n_live=n_live,
                                n_networks=n_networks, pool=pool,
                                n_dim=self.fitted_model.ndim,
                                filepath=self.fname + "nautilus.h5")

            sampler_success = n_sampler.run(
                verbose=verbose, n_eff=n_eff,
                discard_exploration=discard_exploration,
                n_like_max=n_like_max
            )

    if rank == 0 or not use_MPI:
        runtime = time.time() - start_time

        if sampler_success == False:
            print("\nSampler timeout, runtime " + str("%.1f" % runtime) + " seconds.\n")
            return

        print("\nCompleted in " + str("%.1f" % runtime) + " seconds.\n")

        # Load MultiNest outputs and save basic quantities to file.
        if sampler == "multinest":
            samples2d = np.loadtxt(self.fname + "post_equal_weights.dat")
            lnz_line = open(self.fname + "stats.dat").readline().split()
            self.results["samples2d"] = samples2d[:, :-1]
            self.results["lnlike"] = samples2d[:, -1]
            self.results["lnz"] = float(lnz_line[-3])
            self.results["lnz_err"] = float(lnz_line[-1])

        elif sampler == "nautilus":
            samples2d, log_w, log_l = n_sampler.posterior(
                equal_weight=equal_weight_samples)
            self.results["samples2d"] = samples2d
            self.results["lnlike"] = log_l
            self.results["lnz"] = n_sampler.log_z
            self.results["lnz_err"] = 1.0 / np.sqrt(n_sampler.n_eff)
            if equal_weight_samples == False:
                self.results["ln_weight"] = log_w

        self.results["median"] = np.median(samples2d, axis=0)
        self.results["conf_int"] = np.percentile(self.results["samples2d"],
                                                 (16, 84), axis=0)

        file = h5py.File(self.fname[:-1] + ".h5", "w")

        # This is necessary for converting large arrays to strings
        np.set_printoptions(threshold=10**7)
        file.attrs["fit_instructions"] = str(self.fit_instructions)
        # avoid saving IS functions with a bunch of strings to file
        file.attrs["fit_instructions"] = re.sub("<[^>]*>", "'custom_func'", file.attrs["fit_instructions"])
        np.set_printoptions(threshold=10**4)

        for k in self.results.keys():
            file.create_dataset(k, data=self.results[k])

        self.results["fit_instructions"] = self.fit_instructions

        file.close()

        if delete_raw_files:
            os.system("rm " + self.fname + "*")

        self._print_results()

        # Create a posterior object to hold the results of the fit.
        self.posterior = posterior(self.galaxy, run=self.run,
                                   n_samples=self.n_posterior)

pipes.fitting.fitted_model.lnlike_IS = lnlike_IS
pipes.fitting.fitted_model.make_IS_weight_func = make_IS_weight_func

pipes.fitting.fit.setup_IS_fit = setup_IS_fit
pipes.fitting.fit.fit_IS = fit_IS

