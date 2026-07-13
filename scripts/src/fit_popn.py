import numpy as np
import os
import time
import warnings
import h5py
import nautilus

from copy import deepcopy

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
    size = MPI.COMM_WORLD.Get_size()
    from mpi4py.futures import MPIPoolExecutor

except ImportError:
    rank = 0

from .utils import weighted_percentile
from .model_popn import model_popn
from .fitted_popn_model import population_pdf,fitted_popn_model

working_dir = os.getcwd()

class fit_popn(object):
    """
    Top-level class for fitting population models to posterior samples
    from the individual stage of voronoi bins or spaxels.

    Interfaces with MultiNest or nautilus to sample from the posterior
    distribution of a fitted_model object. Performs loading and saving of
    results.

    Parameters
    ----------
    
    stage1_results : stage1_results object
        An object containing the non-hierarchical posterior samples from stage1
        of HBayes fitting. Also contains information about the radial distance,
        voronoi binning maps, PSF_kernel, etc.

    fit_instructions : dict
        A dictionary containing instructions on the kind of population model which
        should be fitted to the posterior samples.

    run : string - optional
        The subfolder into which outputs will be saved, useful e.g. for
        fitting more than one model configuration to the same data.

    time_calls : bool - optional
        Whether to print information on the average time taken for
        likelihood calls.

    n_posterior : int - optional
        How many equally weighted samples should be generated from the
        posterior once fitting is complete. Default is 500.
    """
    
    def __init__(self, stage1_results, fit_instructions, run=".", time_calls=False,
                 n_posterior=500, stage1_ID=None):

        self.run = run
        self.stage1_results = stage1_results
        self.fit_instructions = deepcopy(fit_instructions)
        self.n_posterior = n_posterior
        
        # allow for quick load of popn model results without having to load stage1_results
        # object. User should pass None to stage1_results, and pass the object ID of
        # the target stage1_results object to stage1_ID
        if self.stage1_results is None:
            # The base name for output files.
            self.fname = "pipes/hierarchical_posterior/" + run + "/" + stage1_ID + "_"
        else:
            # The base name for output files.
            self.fname = "pipes/hierarchical_posterior/" + run + "/" + self.stage1_results.ID + "_"

        # Set up the directory structure for saving outputs.
        if rank == 0:
            if not os.path.exists(working_dir + "/pipes"):
                os.mkdir(working_dir + "/pipes")
            if not os.path.exists(working_dir + "/pipes/hierarchical_posterior"):
                os.mkdir(working_dir + "/pipes/hierarchical_posterior")
            if run != ".":
                if not os.path.exists("pipes/hierarchical_posterior/" + run):
                    os.mkdir("pipes/hierarchical_posterior/" + run)

        # A dictionary containing properties of the model to be saved.
        self.results = {}

        # If a posterior file already exists load it.
        if os.path.exists(self.fname[:-1] + ".h5"):
            file = h5py.File(self.fname[:-1] + ".h5", "r")

            fit_info_str = file.attrs["fit_instructions"]
            fit_info_str = fit_info_str.replace("array", "np.array")
            fit_info_str = fit_info_str.replace("float", "np.float")
            self.fit_instructions = eval(fit_info_str)

            for k in file.keys():
                self.results[k] = np.array(file[k])
                if np.sum(self.results[k].shape) == 1:
                    self.results[k] = self.results[k][0]

            if rank == 0:
                print("\nResults loaded from " + self.fname[:-1] + ".h5\n")

        # Set up the model which is to be fitted to the data.
        if self.stage1_results is not None:
            self.fitted_popn_model = fitted_popn_model(stage1_results, self.fit_instructions,
                                                       time_calls=time_calls)
        
    def fit(self, verbose=False, n_live=400, use_MPI=True,
           sampler="multinest", n_eff=0, discard_exploration=False,
           n_networks=4, equal_weight_samples=True,
           pool=4, delete_raw_files=True):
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
            print("\nBagpipes: fitting object " + self.stage1_results.ID + "\n")

            start_time = time.time()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if sampler == "multinest":
                pmn.run(self.fitted_popn_model.lnlike,
                        self.fitted_popn_model.prior.transform,
                        self.fitted_popn_model.ndim, n_live_points=n_live,
                        importance_nested_sampling=False, verbose=verbose,
                        sampling_efficiency="model",
                        outputfiles_basename=self.fname, use_MPI=use_MPI)

            elif sampler == "nautilus":
                n_sampler = Sampler(self.fitted_popn_model.prior.transform,
                                    self.fitted_popn_model.lnlike, n_live=n_live,
                                    n_networks=n_networks, pool=pool,
                                    n_dim=self.fitted_popn_model.ndim,
                                    filepath=self.fname + "nautilus.h5")

                n_sampler.run(verbose=verbose, n_eff=n_eff,
                              discard_exploration=discard_exploration)

        if rank == 0 or not use_MPI:
            runtime = time.time() - start_time

            print("\nCompleted in " + str("%.1f" % runtime) + " seconds.\n")

            # Load MultiNest outputs and save basic quantities to file.
            if sampler == "multinest":
                samples2d = np.loadtxt(self.fname + "post_equal_weights.dat")
                lnz_line = open(self.fname + "stats.dat").readline().split()
                self.results["samples2d"] = samples2d[:, :-1]
                self.results["lnlike"] = samples2d[:, -1]
                self.results["lnz"] = float(lnz_line[-3])
                self.results["lnz_err"] = float(lnz_line[-1])
                weighted_samples = False

            elif sampler == "nautilus":
                samples2d, log_w, log_l = n_sampler.posterior(
                    equal_weight=True)
                self.results["samples2d"] = samples2d
                self.results["lnlike"] = log_l
                self.results["lnz"] = n_sampler.log_z
                self.results["lnz_err"] = 1.0 / np.sqrt(n_sampler.n_eff)
                weighted_samples = False
                if equal_weight_samples == False:
                    samples2d_weighted, ln_w_weighted, log_l_weighted = n_sampler.posterior(
                        equal_weight=False)
                    self.results["samples2d_weighted"] = samples2d_weighted
                    self.results["lnlike_weighted"] = log_l_weighted
                    self.results["ln_weight"] = ln_w_weighted
                    weighted_samples = True

            if weighted_samples:
                self.results["median"] = np.zeros(self.fitted_popn_model.ndim)
                self.results["conf_int"] = np.zeros((2,self.fitted_popn_model.ndim))
                for i in range(self.fitted_popn_model.ndim):
                    self.results["median"][i] = weighted_percentile(
                        samples2d_weighted[:,i], np.exp(ln_w_weighted), 0.50
                    )
                    self.results["conf_int"][0,i] = weighted_percentile(
                        samples2d_weighted[:,i], np.exp(ln_w_weighted), 0.16
                    )
                    self.results["conf_int"][1,i] = weighted_percentile(
                        samples2d_weighted[:,i], np.exp(ln_w_weighted), 0.84
                    )
                    
            else:
                self.results["median"] = np.median(samples2d, axis=0)
                self.results["conf_int"] = np.percentile(self.results["samples2d"],
                                                         (16, 84), axis=0)

            file = h5py.File(self.fname[:-1] + ".h5", "w")

            # This is necessary for converting large arrays to strings
            np.set_printoptions(threshold=10**7)
            file.attrs["fit_instructions"] = str(self.fit_instructions)
            np.set_printoptions(threshold=10**4)

            for k in self.results.keys():
                file.create_dataset(k, data=self.results[k])

            self.results["fit_instructions"] = self.fit_instructions

            file.close()

            if delete_raw_files:
                os.system("rm " + self.fname + "*")

            self._print_results()
            
    def _print_results(self):
        """ Print the 16th, 50th, 84th percentiles of the posterior. """

        print("{:<45}".format("Parameter")
              + "{:>31}".format("Posterior percentiles"))

        print("{:<45}".format(""),
              "{:>10}".format("16th"),
              "{:>10}".format("50th"),
              "{:>10}".format("84th"))

        print("-"*78)

        for i in range(self.fitted_popn_model.ndim):
            print("{:<45}".format(self.fitted_popn_model.params[i]),
                  "{:>10.3f}".format(self.results["conf_int"][0, i]),
                  "{:>10.3f}".format(self.results["median"][i]),
                  "{:>10.3f}".format(self.results["conf_int"][1, i]))

        print("\n")
        
    def _weight_samples(self, fit, bin_order, use_weighted_popn_samples=True, max_nsample_indi=50000):
        
        # pharse population samples
        if "samples2d_weighted" in self.results.keys() and use_weighted_popn_samples:
            samps_popn = self.results['samples2d_weighted']
            ln_weight_popn = self.results['ln_weight']
        else:
            samps_popn = self.results['samples2d']
            ln_weight_popn = np.zeros(np.shape(samps_popn)[0])
        nsample_popn = np.shape(samps_popn)[0]
        
        # parse individual samples
        col_ind = [fit.fitted_model.params.index(key) for key in self.fit_instructions.keys()]
        samps_indi = fit.results['samples2d']
        if 'ln_weight' in fit.results.keys():
            ln_weight_indi = fit.results['ln_weight']
        else:
            ln_weight_indi = np.zeros(np.shape(samps_indi)[0])
            
        # limit the number of samples weighted to max_nsample_indi, drawn randomly
        if len(fit.results['samples2d']) > max_nsample_indi:
            rand_ind = np.random.choice(len(fit.results['samples2d']), max_nsample_indi, replace=False)
            samps_indi = samps_indi[rand_ind, :]
            ln_weight_indi = ln_weight_indi[rand_ind]
        nsample_indi = np.shape(samps_indi)[0]
        
        prob = np.zeros((nsample_indi,nsample_popn))
        rand = np.random.rand(nsample_indi,nsample_popn)
        
        for k in range(nsample_popn):
            
            self.fitted_popn_model._update_model_popn(samps_popn[k,:])
            
            # get the grids of likelihoods for each parameter with population models
            prob_list = []
            for l,key in enumerate(self.fitted_popn_model.model_popn_components.keys()):
                prob_params = self.fitted_popn_model.model_popn_components[key].copy()

                if 'transform' not in self.fitted_popn_model.model_popn_components[key].keys():
                    stage1_samples = samps_indi[:,col_ind[l]]
                elif self.fitted_popn_model.model_popn_components[key]['transform'] == 'log_10':
                    # need to log10 the stage1 results values. The radial model and pdf distributions
                    # operate in the log space
                    stage1_samples = np.log10(samps_indi[:,col_ind[l]])
                else:
                    raise ValueError('Parameter transformation not implemented')

                prob_params['val'] = self.fitted_popn_model.model_popn.model_values[key][bin_order]

                # calculate the acceptance probability using the specified population distribution 'dist'
                prob_param = getattr(population_pdf, prob_params['dist'])(
                    stage1_samples,
                    prob_params,
                    self.fitted_popn_model.constants
                )
                #print(prob)
                prob_list.append(prob_param)

            # multiply between the prob of multiple parameters, and by the samples' own weights
            prob[:,k] = np.prod(prob_list, axis=0) * np.exp(ln_weight_indi) * np.exp(ln_weight_popn[k])
            
        # Rescale each column (each popn sample) such that the max acceptance prob in each column is 1
        col_max_prob = np.max(prob, axis=0)
        prob = prob/col_max_prob
            
        weighted_posterior_length = np.sum(prob > rand)
        weighted_posterior = np.zeros((weighted_posterior_length, len(fit.fitted_model.params)))
        for i,post_i in enumerate(samps_indi.T):
            post_tile = np.transpose(np.tile(post_i,(nsample_popn,1))) # replicate samples into 2D array
            weighted_posterior[:,i] = post_tile[np.where( prob > rand )]

        return weighted_posterior
        
    def weight_stage1_samples(self, use_weighted_popn_samples=True):
        self.weighted_stage1_samples = []
        for i,fit in enumerate(self.stage1_results.fit_list):
            print(i)
            weighted_posterior = self._weight_samples(
                fit, i, use_weighted_popn_samples=use_weighted_popn_samples
            )
            self.weighted_stage1_samples.append(weighted_posterior)
