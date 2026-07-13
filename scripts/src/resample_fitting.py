import numpy as np
import time
from scipy.stats import loguniform

from copy import deepcopy

# nautilus powered bagpipes
import sys
sys.path.append('../..')
import bagpipes as pipes
pipes.config.R_spec = 4340
# add 2 step metallicity
from code_bits.add_ceh_funcs import *
# add SHOTerm GP noise
from code_bits.add_GP_SHOTerm import *
# add Vivienne's 2007 dust model
from code_bits.add_VW07_dust import *
# add non-equal weight posterior samples support for fitting handling
from code_bits.add_nautilus_inputs import *
# add importance sampling code
from code_bits.add_custom_priors_IS import *

from bagpipes.fitting.prior import prior
from bagpipes.fitting import fit,posterior
from bagpipes.fitting import fitted_model

from .fitted_popn_model import population_pdf

"""
derive two new classes from base bagpipes infrastructure:
1. fitting.fitted_model => fitting.fitted_resample_model
2. fitting.fit => fitting.fit_resample
"""

class fitted_resample_model(fitted_model):
    """ Contains a model which is to be fitted to observational data.
    Child of bagpipes.fitting.fitted_model

    Parameters
    ----------

    galaxy : bagpipes.galaxy
        A galaxy object containing the photomeric and/or spectroscopic
        data you wish to fit.

    fit_instructions : dict
        A dictionary containing instructions on the kind of model which
        should be fitted to the data.
        
    fit_popn : object
        The fitted object from the hierarchical stage, containing the
        fitted posterior samples and the population model's structure.
        
    popn_index : int
        The index of this spectrum within the population model's outputs.
        Mainly used by the functions that convolve with PSF, e.g. stellar
        mass.

    time_calls : bool - optional
        Whether to print information on the average time taken for
        likelihood calls.
    """
    
    def __init__(self, galaxy, fit_instructions, fit_popn, popn_index, time_calls=False):

        self.galaxy = galaxy
        self.fit_instructions = deepcopy(fit_instructions)
        self.model_components = deepcopy(fit_instructions)
        self.fit_popn = fit_popn
        self.popn_index = popn_index
        self.time_calls = time_calls

        self._set_constants()
        self._process_fit_instructions()

        self.prior = prior(self.limits, self.pdfs, self.hyper_params)
        self.model_galaxy = None
        
        self._set_popn_mu()
        self._set_popn_sigma()
        self._set_prior_dist()

        if self.time_calls:
            self.times = np.zeros(1000)
            self.n_calls = 0
            
    def _set_constants(self):
        """ Calculate constant factors used in the lnlike function. """

        if self.galaxy.photometry_exists:
            log_error_factors = np.log(2*np.pi*self.galaxy.photometry[:, 2]**2)
            self.K_phot = -0.5*np.sum(log_error_factors)
            self.inv_sigma_sq_phot = 1./self.galaxy.photometry[:, 2]**2

        if self.galaxy.index_list is not None:
            log_error_factors = np.log(2*np.pi*self.galaxy.indices[:, 1]**2)
            self.K_ind = -0.5*np.sum(log_error_factors)
            self.inv_sigma_sq_ind = 1./self.galaxy.indices[:, 1]**2
            
        self.constants = {'gauss': np.sqrt(2*np.pi)}
    
    def _set_popn_mu(self):
        # create dictionary to hold all the popn model values at radius_i, for all posterior samples
        self.popn_mu = {}
        for param in self.fit_popn.fit_instructions.keys():
            self.popn_mu[param] = []
        
        # loop through all fit_popn samples to get the radial profiles of all parameters
        for i in range(len(self.fit_popn.results["samples2d"])):
            # update model_popn with each set of posterior samples
            self.fit_popn.fitted_popn_model._update_model_popn(self.fit_popn.results["samples2d"][i,:])
            # extract the popn model value at radius_i
            model_values = self.fit_popn.fitted_popn_model.model_popn.model_values
            # index the correct voronoi bin/spaxel using self.popn_index
            [self.popn_mu[k].append(model_values[k][self.popn_index]) for k in self.popn_mu.keys()]
            
        # change lists to numpy arrays
        for param in self.popn_mu.keys():
            self.popn_mu[param] = np.array(self.popn_mu[param])
            
        #print(self.popn_mu)
        
    def _set_popn_sigma(self):
        # create dictionary to hold all the popn model sigmas, for all posterior samples
        self.popn_sigma = {}
        for param in self.fit_popn.fit_instructions.keys():
            sigma_index = self.fit_popn.fitted_popn_model.params.index(param+'|sigma')
            self.popn_sigma[param] = self.fit_popn.results["samples2d"][:,sigma_index]
            
        #print(self.popn_sigma)
        
    def _set_prior_dist(self):
        # create a dictionary to hold the pdf objects for the priors of stage 1.
        # these are the non-uniform priors e.g. log10
        self.prior_dist = {}
        ref_fit = self.fit_popn.stage1_results.fit_list[0]
        
        for key in self.popn_mu:
                
            prior_pdf = ref_fit.fitted_model.pdfs[ref_fit.fitted_model.params.index(key)]
            
            if prior_pdf == 'uniform':
                pass
                
            elif prior_pdf == 'log_10':
                lims = ref_fit.fitted_model.limits[ref_fit.fitted_model.params.index(key)]
                self.prior_dist[key] = loguniform(lims[0], lims[1])
                
            else:
                raise ValueError('bagpipes prior shape not found.')
                
        #print(self.prior_dist)
        
    def _lnlike_popn_weight(self):
        # the weights from the popn model posterior samples
        prob_list = []
        prior_factor_list = []
        for key in self.popn_mu.keys():
            if ':' in key:
                model_comp_val = self.model_components[key.split(':')[0]][key.split(':')[1]]
            else:
                model_comp_val = self.model_components[key]
            
            prob_params = {}
            
            if 'transform' not in self.fit_popn.fit_instructions[key].keys():
                transformed_model_comp_val = model_comp_val
            elif self.fit_popn.fit_instructions[key]['transform'] == 'log_10':
                # need to log10 the stage1 results values. The radial model and pdf distributions
                # operate in the log space
                transformed_model_comp_val = np.log10(model_comp_val)
            else:
                raise ValueError('Parameter transformation not implemented')
            
            # popn model predictions at radius_i
            prob_params['val'] = self.popn_mu[key]
            
            # popn model sigmas
            prob_params['sigma'] = self.popn_sigma[key]
            
            # popn model distribution (e.g. gaussian)
            prob_params['dist'] = self.fit_popn.fit_instructions[key]['dist']
            
            # calculate the likelihood using the specified population distribution 'dist'
            #print(prob_params)
            prob = getattr(population_pdf, prob_params['dist'])(
                transformed_model_comp_val,
                prob_params,
                self.constants
            )
            prob_list.append(prob)
            
            # prior factors
            if key in self.prior_dist.keys():
                prior_factor_list.append(self.prior_dist[key].pdf(model_comp_val))
            #print(prob)
            
        # putting back together
        popn_weight = np.log(np.mean(np.prod(prob_list, axis=0)) / np.prod(prior_factor_list))
        return popn_weight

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

        ######### add weights from the population model
        lnlike += self._lnlike_popn_weight()

        # Return zero likelihood if lnlike = nan (something went wrong).
        if np.isnan(lnlike):
            print("Bagpipes: lnlike was nan, replaced with zero probability.")
            return -9.99*10**99

        # Functionality for timing likelihood calls.
        if self.time_calls:
            self.times[fitted_model.n_calls] = time.time() - time0
            self.n_calls += 1

            if self.n_calls == 1000:
                self.n_calls = 0
                print("Mean likelihood call time:", np.mean(self.times))

        return lnlike

class fit_resample(fit):
    """
    Top-level class for fitting models to observational data.

    Interfaces with MultiNest or nautilus to sample from the posterior
    distribution of a fitted_model object. Performs loading and saving of
    results.
    
    Child of bagpipes.fitting.fit

    Parameters
    ----------
    galaxy : bagpipes.galaxy
        A galaxy object containing the photomeric and/or spectroscopic
        data you wish to fit.

    fit_instructions : dict
        A dictionary containing instructions on the kind of model which
        should be fitted to the data.
        
    fit_popn : object
        The fitted object from the hierarchical stage, containing the
        fitted posterior samples and the population model's structure.
        
    popn_index : int
        The index of this spectrum within the population model's outputs.
        Mainly used by the functions that convolve with PSF, e.g. stellar
        mass.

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

    def __init__(self, galaxy, fit_instructions, fit_popn, popn_index,
                 run=".", time_calls=False,
                 n_posterior=500):

        self.run = run
        self.galaxy = galaxy
        self.fit_instructions = deepcopy(fit_instructions)
        self.fit_popn = fit_popn
        self.popn_index = popn_index
        self.n_posterior = n_posterior

        # Set up the directory structure for saving outputs.
        if rank == 0:
            utils.make_dirs(run=run)

        # The base name for output files.
        self.fname = "pipes/posterior/" + run + "/" + self.galaxy.ID + "_"

        # A dictionary containing properties of the model to be saved.
        self.results = {}

        # If a posterior file already exists load it.
        if os.path.exists(self.fname[:-1] + ".h5"):
            file = h5py.File(self.fname[:-1] + ".h5", "r")

            self.posterior = posterior(self.galaxy, run=run,
                                       n_samples=n_posterior)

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
        self.fitted_model = fitted_resample_model(
            galaxy, self.fit_instructions, self.fit_popn, self.popn_index,
            time_calls=time_calls
        )
   
pipes.fitting.fitted_resample_model = fitted_resample_model
pipes.fitting.fit_resample = fit_resample
