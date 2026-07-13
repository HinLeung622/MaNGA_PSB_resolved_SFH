import numpy as np
import time
from scipy.stats import loguniform
from scipy.special import logsumexp

from copy import deepcopy

# reuse bagpipes' prior.py as prior transform
from bagpipes.fitting.prior import prior

from .model_popn import model_popn

class population_pdf(object):
    """ Models for how the population of parameters theta is distributed """
    
    def Gaussian(x, params, constants):
        """
        theta_i is normally distributed around the given mu with width sigma, returns
        the likelihood of x given the model, mu and sigma
        """
        return np.exp(-0.5*((x-params['val'])/params['sigma'])**2) / (constants['gauss']*params['sigma'])
    
class population_lnpdf(object):
    """ Models for how the population of parameters theta is distributed """
    
    def Gaussian(x, params, constants):
        """
        theta_i is normally distributed around the given mu with width sigma, returns
        the likelihood of x given the model, mu and sigma
        """
        return (-0.5*((x-params['val'])/params['sigma'])**2) - np.log(constants['gauss']*params['sigma'])

class fitted_popn_model(object):
    """ Contains a population model which is to be fitted to the non-hierchical posterior samples.

    Parameters
    ----------

    stage1_results : stage1_results object
        An object containing the non-hierarchical posterior samples from stage1
        of HBayes fitting. Also contains information about the radial distance,
        voronoi binning maps, PSF_kernel, etc.

    fit_instructions : dict
        A dictionary containing instructions on the kind of population model which
        should be fitted to the posterior samples.
    """
    
    def __init__(self, stage1_results, fit_instructions, time_calls=False):
        self.stage1_results = stage1_results
        self.fit_instructions = deepcopy(fit_instructions)
        self.model_popn_components = deepcopy(fit_instructions)
        self.time_calls = time_calls
        
        self.constants = {}
        self._set_constants()
        self._set_prior_factors()
        self._process_fit_instructions()
        
        self.prior = prior(self.limits, self.pdfs, self.hyper_params)
        self.model_popn = None
        # the number of tiles to make, equals to the number of samples in each vorbin/spaxel
        self.tile_no = self.stage1_results.limit_Nsamp
        
        if self.time_calls:
            self.times = np.zeros(1000)
            self.n_calls = 0
        
    def _set_constants(self):
        """ Calculate constant factors used in the lnlike function. """

        self.constants['gauss'] = np.sqrt(2*np.pi)
        
    def _set_prior_factors(self):
        self.prior_factors = {}
        ref_fit = self.stage1_results.fit_list[0]
        
        for key in self.model_popn_components:
                
            prior_pdf = ref_fit.fitted_model.pdfs[ref_fit.fitted_model.params.index(key)]
            
            if prior_pdf == 'uniform':
                self.prior_factors[key] = 1
                
            elif prior_pdf == 'log_10':
                lims = ref_fit.fitted_model.limits[ref_fit.fitted_model.params.index(key)]
                distribution = loguniform(lims[0], lims[1])
                self.prior_factors[key] = distribution.logpdf(self.stage1_results.values[key])
                
            else:
                raise ValueError('bagpipes prior shape not found.')
        
    def _process_fit_instructions(self):
        all_keys = []           # All keys in fit_instructions and subs
        all_vals = []           # All vals in fit_instructions and subs

        self.params = []        # Parameters to be fitted
        self.limits = []        # Limits for fitted parameter values
        self.pdfs = []          # Probability densities within lims
        self.hyper_params = []  # Hyperparameters of prior distributions
        self.mirror_pars = {}   # Params which mirror a fitted param

        # Flatten the input fit_instructions dictionary.
        for key in list(self.fit_instructions):
            if not isinstance(self.fit_instructions[key], dict):
                all_keys.append(key)
                all_vals.append(self.fit_instructions[key])

            else:
                for sub_key in list(self.fit_instructions[key]):
                    all_keys.append(key + "|" + sub_key)
                    all_vals.append(self.fit_instructions[key][sub_key])

        # Sort the resulting lists alphabetically by parameter name.
        indices = np.argsort(all_keys)
        all_vals = [all_vals[i] for i in indices]
        all_keys.sort()

        # Find parameters to be fitted and extract their priors.
        for i in range(len(all_vals)):
            if isinstance(all_vals[i], tuple):
                self.params.append(all_keys[i])
                self.limits.append(all_vals[i])  # Limits on prior.

                # Prior probability densities between these limits.
                prior_key = all_keys[i] + "_prior"
                if prior_key in list(all_keys):
                    self.pdfs.append(all_vals[all_keys.index(prior_key)])

                else:
                    self.pdfs.append("uniform")

                # Any hyper-parameters of these prior distributions.
                self.hyper_params.append({})
                for i in range(len(all_keys)):
                    if all_keys[i].startswith(prior_key + "_"):
                        hyp_key = all_keys[i][len(prior_key)+1:]
                        self.hyper_params[-1][hyp_key] = all_vals[i]

            # Find any parameters which mirror the value of a fit param.
            if all_vals[i] in all_keys:
                self.mirror_pars[all_keys[i]] = all_vals[i]

        # Find the dimensionality of the fit
        self.ndim = len(self.params)
        
    def _update_model_popn_components(self, param):
        """ Generates a model population object with the current parameters. """

        # Substitute values of fit params from param into model_comp.
        for i in range(len(self.params)):
            split = self.params[i].split("|")
            if len(split) == 1:
                self.model_popn_components[self.params[i]] = param[i]

            elif len(split) == 2:
                self.model_popn_components[split[0]][split[1]] = param[i]

        # Set any mirror params to the value of the relevant fit param.
        for key in list(self.mirror_pars):
            split_par = key.split("|")
            split_val = self.mirror_pars[key].split("|")
            fit_val = self.model_popn_components[split_val[0]][split_val[1]]
            self.model_popn_components[split_par[0]][split_par[1]] = fit_val
            
    def _update_model_popn(self, param):
        # Update the model_popn_components with the parameters from the sampler.
        self._update_model_popn_components(param)
        
        if self.model_popn is None:
            self.model_popn = model_popn(self.model_popn_components,
                                         radius=self.stage1_results.radius,
                                         vorbin_map=self.stage1_results.vorbin_map,
                                         PSF_kernel=self.stage1_results.PSF_kernel,
                                         pixel_size_kpc=self.stage1_results.pixel_size_kpc,
                                         padded_radius_grid=self.stage1_results.padded_radius_grid)

        self.model_popn.update(self.model_popn_components)
            
    def lnlike(self, x, ndim=0, nparam=0):
        """ Returns the log-likelihood for a given parameter vector. """
        
        if self.time_calls:
            time0 = time.time()
        
        self._update_model_popn(x)

        # get the grids of likelihoods for each parameter with population models
        lnprob_list = []
        for key in self.model_popn_components:
            prob_params = self.model_popn_components[key].copy()
            
            if 'transform' not in self.model_popn_components[key].keys():
                stage1_samples = self.stage1_results.values[key]
            elif self.model_popn_components[key]['transform'] == 'log_10':
                # need to log10 the stage1 results values. The radial model and pdf distributions
                # operate in the log space
                stage1_samples = np.log10(self.stage1_results.values[key])
            else:
                raise ValueError('Parameter transformation not implemented')
            
            if 'model' in prob_params.keys():
                # create a grid of model prediction values at the series of radial distances
                prob_params['val'] = np.tile(self.model_popn.model_values[key], (self.tile_no,1)).T
            # else:
                # if no radial profile model given, default as flat, i.e. single value for all distances
            
            # calculate the likelihood using the specified population distribution 'dist'
            #print(prob_params)
            #print(stage1_samples)
            lnprob = getattr(population_lnpdf, prob_params['dist'])(
                stage1_samples,
                prob_params,
                self.constants
            ) - self.prior_factors[key]
            lnprob_list.append(lnprob)
            
        # put things together
        pop_loglikelihood = np.sum(        # sum over vorbins (product)
            logsumexp(                     # sum over stage1 posterior samples
                np.sum(lnprob_list, axis=0) + self.stage1_results.ln_weight,         # sum over theta parameters
                b=self.stage1_results.grid_mask, axis=1
                ) - np.log(self.stage1_results.Nsamp_all)

            # log of sum of weights, using scipy.special.logsumexp. But this can be absorbed into the
            # proportionality sign
            #- logsumexp(post_ln_weight, axis=1)

            # constants that are common across all objects, not needed to calculate
            #- np.log10(2*np.pi) - np.log10(sigma_fburst) - np.log10(sigma_tburst)
        )
        
        # Return zero likelihood if lnlike = nan (something went wrong).
        if np.isnan(pop_loglikelihood):
            print("Bagpipes popn: lnlike was nan, replaced with zero probability.")
            return -9.99*10**99

        # Functionality for timing likelihood calls.
        if self.time_calls:
            self.times[self.n_calls] = time.time() - time0
            self.n_calls += 1

            if self.n_calls == 1000:
                self.n_calls = 0
                print("Mean likelihood call time:", np.mean(self.times))

        return pop_loglikelihood
