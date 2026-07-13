import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

from .utils import *

# collection of functions used when fitting the global
# stacked spectra

def fit_tripple_gaussian(fit, param_name, Nbins=40, plot=False, return_area_fracs=False):
    dist = fit.results['samples2d'][:,fit.fitted_model.params.index(param_name)]

    if 'ln_weight' not in fit.results.keys():
        # equal weighted posterior samples
        lims = (min(dist), max(dist))
        h, bins = np.histogram(dist, bins=Nbins, density=True)
    else:
        # weighted posterior samples
        weights = np.exp(fit.results['ln_weight'])
        lim_low = weighted_percentile(dist, weights, 0.005)
        lim_high = weighted_percentile(dist, weights, 0.995)
        lims = (lim_low, lim_high)
        bins = np.linspace(lim_low, lim_high, Nbins)
        h, _ = np.histogram(dist, weights=weights, bins=bins, density=True)

    bin_centres = (bins[1:]+bins[:-1])/2
    # fit triple gaussian
    triG_popt, pcov = curve_fit(triple_gaussian, bin_centres, h,
                                  bounds = ((0,min(dist),0,
                                             0,min(dist),0,
                                             0,min(dist),0),
                                            (np.inf,max(dist),np.inf,
                                             np.inf,max(dist),np.inf,
                                             np.inf,max(dist),np.inf)))
    print('triple gaussian:', triG_popt)
    
    # fit gaussian for uninformative prior
    G_popt, pcov = curve_fit(gaussian, bin_centres, h,
                                     bounds = ((0,min(dist),0),(np.inf,max(dist),np.inf)))
    print('single gaussian:', G_popt)
    
    if plot:
        plt.stairs(h,bins, color='royalblue')
        plt.plot(bin_centres, triple_gaussian(bin_centres, *triG_popt), color='k', lw=5)

        plt.plot(bin_centres, gaussian(bin_centres, triG_popt[0], triG_popt[1], triG_popt[2]), color='r')
        plt.plot(bin_centres, gaussian(bin_centres, triG_popt[3], triG_popt[4], triG_popt[5]), color='lime')
        plt.plot(bin_centres, gaussian(bin_centres, triG_popt[6], triG_popt[7], triG_popt[8]), color='cyan')

        plt.plot(bin_centres, gaussian(bin_centres, *G_popt), color='yellow', ls=':')

        plt.xlabel(param_name)
        plt.show()
        
    if return_area_fracs == False:
        return triG_popt, G_popt, lims
    
    else:
        # calculate fractional areas of each gaussian component
        area1 = np.trapz(gaussian(bin_centres, triG_popt[0], triG_popt[1], triG_popt[2]), bin_centres)
        area2 = np.trapz(gaussian(bin_centres, triG_popt[3], triG_popt[4], triG_popt[5]), bin_centres)
        area3 = np.trapz(gaussian(bin_centres, triG_popt[6], triG_popt[7], triG_popt[8]), bin_centres)
        area_dist = np.sum(h)*(bins[1]-bins[0])
        return triG_popt, G_popt, lims, np.array([area1, area2, area3])/area_dist
    
def get_MAP(fit, param_name, Nbins=40, plot=False):
    # find the maximum a posteriori estimate for the specified parameter
    dist = fit.results['samples2d'][:,fit.fitted_model.params.index(param_name)]
    
    if 'ln_weight' not in fit.results.keys():
        # equal weighted posterior samples
        lims = (min(dist), max(dist))
        h, bins = np.histogram(dist, bins=Nbins, density=True)
        bin_centres = (bins[1:] + bins[:-1])/2
        MAP_val = bin_centres[np.argmax(h)]
    else:
        # weighted posterior samples
        weights = np.exp(fit.results['ln_weight'])
        lim_low = weighted_percentile(dist, weights, 0.005)
        lim_high = weighted_percentile(dist, weights, 0.995)
        lims = (lim_low, lim_high)
        bins = np.linspace(lim_low, lim_high, Nbins)
        h, _ = np.histogram(dist, weights=weights, bins=bins, density=True)
        MAP_val = dist[np.argmax(weights)]

    if plot:
        plt.stairs(h,bins, color='royalblue')
        plt.axvline(MAP_val, color='r', ls='--')
        plt.xlabel(param_name)
        plt.show()
        
    return MAP_val

def fit_posterior_dists(fit, run_params, plot=True):
    priors_from_global = {}

    for param in run_params['params_posterior_prior']:
        triG_popt, G_popt, lims, frac_areas = fit_tripple_gaussian(fit, param, plot=plot, return_area_fracs=True)
        priors_from_global[param] = {
                'triple_gaussian_args': list(triG_popt),
                'gaussian_args': list(G_popt),
                'prior_lims': lims
            }
        if np.any(frac_areas>run_params['global']['reject_triple_gaussian_threshold']):
            priors_from_global[param]['triple_gaussian_args'] = None

    for param in run_params['params_fixed_MAP']:
        priors_from_global[param] = {'MAP':get_MAP(fit, param, plot=plot)}

    if 'burstage_prior_cap' in run_params.keys():
        if run_params['burstage_prior_cap']:
            # find the 84th percentile of the global fit's posterior burst age distribution
            for p in fit.fitted_model.params:
                if 'burstage' in p:
                    key = p
                    break
            priors_from_global[key] = {'val_84':np.percentile(fit.posterior.samples[key], 84)}
    
    return priors_from_global