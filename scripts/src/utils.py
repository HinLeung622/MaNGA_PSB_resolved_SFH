import numpy as np
import os
from scipy.stats import norm
from astropy.io import fits
from astropy.cosmology import FlatLambdaCDM
cosmo = FlatLambdaCDM(H0=70., Om0=0.3)
from astropy.convolution import Gaussian2DKernel
import json

from . import fitting_MaNGA

# general utility functions

def correct_to_tuple(arg):
    if type(arg) is list:
        return tuple(arg)
    else:
        return arg

def get_fit_instructions(run_params):
    """ Set up the desired fit_instructions dictionary. """
    dust = {}
    dust["type"] = run_params['dust_type']
    dust["eta"] = correct_to_tuple(run_params['eta'])
    dust["Av"] = (0., 2.0)
    if run_params['dust_type'] == "CF00":
        dust["n"] = 0.7
    
    # not using nebular component, masking EM lines
    
    psb = {}
    if run_params['SFHcomp'] == 'psb_wild2020':
        psb["age"] = (4, 14.)                     # Vary age between 4 Myr and 14 Gyr. In practice
                                              # the code automatically limits this to the age of
                                              # the Universe at the observed redshift.
        psb["tau"] = (0.3, 10.)                   # Vary tau between 300 Myr and 10 Gyr
        psb["massformed"] = (6, 13)              # vary log_10(M*/M_solar) between 1 and 15
        
        psb["burstage"] = correct_to_tuple(run_params['burstage']) # age of burst from 0 to 2Gyr
        psb["alpha"] = (0.01,1000)               # decline of burst
        psb["alpha_prior"] = "log_10"
        psb["beta"] = 250.                    # rise of burst: fixed
        psb["fburst"] = (0,1)
    elif run_params['SFHcomp'] == 'psb_twin':
        psb["age"] = (4, 14.)                     # Vary age between 4 Myr and 14 Gyr. In practice
                                              # the code automatically limits this to the age of
                                              # the Universe at the observed redshift.
        psb["alpha1"] = (0.01,5)
        psb["alpha1_prior"] = "log_10"
        psb["beta1"] = 1000
        psb["massformed"] = (6, 13)              # vary log_10(M*/M_solar) between 1 and 15
    
        psb["burstage"] = correct_to_tuple(run_params['burstage'])   # age of burst from 0 to 2Gyr
        psb["alpha2"] = (0.01,1000)               # decline of burst
        psb["alpha2_prior"] = "log_10"
        psb["beta2"] = 250.                    # rise of burst: fixed
        psb["fburst"] = (0,1)
        
    if run_params['ceh'] == 'delta':
        psb["metallicity_type"] = 'delta'
        psb["metallicity"] = correct_to_tuple(run_params['zmet_lims'])
        if run_params['zmet_prior'] is not None:
            psb["metallicity_prior"] = run_params['zmet_prior']
    elif run_params['ceh'] == 'psb_two_step':
        psb["metallicity_type"] = "psb_two_step"
        psb["metallicity_old"] = correct_to_tuple(run_params['zmet_lims'])
        psb["metallicity_burst"] = correct_to_tuple(run_params['zmet_lims'])
        psb["metallicity_scatter"] = "delta"
        if run_params['zmet_prior'] is not None:
            psb["metallicity_old_prior"] = run_params['zmet_prior']
            psb["metallicity_burst_prior"] = run_params['zmet_prior']
    elif run_params['ceh'] == 'two_step':
        psb["metallicity_type"] = "two_step"
        psb["metallicity_old"] = correct_to_tuple(run_params['zmet_lims'])
        psb["metallicity_new"] = correct_to_tuple(run_params['zmet_lims'])
        psb["metallicity_step_age"] = (0,8)
        psb["metallicity_scatter"] = "delta"
        if run_params['zmet_prior'] is not None:
            psb["metallicity_old_prior"] = run_params['zmet_prior']
            psb["metallicity_new_prior"] = run_params['zmet_prior']
    
    noise = {}
    noise["scaling"] = (0.1, 10.)
    noise["scaling_prior"] = "log_10"
    if run_params['GP'] == False:
        noise["type"] = "white_scaled"
    else:
        if run_params['GPtype'] == 'GP_SHOTerm' or run_params['GPtype'] == 'GP_SHOTerm2':
            noise["period"] = correct_to_tuple(run_params['SHOTerm_period_prior'])
            noise["period_prior"] = "log_10"
            noise["Q"] = 0.49
            noise["norm"] = correct_to_tuple(run_params['SHOTerm_norm_prior'])
            noise["norm_prior"] = "log_10"
        elif run_params['GPtype'] == 'GP_exp_squared':
            noise["length"] = (0.01, 10.)
            noise["length_prior"] = "log_10"
            noise["norm"] = (0.01, 1.)
            noise["norm_prior"] = "log_10"
        noise["type"] = run_params['GPtype']
    
    fit_instructions = {}
    fit_instructions["dust"] = dust
    fit_instructions[run_params['SFHcomp']] = psb
    fit_instructions["noise"] = noise
    fit_instructions["t_bc"] = 0.01
    fit_instructions["veldisp"] = (40., 4000.)
    fit_instructions["veldisp_prior"] = "log_10"
    fit_instructions['redshift'] = (run_params['input_z']-0.2*run_params['input_z'],
                                    run_params['input_z']+0.2*run_params['input_z'])
    
    return fit_instructions
    
def log_start(runID, galID, fit_params):
    log = []
    
    # check if log already exists, if yes, load it in
    if runID in os.listdir('pipes/logs'):
        if galID+'_logs.json' in os.listdir('pipes/logs/'+runID):
            a_file = open('pipes/logs/'+runID+'/'+galID + '_logs.json', "r")
            log = json.load(a_file)
            a_file.close()
            
    # create new folders if needed
    if 'logs' not in os.listdir('pipes'):
        os.mkdir('pipes/logs')
    if runID not in os.listdir('pipes/logs'):
        os.mkdir('pipes/logs/'+runID)
            
    write_dict = fit_params.copy()
    write_dict['status'] = 'running'
    log.append(write_dict)
    
    # save log
    a_file = open('pipes/logs/'+runID+'/'+galID + '_logs.json', "w")
    json.dump(log, a_file, indent=4)
    a_file.close()
    
def log_end(runID, galID, fit_params, post_sample_count, decision):
    # decision can be "done", "restart with higher nlive" or "continue with higher Neff"
    try:
        a_file = open('pipes/logs/'+runID+'/'+galID + '_logs.json', "r")
        log = json.load(a_file)
        a_file.close()
    except FileNotFoundError:
        raise FileNotFoundError("Existing log file not found, cannot write end log to it.")
        
    # check if the last entry is identical to the function input
    for key in log[-1].keys():
        if key != 'status' and key in fit_params.keys():
            if log[-1][key] != fit_params[key]:
                print(f'log file mismatch found in key {key}!')
    
    log[-1]['status'] = 'done'
    log[-1]['post_sample_count'] = post_sample_count
    log[-1]['decision'] = decision
    
    # save log
    a_file = open('pipes/logs/'+runID+'/'+galID + '_logs.json', "w")
    json.dump(log, a_file, indent=4)
    a_file.close()

def weighted_percentile(data, weights, perc):
    """
    perc : percentile in [0-1]!
    """
    ix = np.argsort(data)
    data = data[ix] # sort data
    weights = weights[ix] # sort weights
    cdf = (np.cumsum(weights) - 0.5 * weights) / np.sum(weights) # 'like' a CDF function
    return np.interp(perc, cdf, data)
    
def gen_runID_galID_table(vorbin_info, run_params, avoid_longer=False):
    # generate a dictionary to keep track of which vorbins are fitted with which nlive settings
    bp_file_runID = []
    bp_file_galID = []
    bp_nlive = []

    # detect runIDs with different n_lives
    posterior_folders = os.listdir('pipes/posterior')
    n_lives = {}
    for fi in posterior_folders:
        if run_params['runID_prefix']+'_individual' in fi:
            if avoid_longer:
                if 'longer' in fi:
                    continue
            if 'nlive' in fi:
                n_lives[fi] = int(fi.split('nlive')[1])
            elif 'longer' in fi:
                n_lives[fi] = 'longer'
            else:
                n_lives[fi] = run_params['individual']['n_live_init']

    for vorbini in range(len(vorbin_info)):
        galID = run_params['galaxy_ID'] + f'_vorbin{vorbini}'

        found_n_lives = {}
        for fi in n_lives.keys():
            if galID + '.h5' in os.listdir('pipes/posterior/'+fi):
                found_n_lives[fi] = n_lives[fi]

        if len(found_n_lives) > 0:
            if 'longer' in found_n_lives.values():
                runID = list(found_n_lives.keys())[found_n_lives.values() == 'longer']
                n_live = 'longer'
            else:
                runID = list(found_n_lives.keys())[np.argmax(found_n_lives.values())]
                n_live = int(np.max(list(found_n_lives.values())))
    
            bp_file_runID.append(runID)
            bp_file_galID.append(galID)
            bp_nlive.append(n_live)
        else:
            bp_file_runID.append(None)
            bp_file_galID.append(None)
            bp_nlive.append(None)
        
    vorbin_info['runID'] = bp_file_runID
    vorbin_info['galID'] = bp_file_galID
    vorbin_info['n_live'] = bp_nlive
    
    return vorbin_info
    
def check_if_plot_needed(galID, runID, diagnostic_plot_choice):
    
    needed = False
    if 'spec' in diagnostic_plot_choice and galID+'_fit.pdf' not in os.listdir('pipes/plots/'+runID):
        needed = True
    if 'combined_sfh' in diagnostic_plot_choice and galID+'_combined_sfh.pdf' not in os.listdir('pipes/plots/'+runID):
        needed = True
    if 'corner' in diagnostic_plot_choice and galID+'_corner.pdf' not in os.listdir('pipes/plots/'+runID):
        needed = True
        
    return needed
    
def make_diagnostic_plots(fit, diagnostic_plot_choice):
    # create folder if not already exists
    if fit.run not in os.listdir("pipes/plots"):
        os.mkdir("pipes/plots/" + fit.run)

    if 'spec' in diagnostic_plot_choice and fit.galaxy.ID+'_fit.pdf' not in os.listdir('pipes/plots/'+fit.run):
        fitting_MaNGA.plot_spec(fit, "pipes/plots/" + fit.run + "/" + fit.galaxy.ID + "_fit.pdf",
                  save=True, save_aq=False, plot_red_phot=False)
        
    if 'combined_sfh' in diagnostic_plot_choice and fit.galaxy.ID+'_combined_sfh.pdf' not in os.listdir('pipes/plots/'+fit.run):
        fitting_MaNGA.plot_sfh(fit, save=True, plot_mean=True, ninty_region=True, samples=10)
        
    if 'corner' in diagnostic_plot_choice and fit.galaxy.ID+'_corner.pdf' not in os.listdir('pipes/plots/'+fit.run):
        fit.plot_corner(save=True, show=False)

def vorbin_to_IFU_mask(vorbinID, vorbin_map):
    return vorbin_map == vorbinID

def triple_gaussian(x, A1, mu1, sigma1, A2, mu2, sigma2, A3, mu3, sigma3):
    constant = np.sqrt(2*np.pi)
    norm1 = np.exp(-0.5*((x-mu1)/sigma1)**2) / (constant*sigma1)
    norm2 = np.exp(-0.5*((x-mu2)/sigma2)**2) / (constant*sigma2)
    norm3 = np.exp(-0.5*((x-mu3)/sigma3)**2) / (constant*sigma3)
    return A1*norm1 + A2*norm2 + A3*norm3

def gaussian(x, A, mu, sigma):
    return A*norm.pdf(x, loc=mu, scale=sigma)
    
#### hot swap samples in a bagpipes.fit.posterior object, used after weighting samples from stage 1
def hot_swap_samples(fit, new_samples):
    # repeating procedures in bagpipes.fitting.fit.py
    fit.results['samples2d'] = new_samples
    fit.results["lnlike"] = np.nan
    fit.results["lnz"] = np.nan
    fit.results["lnz_err"] = np.nan
    fit.results["median"] = np.median(new_samples, axis=0)
    fit.results["conf_int"] = np.percentile(new_samples,
                                             (16, 84), axis=0)

    # repeating procedures in bagpipes.fitting.posterior.py
    fit.posterior.samples2d = new_samples

    # If fewer than n_samples exist in posterior, reduce n_samples
    if fit.posterior.samples2d.shape[0] < fit.posterior.n_samples:
        fit.posterior.n_samples = fit.posterior.samples2d.shape[0]

    # Randomly choose points to generate posterior quantities
    fit.posterior.indices = np.random.choice(fit.posterior.samples2d.shape[0],
                                             size=fit.posterior.n_samples, replace=False)

    fit.posterior.samples = {}
    dirichlet_comps = []
    # Add 1D posteriors for fitted params to the samples dictionary
    for i in range(fit.posterior.fitted_model.ndim):
        param_name = fit.posterior.fitted_model.params[i]

        if "dirichlet" in param_name:
            dirichlet_comps.append(param_name.split(":")[0])

        fit.posterior.samples[param_name] = fit.posterior.samples2d[fit.posterior.indices, i]

    fit.posterior.get_dirichlet_tx(dirichlet_comps)

    fit.posterior.get_basic_quantities()

#### PSF functions

def locate_vorbin_edges(vorbin_map):
    # finds the minimum and maximum of x and y axes of the region that have been included in vorbins
    # unbinned regions are marked with -1, otherwise with 0 or above integers
    sum_x = np.sum(vorbin_map>-1, axis=0)
    min_x_pix = np.where(sum_x)[0][0]
    max_x_pix = np.where(sum_x)[0][-1]
    sum_y = np.sum(vorbin_map>-1, axis=1)
    min_y_pix = np.where(sum_y)[0][0]
    max_y_pix = np.where(sum_y)[0][-1]
    return min_x_pix, max_x_pix, min_y_pix, max_y_pix

def index_with_padding(data, edges, padding):
    # slices the data array using edges, keeping a rim within the sliced data the width of padding
    (ysize, xsize) = np.shape(data)
    x_min_ind = edges[0]-padding
    x_max_ind = edges[1]+padding
    y_min_ind = edges[2]-padding
    y_max_ind = edges[3]+padding
    # check if any of the padded edges exceed the data's margins
    if x_min_ind<0 or y_min_ind<0 or x_max_ind>=xsize or y_max_ind>=ysize:
        raise ValueError('Padded index is outside the margin of the given data grid!')
    
    return data[y_min_ind:y_max_ind+1, x_min_ind:x_max_ind+1]

class PSF_loader(object):
    """ object used to calculate PSF kernels, make padded radius grids, etc
    """

    def __init__(self, run_params=None, plateifu=None, vorbin_dir=None, z=0):
        if run_params is None:
            self.plateifu = plateifu
            self.vorbin_dir = vorbin_dir
            self.z = z
        else:
            self.run_params = run_params
            self.plateifu = run_params['plateifu']
            self.vorbin_dir = run_params['vorbin_dir']
            self.z = run_params['input_z']
            
        self.vorbin_hdul = fits.open(self.vorbin_dir+'/manga-'+self.plateifu+'-BINNEDCUBE.fits')
        self.vorbin_map = self.vorbin_hdul['BINID'].data
        self.radius_grid = self.vorbin_hdul['SPX_ELLCOO_KPC'].data
        self.extended_radius_grid = self.vorbin_hdul['EXTENDED_SPX_ELLCOO_KPC'].data
        self.vorbin_hdul.close()
        
        # PSF constants
        self.pixel_size_arcsec = 0.5 # fixed for all datacubes
        self.PSF_FWHM_arcsec = self.vorbin_hdul[0].header['RFWHM'] # arcsec, from SDSS r band
        self.make_PSF()
        self.make_padded_radius()

    def make_PSF(self):
        self.pixel_size_kpc = (self.pixel_size_arcsec*1/cosmo.arcsec_per_kpc_proper(self.z)).value

        # PSF
        self.PSF_FWHM_pixels = self.PSF_FWHM_arcsec/self.pixel_size_arcsec
        self.PSF_sigma_pixels = self.PSF_FWHM_pixels/2.355
        print(f'PSF is modelled as a 2D Gaussian with sigma {self.PSF_sigma_pixels} pixels wide')

        # extra number of pixels to create mock spec for such that PSF will be properly convolved
        self.PSF_padding = int(np.ceil(1.5*self.PSF_FWHM_pixels))
        print(f'PSF padding is {self.PSF_padding} pixels wide')
        self.PSF_kernel = Gaussian2DKernel(x_stddev=self.PSF_sigma_pixels, x_size=self.PSF_padding*2+1)
        
    def make_padded_radius(self):
        vorbin_edges = locate_vorbin_edges(self.vorbin_map)

        self.cropped_vorbin_map = self.vorbin_map[vorbin_edges[2]:vorbin_edges[3]+1,
                                                  vorbin_edges[0]:vorbin_edges[1]+1]

        # add padding x 1 to all edge coordinates since the radius grid to be passed later is extended
        vorbin_edges_ = tuple([vei + self.PSF_padding for vei in vorbin_edges])
        self.padded_radius = index_with_padding(self.extended_radius_grid, vorbin_edges_, self.PSF_padding)
