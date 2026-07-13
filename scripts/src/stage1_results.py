import numpy as np
from scipy.special import logsumexp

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

class stage1_results(object):
    """
    A loader for the posterior samples from stage1 (individual spaxel/voronoi bin fitting)
    
    Parameters
    ----------

    ID : str
        string denoting the ID of the object (whole galaxy) to be loaded.

    radius : array
        A 1D array containing the radius distance from the galactic centre of each
        Voronoi bin or spaxel. If Voronoi bin is used, it is ordered as in
        vorbin_info. If spaxel by spaxell fitting, it is ordered as in spaxel_info.
        
    load_data_func : function
        The function used to load in data for each bagpipes fit
        
    vorbin_info : pandas Dataframe - optional
        A table holding the voronoi bin numbers, their runID and galIDs of the first
        stage.
        if provided, model generated will consider voronoi binning,
        e.g. taking the mean stellar mass formed among constituent
        spaxels of a voronoi bin

    vorbin_map : array - optional
        A 2D array containing digitized voronoi bin indices.
        
    spaxel_map : pandas Dataframe - optional
        A table holding the x and y coordinates of each spaxel, their runIDs and galIDs
        of the first stage.
        if provided, model generated will be in spaxel by spaxel
        
    PSF_kernel : array - optional
        A 2D array of the PSF kernel
        
    pixel_size_kpc : float - optional
        The size of each spatial pixel in kpc units
        
    padded_radius_grid : array - optional
        A 2D array that should be of size NxN where N=datacube width + 2xPSF_padding,
        holding radial distances from the galaxy's centre.
        When radial profiles convolved with PSF are calculated, the true profile
        is first calculated at all radial distances on this array, then the
        convolution runs over this grid with PSF_kernel. It is then sliced down to
        recover a 2D array with the dimensions of the datacube
        
    load_first_vorbin_only : bool - optional
        If False, the results for all voronoi bins will be loaded, ready for
        hierarchical fitting. If True, only the result of the first voronoi bin
        will be loaded, used for stage 3 fitting only.

    limit_Nsamp_by : bool - optional
        set Nsamp limit of the grid passed onto fitted_popn_model. options are:
        "min" - lowest sample count vorbin
        "max" - highest sample count vorbin
        "Nth lowest" - the Nth lowest sample count vorbin, starting from 1
        "Nth highest" - the Nth highest sample count vorbin, starting from 1
        "Nth percentile" - the sample count of the vorbin at the Nth percentile among all sample counts
    """
    
    def __init__(self, ID, radius, load_data_func, vorbin_info=None, vorbin_map=None, spaxel_info=None,
                 PSF_kernel=None, pixel_size_kpc=None, padded_radius_grid=None,
                 load_first_vorbin_only=False, limit_Nsamp_by='min'):
        self.ID = ID
        self.radius = radius
        self.load_data_func = load_data_func
        self.vorbin_info = vorbin_info
        self.vorbin_map = vorbin_map
        self.PSF_kernel = PSF_kernel
        self.pixel_size_kpc = pixel_size_kpc
        self.padded_radius_grid = padded_radius_grid
        self.load_first_vorbin_only = load_first_vorbin_only
        self.limit_Nsamp_by = limit_Nsamp_by
        
        # if vorbin_map is provided, radius is 1D and bagpipes posterior files must be loaded in the
        # order of accending vorbin to match the order given in self.radius
        # if vorbin_map is none, radius is the flattened version of a 2D array. Flattening follows
        # the convension of all of first row -> all of second row...
        # bagpipes posterior files must be loaded in the same order as the flattening
        # the provided galID must be a portion of the loaded bagpipes posterior files, meaning
        # the posterior file names must contain the provided galID
        
        if vorbin_info is not None:
            self.load_posterior_vorbin()
            self.parse_limit_Nsamp_by()
            self.make_grid_vorbin()

    def load_posterior_vorbin(self):
        # load in stage1 posterior files
        self.fit_list = []
        self.Nsamp_in_fits = []
        for i,row in self.vorbin_info.iterrows():
            runID = row['runID']
            galID = row['galID']

            galaxy = pipes.galaxy(galID, self.load_data_func, spectrum_exists=True, photometry_exists=False)

            fit = pipes.fit(galaxy, {}, run=runID)

            self.fit_list.append(fit)
            self.Nsamp_in_fits.append(len(fit.results['samples2d']))
            
            if self.load_first_vorbin_only:
                break

        self.Nsamp_in_fits = np.array(self.Nsamp_in_fits)

    def parse_limit_Nsamp_by(self):
        if self.limit_Nsamp_by == "min":
            self.limit_Nsamp = np.min(self.Nsamp_in_fits)
        elif self.limit_Nsamp_by == "max":
            self.limit_Nsamp = np.max(self.Nsamp_in_fits)
        else:
            N = int(self.limit_Nsamp_by.split('th')[0])
            if 'lowest' in self.limit_Nsamp_by:
                if N > len(self.Nsamp_in_fits):
                    raise ValueError("Nth lowest sample given exceeds the number of vorbin.")
                self.limit_Nsamp = np.sort(self.Nsamp_in_fits)[N-1]
            elif 'highest' in self.limit_Nsamp_by:
                if N > len(self.Nsamp_in_fits):
                    raise ValueError("Nth highest sample given exceeds the number of vorbin.")
                self.limit_Nsamp = np.sort(self.Nsamp_in_fits)[-N]
            elif 'percentile' in self.limit_Nsamp_by:
                if N > 100:
                    raise ValueError("Nth percentile value given > 100.")
                self.limit_Nsamp = int(np.percentile(self.Nsamp_in_fits, N))
            
    def make_grid_vorbin(self):
        # assemble the grids of posterior samples
        samples_shape = (len(self.vorbin_info),self.limit_Nsamp)
        self.values = {}
        for param in self.fit_list[0].fitted_model.params:
            self.values[param] = np.zeros(samples_shape)
            
        self.ln_weight = np.ones(samples_shape) * np.log(1/samples_shape[1])
        self.Nsamp_all = np.zeros(samples_shape[0]).astype('int')
            
        for i,fit in enumerate(self.fit_list):

            # check if number of samples equal, exceed or lower than self.limit_Nsamp
            if self.Nsamp_in_fits[i] == self.limit_Nsamp:
                # equal, no need to do anything
                self.Nsamp_all[i] = self.Nsamp_in_fits[i]
                for j,param in enumerate(self.values.keys()):
                    self.values[param][i,:] = fit.results['samples2d'][:,j]

                if 'ln_weight' in fit.results.keys():
                    ln_weight_val = fit.results['ln_weight'] - logsumexp(fit.results['ln_weight'])
                    self.ln_weight[i,:] = ln_weight_val

            elif self.Nsamp_in_fits[i] > self.limit_Nsamp:
                # random sample for required number of samples
                rand_ind = np.random.choice(len(fit.results['samples2d']), self.limit_Nsamp, replace=False)
                self.Nsamp_all[i] = self.limit_Nsamp

                for j,param in enumerate(self.values.keys()):
                    self.values[param][i,:] = fit.results['samples2d'][rand_ind,j]
                    
                if 'ln_weight' in fit.results.keys():
                    self.ln_weight[i,:] = (fit.results['ln_weight'][rand_ind] -
                                        logsumexp(fit.results['ln_weight'][rand_ind]))
                    
            elif self.Nsamp_in_fits[i] < self.limit_Nsamp:
                # pad the grid with nans when the vorbin's Nsamp is lower than the size of the grid
                pad_size = self.limit_Nsamp - self.Nsamp_in_fits[i]
                self.Nsamp_all[i] = self.Nsamp_in_fits[i]
                for j,param in enumerate(self.values.keys()):
                    self.values[param][i,:] = np.pad(fit.results['samples2d'][:,j], (0, pad_size), constant_values=np.nan)

                if 'ln_weight' in fit.results.keys():
                    ln_weight_val = fit.results['ln_weight'] - logsumexp(fit.results['ln_weight'])
                    self.ln_weight[i,:] = np.pad(ln_weight_val, (0, pad_size), constant_values=np.nan)

        # make grid of weights acting as masks to remove the nan entries when using logsumexp in
        # fitted_popn_model.lnlike
        if self.limit_Nsamp_by == 'min':
            self.grid_mask = 1
        else:
            self.grid_mask = np.zeros(samples_shape)
            for i,Nsamp in enumerate(self.Nsamp_all):
                self.grid_mask[i, :Nsamp] = 1
