import numpy as np
from astropy.convolution import convolve

from .utils import *

class model_popn(object):
    """ Builds the radial profiles of a galaxy, taking into account
    straight up spaxel-by-spaxel fitting or Voronoi binned spaxels

    Parameters
    ----------

    model_components : dict
        A dictionary containing information about the model you wish to
        generate.
        
    radius : array
        A 1D array of the (effective) galaxy-centric radii of all
        spaxels/voronoi bins
        
    vorbin_map : array - optional
        A 2D array containing digitized voronoi bin indices.
        if provided, model generated will consider voronoi binning,
        e.g. taking the mean stellar mass formed among constituent
        spaxels of a voronoi bin
        if not provided, model generated will be in spaxel by spaxel
        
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
    """

    def __init__(self, model_components, radius, vorbin_map=None,
                 PSF_kernel=None, pixel_size_kpc=None, padded_radius_grid=None):
        self.model_components = model_components
        self.radius = radius
        self.r_max = np.max(radius)
        self.vorbin_map = vorbin_map
        self.PSF_kernel = PSF_kernel
        self.pixel_size_kpc = pixel_size_kpc
        self.padded_radius_grid = padded_radius_grid
        
        # create output containers
        self.model_values = {}
        for key in self.model_components:
            self.model_values[key] = np.zeros(len(self.radius))
            
    def update(self, model_components):
        self.model_components = model_components
        # loop through each parameter in the model, update each one with
        # corresponding radial profiles
        for key in model_components:
            if 'model' in model_components[key]:
                profile_func = model_components[key]['model']
                self.model_values[key] = getattr(self,profile_func)(self.radius, model_components[key])
            else:
                # no radial profile model given, default as flat
                self.model_values[key] = self.flat(self.radius, model_components[key])
            
    def flat(self, r, param):
        return np.ones(len(r))*param["val"]
            
    def linear(self, r, param):
        return param["model_m"] * r + param["model_c"]
    
    def linear_max(self, r, param):
        """
        A version of a linear line where instead of providing the slope m, the
        y values at r=0 and r=max are given
        y0 = y value at r=0
        y_max = y value at r=r_max
        """
        return ((param["model_y_max"]-param["model_y0"])/self.r_max) * r + param["model_y0"]
    
    def Gaussian_centred(self, r, param):
        """
        A Gaussian with mu=0
        y0 = amplitude of gaussian at r=0
        radius_scale = sigma of the gaussian
        """
        return param["model_y0"]*np.exp(-0.5*(r/param["model_radius_scale"])**2)

    def Gaussian_centred_floor(self, r, param):
        """
        A Gaussian with mu=0 plus a constant
        y0 = amplitude of gaussian at r=0
        radius_scale = sigma of the gaussian
        y_inf = y value at r=infinity, i.e. the floor level
        """
        return ((param["model_y0"]-param["model_y_inf"])*np.exp(-0.5*(r/param["model_radius_scale"])**2) +
                        param["model_y_inf"])
    
    def Gaussian_centred_linear(self, r, param):
        """
        A Gaussian with mu=0 plus a linear function
        y0 = amplitude of gaussian at r=0
        radius_scale = sigma of the gaussian
        m = the slope of the linear component
        c = the y-intercept of the linear component
        """
        return ((param["model_y0"]-param["model_c"])*np.exp(-0.5*(r/param["model_radius_scale"])**2) +
                        param["model_m"]*r + param["model_c"])
    
    def logistic_floor(self, r, param):
        """
        A logistic curve plus a constant
        y0 = y value at r=0
        r_mid = translation factor, the radius at which y=(y0+y_inf)/2
        r_width = the width in radius between the 75th and 25th percentile
            y values. Controls the slope of the curve. Relates to the
            multiplication factor by k=(2*ln3)/r_width
        y_inf = y value at r=infinity
        """
        k = (2*np.log(3)) / param["model_r_width"]
        return ((param["model_y_inf"]-param["model_y0"])/(1+np.exp(-k*(r-param["model_r_mid"]))) + param["model_y0"])
    
    def sersic(self, r, param):
        """
        Sersic profile, in the form defined at R_eff
        y_eff = y vale at r=r_eff
        r_eff = effective radius
        n = sersic index
        Taken from IDL code in mpaw_sersicfunction.pro written by Milena M. Pawlik
        """
        b = (1.9992*param["model_n"])-0.3271
        return param["model_y_eff"]*np.exp( -b*((r/param["model_r_eff"])**(1/param["model_n"])-1) )
    
    def sersic_PSF(self, r, param):
        """
        Return the sersic mass profile convolved with PSF, averaged within each voronoi bin
        actual parameters to be varied are mu_eff, R_eff and n.
        Returns an 1D array the same size as the number of vorbins, in the order of the vorbin order
        model_log_mu_eff is in units of Msun/kpc^2
        """
        # get true sersic profile
        new_params = {
            "model_y_eff": 10**param["model_log_mu_eff"],
            "model_r_eff": param["model_r_eff"],
            "model_n": param["model_n"]
        }
        model_stellarmass_surface_density = self.sersic(self.padded_radius_grid, new_params)
        model_massformed = model_stellarmass_surface_density*(self.pixel_size_kpc**2)

        # convolve with PSF
        PSF_model_massformed = convolve(model_massformed, self.PSF_kernel)

        # crop to grid
        PSF_padding = int((np.shape(self.padded_radius_grid)[0] - np.shape(self.vorbin_map)[0])/2)
        PSF_model_massformed_cropped = PSF_model_massformed[PSF_padding:-PSF_padding, PSF_padding:-PSF_padding]

        # get the mean stellar mass in each vorbin, reorder to match vorbin order
        PSF_model_massformed_1D = [
            np.sum(PSF_model_massformed_cropped[self.vorbin_map == vorbini])/
            np.sum(self.vorbin_map == vorbini)
            for vorbini in range(int(len(self.radius)))
        ]

        # return value is logged!
        return np.log10(PSF_model_massformed_1D)
