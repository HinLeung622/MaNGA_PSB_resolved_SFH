import numpy as np
from astropy.io import fits
import pandas as pd
from PyAstronomy import pyasl
import os

class vorbin_loader(object):
    """ Bundles of setup functions used when fitting with Bagpipes.

    Parameters
    ----------

    skylines_path : str
        Path to the place where "skyline.txt" is stored
    run_params : dict
        Dictionary that contains the fitting configs
    data : str or bagpipes.model_galaxy object
        only passed if not passing run_params
        if str: Path to the place where the data (in .csv)
        is loaded in
        if object: A mock bagpipes galaxy with a galaxy.spectrum
        array used as the input spectrum to be fitted
    z : float
        only passed if not passing run_params, observed
        redshift of the (mock) galaxy, used to scale rest-frame
        masks and spectral limits
    binby: int
        only passed if not passing run_params, default 1
        binby N = to bin input spectrum by every N bins, reducing
        the spectral resolution by N folds
    sky_masking : bool
        whether to include skyline masks or not
    full : bool
        if full == False: limits to MILES range (max 7500 in
        rest-frame)
    """
    def __init__(self, skylines_path, run_params=None, plateifu=None, global_dir=None, vorbin_dir=None,
                 z=0, binby=1, sky_masking=True,
                 full=True):
        self.skylines_path = skylines_path
        if run_params is None:
            self.plateifu = plateifu
            self.global_dir = global_dir
            self.vorbin_dir = vorbin_dir
            self.z = z
            self.binby = binby
            self.extra_masking = False
        else:
            self.run_params = run_params
            self.plateifu = run_params['plateifu']
            self.global_dir = run_params['global_dir']
            self.vorbin_dir = run_params['vorbin_dir']
            self.z = run_params['input_z']
            self.binby = run_params['bin_by']
            self.extra_masking = True
        self.sky_masking = sky_masking
        self.full = full
        # OII, OII, NeIII, Hdelta, Hgamma, Hbeta, OIII, OIII, OI, ? : in vaccuum
        self.mask_em_vals = [3727.092,3729.875,3870.,4102.892,
                             4341.692,4862.683,4960.295,5008.24,
                             6302.046, 6918.6]
        # these are in air
        self.mask_NaD_range = [5885, 5904]
        # doublet
        self.mask_SII_range = [6705.17, 6744.2]
        # Halpha + NII
        self.mask_Halpha_range = [6539.849, 6595.2784]
        self.load_sky()
        
        #self.DRPcube = marvin.tools.Cube(filename=self.DRPcube_dir+'/manga-'+self.plateifu+'-LOGCUBE.fits.gz')
        self.vorbin_hdul = fits.open(self.vorbin_dir+'/manga-'+self.plateifu+'-BINNEDCUBE.fits')
        self.wave = self.vorbin_hdul['WAVE'].data
        self.vorbin_flux = self.vorbin_hdul['FLUX'].data
        self.vorbin_ivar = self.vorbin_hdul['IVAR'].data
        self.vorbin_binID = self.vorbin_hdul['BINID'].data
        self.vorbin_hdul.close()
        
        # PSF constants
        self.pixel_size_arcsec = 0.5 # fixed for all datacubes
        self.PSF_FWHM_arcsec = 2.54 # arcsec, constant for all MaNGA observations
        
    def bin(self, spectrum, binn):
        """ Bins up two or three column spectral data by a specified factor. """
    
        binn = int(binn)
        nbins = len(spectrum)/binn
        binspec = np.zeros((int(nbins), spectrum.shape[1]))
    
        for i in range(binspec.shape[0]):
            spec_slice = spectrum[i*binn:(i+1)*binn, :]
            binspec[i, 0] = np.mean(spec_slice[:, 0])
            binspec[i, 1] = np.mean(spec_slice[:, 1])
    
            if spectrum.shape[1] == 3:
                binspec[i,2] = (1./float(binn)
                                *np.sqrt(np.sum(spec_slice[:, 2]**2)))
    
        return binspec
        
    def load_sky(self):
        """ Loads in the skyline array, selects those with flux>5 """
        np_arr = np.loadtxt(self.skylines_path+'/skylines.txt')
        lines_air_df = pd.DataFrame(np_arr, columns=['wavelength', 'width', 'flux'])
        self.lines_vac_sky = pyasl.airtovac2(lines_air_df[lines_air_df['flux']>=5]['wavelength'])

    def mask_sky(self, wave):
        """ Masks strong night sky emission lines that are often not removed
        properly in the data processing. """

        masksize=10
        lines_vac = self.lines_vac_sky #np.array([5578.5486,4279.2039,6301.7423,6365.7595])
        lines = pyasl.vactoair2(lines_vac)
        # Manually specified extra skylines
        if "extra_skylines.txt" in os.listdir(self.vorbin_dir):
            lines_extra = np.loadtxt(fname=self.vorbin_dir+
                                  "/extra_skylines.txt", skiprows=1)
            lines = np.concatenate([lines,lines_extra])
        
        mask = []
        for i in range(lines.shape[0]):
            ind = np.where((wave>lines[i]-masksize) & (wave<lines[i]+masksize))
            mask.extend(ind[0])

        return mask

    def mask_em(self, wave):
        """ from maskem.pro OII, Hgama, Hbeta, OIII, OIII: Vacuum """
    
        lines_vac = np.array(self.mask_em_vals)
        lines = pyasl.vactoair2(lines_vac)
        
        mask = []
        for i in range(lines.shape[0]):
            masksize = 5

            ind = np.where((wave>lines[i]-masksize) & (wave<lines[i]+masksize))
            mask.extend(ind[0])
            
        # Na D
        ind = np.where((wave>self.mask_NaD_range[0]) & (wave<self.mask_NaD_range[1]))
        mask.extend(ind[0])
            
        # Halpha
        ind = np.where((wave>self.mask_Halpha_range[0]) & (wave<self.mask_Halpha_range[1]))
        mask.extend(ind[0])
        
        # SII
        ind = np.where((wave>self.mask_SII_range[0]) & (wave<self.mask_SII_range[1]))
        mask.extend(ind[0])
        
        # balmer line infilling masks
        if "balmer_infilling_masking.txt" in os.listdir(self.vorbin_dir):
            lines_balmer = pd.read_fwf(self.vorbin_dir+
                            "/balmer_infilling_masking.txt")
            for i,row in lines_balmer.iterrows():
                if lines_balmer.columns[2] == "lower_wave":
                    ind = np.where((wave>row.iloc[2]) & (wave<row.iloc[3]))
                elif lines_balmer.columns[2] == "wave":
                    ind = np.where((wave>row.iloc[2]-row.iloc[3]/2) & (wave<row.iloc[2]+row.iloc[3]/2))
                mask.extend(ind[0])
    
        # MgII  2796.352 ,2803.531
        #ind = np.where((wave>2766.4) & (wave<2833.5))
    
        # remove everything bluewards of 3000A
        #ind = np.where(wave<3000)
        #mask.extend(ind[0])
    
        return mask
    
    def mask_extra(self, wave):
        """ hand picked extra masking based on prelim fit residuals """
        mask = []
        if "extra_masking.txt" in os.listdir(self.vorbin_dir):
            lines_extra = pd.read_fwf(self.vorbin_dir+
                                  "/extra_masking.txt")
            lines_gal_extra = lines_extra[lines_extra.iloc[:,0]==self.plateifu]
            
            for i,row in lines_gal_extra.iterrows():
                ind = np.where((wave>row.iloc[1]-row.iloc[2]) & (wave<row.iloc[1]+row.iloc[2]))
                mask.extend(ind[0])

        return mask
    
    def _load_vorbin(self, ID):
        # loads the spectrum of the specified vorbin from the ID, without downstream masking
        
        # ID format must be [prefixes of the ID]_vorbin[integer index of vorbin]
        if 'vorbin' not in ID:
            raise ValueError('Galaxy ID requires containing "vorbin" keyword followed by the '+
                             'integer index of the bin.')
        
        # use the ID to find the relevent vorbin
        vorbin_i = int(ID.split('vorbin')[1].split('_')[0])
        
        # load spectral data
        flux = self.vorbin_flux[vorbin_i,:] * 10**-17
        with np.errstate(divide='ignore'):
            # suppress the divide by zero warning
            noise = np.where(
                self.vorbin_ivar[vorbin_i,:] == 0,
                9.9*10**99,
                np.sqrt(1/self.vorbin_ivar[vorbin_i,:]) * 10**-17
            )
        spectrum = np.vstack([self.wave, flux, noise]).T
        
        return spectrum
    
    def load_vorbin_spec(self, ID):
        spectrum = self._load_vorbin(ID)
        
        # blow up the errors associated with any bad points in the spectrum and photometry
        for i in range(len(spectrum)):
            if spectrum[i,1] == 0 or spectrum[i,2] <= 0:
                spectrum[i,1] = 0.
                spectrum[i,2] = 9.9*10**99.
                
            if np.isinf(spectrum[i,2]):
                spectrum[i,2] = 9.9*10**99.
                
        # nebular emission lines and interstellar absorption lines
        mask = self.mask_em(spectrum[:,0]/(1+self.z))
        spectrum[mask, 2] = 9.9*10**99.
        
        # skylines
        if self.sky_masking:
            linemask = self.mask_sky(spectrum[:,0])
            spectrum[linemask, 2] = 9.9*10**99.
        
        # extra manual masking
        if self.extra_masking:
            linemask = self.mask_extra(spectrum[:,0])
            spectrum[linemask, 2] = 9.9*10**99.
        
        for j in range(len(spectrum)):
            if (spectrum[j, 1] == 0) or (spectrum[j, 2] <= 0):
                spectrum[j, 2] = 9.9*10**99.
        
        # O2 telluric
        #mask = ((spectrum[:,0] > 7580.) & (spectrum[:,0] < 7650.))
        #spectrum[mask, 2] = 9.9*10**99.
        
        if self.full == False:
            endmask = (spectrum[:,0]/(1+self.z) < 7500) # just miles range
        else:
            endmask = (spectrum[:,0]>0)
    
        if self.binby > 1:
            return self.bin(spectrum[endmask], self.binby)
        else:
            return spectrum[endmask]
            
    def load_vorbin_photo(self, ID):
        """ Reads spectrum csv and bins up the portion that corresponds to 7500-9500AA into one band """
        
        spectrum = self._load_vorbin(ID)
        spectrum = spectrum[np.where((spectrum[:,0]>7500) & (spectrum[:,0]<9500))]
        
        dlambda = pipes.utils.make_bins(spectrum[:,0])[1]
        tp = np.ones(len(spectrum[:,0]))
        weights = dlambda*tp
        eff_wave = np.sqrt(np.sum(weights)/np.sum(weights/spectrum[:,0]**2))
        #print(eff_wave)
        
        phot_flux = (np.sum(spectrum[:,0]*spectrum[:,1]*dlambda) /
                     np.sum(spectrum[:,0]*dlambda)) / (10**-29*2.9979*10**18/eff_wave**2)
        phot_err = (np.sqrt(np.sum((spectrum[:,0]*dlambda*spectrum[:,2])**2)) /
                    np.sum(spectrum[:,0]*dlambda)) / (10**-29*2.9979*10**18/eff_wave**2)
        if phot_flux/phot_err>20:
            phot_err = phot_flux/15
        #print(phot_flux)
        #print(phot_err)
        
        return [[phot_flux, phot_err]]
            
    def load_manga_photo_plot(self, ID):
        """
        difference: returns flux in erg/s/cm^2/AA, instead of converting it into mJy, also returns effective
        wavelength, used for plotting
        """
        
        spectrum = self._load_vorbin(ID)
        spectrum = spectrum[np.where((spectrum[:,0]>7500) & (spectrum[:,0]<9500))]
        
        dlambda = pipes.utils.make_bins(spectrum[:,0])[1]
        tp = np.ones(len(spectrum[:,0]))
        weights = dlambda*tp
        eff_wave = np.sqrt(np.sum(weights)/np.sum(weights/spectrum[:,0]**2))
        #print(eff_wave)
        
        phot_flux = (np.sum(spectrum[:,0]*spectrum[:,1]*dlambda) /
                     np.sum(spectrum[:,0]*dlambda))
        phot_err = (np.sqrt(np.sum((spectrum[:,0]*dlambda*spectrum[:,2])**2)) /
                    np.sum(spectrum[:,0]*dlambda))
        if phot_flux/phot_err>20:
            phot_err = phot_flux/15
        
        #print(phot_flux)
        #print(phot_err)
        
        return eff_wave, [phot_flux, phot_err]

    def load_vorbin_both(self, ID):
        spectrum = self.load_vorbin_spec(ID)
        phot = self.load_vorbin_photo(ID)

        return spectrum, phot
    
    def _load_global(self, ID):
        # load spectral data
        spectrum = np.loadtxt(fname=self.global_dir+'/manga-'+self.plateifu+"-STACKED.csv",
                              delimiter=',', skiprows=1)

        spectrum[:,1] *= 10**-16
        spectrum[:,2] *= 10**-16
        
        return spectrum
    
    def load_global_spec(self, ID):
        """ Loads the stacked global spectrum (all valid spaxels) """
        
        spectrum = self._load_global(ID)
    
        # blow up the errors associated with any bad points in the spectrum and photometry
        for i in range(len(spectrum)):
            if spectrum[i,1] == 0 or spectrum[i,2] <= 0:
                spectrum[i,1] = 0.
                spectrum[i,2] = 9.9*10**99.
        
        # nebular emission lines and interstellar absorption lines
        mask = self.mask_em(spectrum[:,0]/(1+self.z))
        spectrum[mask, 2] = 9.9*10**99.
        
        # skylines
        if self.sky_masking:
            linemask = self.mask_sky(spectrum[:,0])
            spectrum[linemask, 2] = 9.9*10**99.
        
        # extra manual masking
        if self.extra_masking:
            linemask = self.mask_extra(spectrum[:,0])
            spectrum[linemask, 2] = 9.9*10**99.
        
        for j in range(len(spectrum)):
            if (spectrum[j, 1] == 0) or (spectrum[j, 2] <= 0):
                spectrum[j, 2] = 9.9*10**99.
        
        # O2 telluric
        #mask = ((spectrum[:,0] > 7580.) & (spectrum[:,0] < 7650.))
        #spectrum[mask, 2] = 9.9*10**99.
        
        if self.full == False:
            endmask = (spectrum[:,0]/(1+self.z) < 7500) # just miles range
        else:
            endmask = (spectrum[:,0]>0)
    
        if self.binby > 1:
            return self.bin(spectrum[endmask], self.binby)
        else:
            return spectrum[endmask]
        
    def load_global_photo(self, ID):
        """ Reads spectrum csv and bins up the portion that corresponds to 7500-9500AA into one band """
        
        spectrum = self._load_global(ID)
        spectrum = spectrum[np.where((spectrum[:,0]>7500) & (spectrum[:,0]<9500))]
        
        dlambda = pipes.utils.make_bins(spectrum[:,0])[1]
        tp = np.ones(len(spectrum[:,0]))
        weights = dlambda*tp
        eff_wave = np.sqrt(np.sum(weights)/np.sum(weights/spectrum[:,0]**2))
        #print(eff_wave)
        
        phot_flux = (np.sum(spectrum[:,0]*spectrum[:,1]*dlambda) /
                     np.sum(spectrum[:,0]*dlambda)) / (10**-29*2.9979*10**18/eff_wave**2)
        phot_err = (np.sqrt(np.sum((spectrum[:,0]*dlambda*spectrum[:,2])**2)) /
                    np.sum(spectrum[:,0]*dlambda)) / (10**-29*2.9979*10**18/eff_wave**2)
        if phot_flux/phot_err>20:
            phot_err = phot_flux/15
        #print(phot_flux)
        #print(phot_err)
        
        return [[phot_flux, phot_err]]
            
    def load_global_photo_plot(self, ID):
        """
        difference: returns flux in erg/s/cm^2/AA, instead of converting it into mJy, also returns effective
        wavelength, used for plotting
        """
        
        spectrum = self._load_global(ID)
        spectrum = spectrum[np.where((spectrum[:,0]>7500) & (spectrum[:,0]<9500))]
        
        dlambda = pipes.utils.make_bins(spectrum[:,0])[1]
        tp = np.ones(len(spectrum[:,0]))
        weights = dlambda*tp
        eff_wave = np.sqrt(np.sum(weights)/np.sum(weights/spectrum[:,0]**2))
        #print(eff_wave)
        
        phot_flux = (np.sum(spectrum[:,0]*spectrum[:,1]*dlambda) /
                     np.sum(spectrum[:,0]*dlambda))
        phot_err = (np.sqrt(np.sum((spectrum[:,0]*dlambda*spectrum[:,2])**2)) /
                    np.sum(spectrum[:,0]*dlambda))
        if phot_flux/phot_err>20:
            phot_err = phot_flux/15
        
        #print(phot_flux)
        #print(phot_err)
        
        return eff_wave, [phot_flux, phot_err]

    def load_global_both(self, ID):
        spectrum = self.load_global_spec(ID)
        phot = self.load_global_photo(ID)

        return spectrum, phot
