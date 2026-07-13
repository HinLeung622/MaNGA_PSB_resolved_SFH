import numpy as np
from astropy.io import fits
import os

class pipe3D_loader(object):
    def __init__(self, pipe3D_data_path, plateifu, sas_base_dir=os.path.expanduser('~')+"/sas/"):
        self.plateifu = plateifu
        
        # use astropy fits to read in the pipe3D results
        pipe3D_filename = pipe3D_data_path+'/'+f'manga-{self.plateifu}.Pipe3D.cube.fits'
        self.hdul = fits.open(pipe3D_filename)
        
        # get the radius grid from DAP maps file
        DAPmap_hdul = fits.open(sas_base_dir+f"dr17/manga/spectro/analysis/v3_1_1/3.1.0/HYB10-MILESHC-MASTARSSP/{self.plateifu.split('-')[0]}/{self.plateifu.split('-')[1]}/manga-{self.plateifu}-MAPS-HYB10-MILESHC-MASTARSSP.fits.gz")
        self.radius = DAPmap_hdul["SPX_ELLCOO"].data[2]/0.7
        self.radius_f = self.radius.flatten()
        
        # create mask used to remove spaxels without results
        self.mask = (self.hdul['SSP'].data[6,:,:] == 0)
        
    @property
    def t_MW(self):
        # mass weighted age, in Gyr
        return np.ma.masked_array(10**(self.hdul['SSP'].data[6,:,:]-9), mask=self.mask).flatten()
    
    @property
    def t_MW_err(self):
        # error of mass weighted age, in Gyr
        t_MW_16 = np.ma.masked_array(10**(self.hdul['SSP'].data[6,:,:]-self.hdul['SSP'].data[7,:,:]-9),
                                     mask=self.mask)
        t_MW_84 = np.ma.masked_array(10**(self.hdul['SSP'].data[6,:,:]+self.hdul['SSP'].data[7,:,:]-9),
                                     mask=self.mask)
        return [self.t_MW-t_MW_16.flatten(), t_MW_84.flatten()-self.t_MW]
    
    @property
    def metallicity_MW(self):
        # mass weighted metallicity, in Zsun
        return np.ma.masked_array(10**(self.hdul['SSP'].data[9,:,:]), mask=self.mask).flatten()
    
    @property
    def metallicity_MW_err(self):
        zmet_MW_16 = np.ma.masked_array(10**(self.hdul['SSP'].data[9,:,:]-self.hdul['SSP'].data[10,:,:]),
                                        mask=self.mask)
        zmet_MW_84 = np.ma.masked_array(10**(self.hdul['SSP'].data[9,:,:]+self.hdul['SSP'].data[10,:,:]),
                                        mask=self.mask)
        return [self.metallicity_MW-zmet_MW_16.flatten(), zmet_MW_84.flatten()-self.metallicity_MW]
    
    @property
    def Av(self):
        return np.ma.masked_array(self.hdul['SSP'].data[11,:,:], mask=self.mask).flatten()
    
    @property
    def Av_err(self):
        return np.ma.masked_array(self.hdul['SSP'].data[12,:,:], mask=self.mask).flatten()
    
    @property
    def veldisp(self):
        return np.ma.masked_array(self.hdul['SSP'].data[15,:,:], mask=self.mask).flatten()
    
    @property
    def veldisp_err(self):
        return np.ma.masked_array(self.hdul['SSP'].data[16,:,:], mask=self.mask).flatten()
    
    @property
    def massformed(self):
        return np.ma.masked_array(self.hdul['SSP'].data[19,:,:], mask=self.mask).flatten()
    
    @property
    def massformed_err(self):
        return np.ma.masked_array(self.hdul['SSP'].data[20,:,:], mask=self.mask).flatten()
