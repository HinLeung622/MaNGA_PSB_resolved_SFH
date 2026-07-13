import numpy as np
from astropy.cosmology import FlatLambdaCDM
cosmo = FlatLambdaCDM(H0=70., Om0=0.3)

from . import fitting_MaNGA

#### class to calculate additional posterior properties
class bagpipes_gal:
    # fitted results
    def __init__(self, fit, metallicity_type, peak_sfr_age=None):
        self.fit = fit
        if "psb2" in fit.fit_instructions.keys():
            self.SFH_comp = "psb2"
        elif "psb_wild2020" in fit.fit_instructions.keys():
            self.SFH_comp = "psb_wild2020"
        elif "psb_twin" in fit.fit_instructions.keys():
            self.SFH_comp = "psb_twin"
        self.metallicity_type = metallicity_type
        self.peak_sfr_age = peak_sfr_age
        
        self.post_sfh = fit.posterior.samples['sfh']
        self.post_ages = fit.posterior.sfh.ages*10**-9
        self.recent15_ind = np.where(self.post_ages<=1.5)
        self.recent_ages = self.post_ages[self.post_ages<=1.5]
        self.recent_sfh = self.post_sfh[:,self.recent15_ind]
        
    def get_zmet_evo(self):
        self.zmet_evo = np.zeros([self.fit.posterior.n_samples, len(self.fit.posterior.sfh.ages)])
        for i in range(self.fit.posterior.n_samples):
            sfh_dict = {}
            for sfh_key in self.fit.fit_instructions[self.SFH_comp]:
                try:
                    sfh_dict[sfh_key] = self.fit.posterior.samples[f'{self.SFH_comp}:{sfh_key}'][i]
                except KeyError:
                    pass
            self.zmet_evo[i] = getattr(fitting_MaNGA.get_ceh_array, self.metallicity_type)(
                                        self.post_ages, sfh_dict)
    
    @property
    def Mstar(self):
        # total mass formed, log10 scale
        return self.fit.posterior.samples[self.SFH_comp+':massformed']
        
    @property
    def halftime(self):
        # return in Gyr, assuming double powerlaw tau = 10Gyr
        # tburst is in age of universe
        # tau_{1/2}, the time it takes to half the SFR from peak of starburst
        tb = cosmo.age(self.fit.posterior.samples['redshift']).value - self.fit.posterior.samples[self.SFH_comp+':burstage']
        return (4**(1/self.fit.posterior.samples[self.SFH_comp+':alpha'])-1)*tb
        
    @property
    def log_halftime(self):
        return np.log10(self.halftime)
    
    @property
    def f15(self):
        # fraction of stellar mass formed in the last 1.5 Gyr
        f15_samps = np.zeros(self.fit.posterior.n_samples)
        m_total = self.Mstar
        for i,sfh in enumerate(self.recent_sfh):
            f15_samps[i] = np.trapz(y=sfh, x=self.recent_ages)/10**(m_total[i]-9)
        return f15_samps
        
    @property
    def f_15(self):
        return self.f15
        
    @property
    def MWage_15(self):
        # mass weighted age (Gyr) of the last 1.5 Gyr SFH
        MWage_15_samps = np.zeros(self.fit.posterior.n_samples)
        for i,sfh in enumerate(self.recent_sfh):
            MWage_15_samps[i] = np.trapz(y=self.recent_ages*sfh, x=self.recent_ages)/ \
                np.trapz(y=sfh, x=self.recent_ages)
        return MWage_15_samps
        
    @property
    def t_15(self):
        return self.MWage_15
    
    @property
    def MWage(self):
        # mass weighted age (Gyr) of the last 1.5 Gyr SFH
        MWage_samps = np.zeros(self.fit.posterior.n_samples)
        for i,sfh in enumerate(self.post_sfh):
            MWage_samps[i] = np.trapz(y=self.post_ages*sfh, x=self.post_ages)/ \
                np.trapz(y=sfh, x=self.post_ages)
        return MWage_samps
        
    @property
    def t_MW(self):
        return self.MWage
    
    @property
    def MWzmet(self):
        # mass weighted metallicity
        MWzmet_samps = np.zeros(self.fit.posterior.n_samples)
        for i,sfh in enumerate(self.post_sfh):
            MWzmet_samps[i] = np.trapz(y=self.zmet_evo[i,:]*sfh, x=self.post_ages)/ \
                np.trapz(y=sfh, x=self.post_ages)
        return MWzmet_samps
        
    @property
    def metallicity_MW(self):
        return self.MWzmet

    @property
    def burst_mass(self):
        return self.fit.posterior.samples[self.SFH_comp+':massformed'] + \
            np.log10(self.fit.posterior.samples[self.SFH_comp+':fburst'])
