import numpy as np
import os
import h5py
import json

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

from .utils import correct_to_tuple,get_fit_instructions,check_if_plot_needed,make_diagnostic_plots,vorbin_to_IFU_mask,triple_gaussian,gaussian,log_start,log_end
from .extra_bagpipes_results import bagpipes_gal

# functions used when fitting and processing  results for stage1, individual stage

def get_fit_instructions_individual(run_params, priors_from_global):
    """
    First grab the basic fit instructions dict from get_fit_instructions, then loop through
    all params and swap those with special priors from the global stage.
    """
    fit_instructions = get_fit_instructions(run_params)
    
    # Taken from bagpipes fitted_model.py: Flatten the input fit_instructions dictionary.
    all_keys = []
    for key in list(fit_instructions):
        if not isinstance(fit_instructions[key], dict):
            all_keys.append(key)

        else:
            for sub_key in list(fit_instructions[key]):
                all_keys.append(key + ":" + sub_key)
                
    for key in all_keys:
        if key in priors_from_global.keys():
            # found a parameter to swap
            if key == 'redshift':
                # redshift, flat prior with small range around global fit MAP. the range is the given
                # maximum stellar rotational velocity divided by c
                dz = run_params['individual']['max_stellar_vel']/299792 # velocity / speed of light, in km/s
                fit_instructions['redshift'] = (priors_from_global['redshift']['MAP']-dz,
                                                priors_from_global['redshift']['MAP']+dz)
                
            elif 'MAP' in priors_from_global[key].keys():
                # parameter with fixed value (not being fitted) at the global posterior MAP
                if ':' in key:
                    fit_instructions[key.split(':')[0]][key.split(':')[1]] = priors_from_global[key]['MAP']
                else:
                    fit_instructions[key] = priors_from_global[key]['MAP']
                        
            elif 'val_84' in priors_from_global[key].keys():
                # This is the global fit's posterior burst age distribution's 84th percentile
                # if run_params['burstage_prior_cap'] is True, during the individual stage, we limit the upper prior
                # of burst age as this value + 1.5Gyr (or limit to 2Gyr, whichever is higher)
                if run_params['burstage_prior_cap']:
                    original_prior_lims = fit_instructions[key.split(':')[0]][key.split(':')[1]]
                    cap_val = priors_from_global[key]['val_84'] + 1.5
                    cap_val = np.max([cap_val, 2.0])
                    # do not want to exceed the original maximum prior, usually 4Gyr
                    cap_val = np.min([cap_val, original_prior_lims[1]])
                    fit_instructions[key.split(':')[0]][key.split(':')[1]] = (original_prior_lims[0], cap_val)

            else:
                # importance sampling with triple gaussian prior, from fitting to the global posterior dist
                g_dict = priors_from_global[key]
                if ':' in key:
                    top_key = key.split(':')[0]
                    sub_key = key.split(':')[1]
                    fit_instructions[top_key][sub_key] = correct_to_tuple(g_dict['prior_lims'])
                    fit_instructions[top_key][sub_key+'_prior'] = "Gaussian"
                    fit_instructions[top_key][sub_key+'_prior_mu'] = g_dict['gaussian_args'][1]
                    fit_instructions[top_key][sub_key+'_prior_sigma'] = g_dict['gaussian_args'][2]
                    if g_dict['triple_gaussian_args'] is not None:
                        fit_instructions[top_key][sub_key+'_prior_IS_func'] = triple_gaussian
                        fit_instructions[top_key][sub_key+'_prior_IS_params'] = g_dict['triple_gaussian_args']
                else:
                    fit_instructions[key] = g_dict['prior_lims']
                    fit_instructions[key+'_prior'] = "Gaussian"
                    fit_instructions[key+'_prior_mu'] = g_dict['gaussian_args'][1]
                    fit_instructions[key+'_prior_sigma'] = g_dict['gaussian_args'][2]
                    if g_dict['triple_gaussian_args'] is not None:
                        fit_instructions[key+'_prior_IS_func'] = triple_gaussian
                        fit_instructions[key+'_prior_IS_params'] = g_dict['triple_gaussian_args']
    
    return fit_instructions

def fit_vorbin_stage1(run_params, vorbini, data_obj, priors_from_global, runID, 
                      skip_to_high_n_live=False, verbose=True):
    galID = run_params['galaxy_ID'] + f'_vorbin{vorbini}'
    print('fitting', galID)
    
    if 'logs' not in os.listdir('pipes'):
        os.mkdir('pipes/logs')

    # check for log
    resume = False
    if runID in os.listdir('pipes/logs'):
        if galID+'_logs.json' in os.listdir('pipes/logs/'+runID):
            a_file = open('pipes/logs/'+runID+'/'+galID + '_logs.json', 'r')
            log = json.load(a_file)
            a_file.close()
            if log[-1]['status'] == 'done':
                return
            elif log[-1]['status'] == 'running':
                fit_params = log[-1]
                n_iterations = log[-1]['n_iterations']
                resume = True
    
    if resume == False:
        if skip_to_high_n_live:
            # start with one iteration of n_live higher
            n_iterations = 1
        else:
            n_iterations = 0
    
    # load in galaxy and fit instructions
    galaxy = pipes.galaxy(galID, data_obj.load_vorbin_spec, spectrum_exists=True,
                            photometry_exists=False)
    fit_instructions = get_fit_instructions_individual(run_params, priors_from_global)
    
    next_n_live = True
    
    while next_n_live:
        
        if resume == False:
            fit_params = {}
            for key in ['target_n_samp', 'threshold_n_samp', 'equal_weight_samples', 'sampler', 'n_eff',
                        'pool', 'discard_exploration', 'delete_raw_files']:
                if key in run_params['individual'].keys():
                    fit_params[key] = run_params['individual'][key]
            if 'target_n_samp' not in fit_params.keys():
                fit_params['target_n_samp'] = None
            if 'threshold_n_samp' not in fit_params.keys():
                fit_params['threshold_n_samp'] = 50000
                
            fit_params['n_live'] = run_params['individual']['n_live_init'] * (run_params['individual']['n_live_multiplier']**n_iterations)
            fit_params['n_like_max'] = run_params['individual']['n_like_max_init'] * (run_params['individual']['n_live_multiplier']**n_iterations)
            fit_params['n_iterations'] = n_iterations
            # log
            log_start(runID, galID, fit_params)
        
        if n_iterations == 0:
            runID_ = runID
        else:
            runID_ = runID + '_nlive' + str(fit_params['n_live'])


        fit_ = pipes.fit(galaxy, fit_instructions, run=runID_)
        fit_.setup_IS_fit()

        fit_.fit_IS(
            verbose = verbose,
            n_live = fit_params['n_live'],
            sampler = fit_params['sampler'],
            equal_weight_samples = fit_params['equal_weight_samples'],
            n_eff = fit_params['n_eff'],
            pool = fit_params['pool'],
            discard_exploration = fit_params['discard_exploration'],
            delete_raw_files = False,
            n_like_max = fit_params['n_like_max']
        )

        if 'posterior' not in dir(fit_):
            # catches runs that went over the n_like_max threshold
            os.system("rm " + fit_.fname + "*")
            # log
            log_end(runID, galID, fit_params, 0, "restart with higher n_live")
            next_n_live = True
            
        else:
            post_sample_count = len(fit_.results['samples2d'])
            print(f"Posterior sample size of n_live={fit_params['n_live']} run:", post_sample_count)
            if post_sample_count > fit_params['threshold_n_samp']:
                # chatches runs that generated too many posterior samples
                os.system("rm " + fit_.fname + "*")
                os.system("rm " + fit_.fname[:-1] + ".h5")
                # log
                log_end(runID, galID, fit_params, post_sample_count, "restart with higher n_live")
                next_n_live = True
                
            else:
                    
                if fit_params['target_n_samp'] is not None:
                    while post_sample_count < fit_params['target_n_samp']:
                        
                        # log
                        log_end(runID, galID, fit_params, post_sample_count, "continue with higher n_eff")

                        adjusted_n_eff = 1.1*(fit_params['target_n_samp']/post_sample_count) * fit_params['n_eff']
                        print(f'adjusting n_eff to {adjusted_n_eff}')
                        fit_params['n_eff'] = adjusted_n_eff
                        fit_params['n_like_max'] = np.inf
                        
                        # need to remove existing .h5 file before continuing
                        print("rm " + fit_.fname + ".h5")
                        os.system("rm " + fit_.fname[:-1] + ".h5")
                        
                        # log
                        log_start(runID, galID, fit_params)
                        
                        # continue fit with increased n_eff
                        fit_ = pipes.fit(galaxy, fit_instructions, run=runID_)
                        fit_.setup_IS_fit()
                        fit_.fit_IS(
                            verbose = verbose,
                            n_live = fit_params['n_live'],
                            sampler = fit_params['sampler'],
                            equal_weight_samples = fit_params['equal_weight_samples'],
                            n_eff = fit_params['n_eff'],
                            pool = fit_params['pool'],
                            discard_exploration = fit_params['discard_exploration'],
                            delete_raw_files = False,
                            n_like_max = fit_params['n_like_max']
                        )
                        
                        post_sample_count = len(fit_.results['samples2d'])
                        print(f"Posterior sample size of n_live={fit_params['n_live']} run:", post_sample_count)
                
                # success!
                # log
                log_end(runID, galID, fit_params, post_sample_count, "done")
                
                if run_params['individual']['delete_raw_files']:
                    os.system("rm " + fit_.fname + "*")
            
                #make_diagnostic_plots(fit_, run_params['individual']['diagnostic_plot_choice'])
                next_n_live = False
        
        resume = False
        n_iterations += 1

def fit_vorbin_stage1_longer(run_params, vorbini, data_obj, priors_from_global, runID, runID_individual, verbose=True):
    galID = run_params['galaxy_ID'] + f'_vorbin{vorbini}'
    print('fitting', galID)
    
    if 'logs' not in os.listdir('pipes'):
        os.mkdir('pipes/logs')
        
    # check for log
    resume = False
    if runID in os.listdir('pipes/logs'):
        if galID+'_logs.json' in os.listdir('pipes/logs/'+runID):
            a_file = open('pipes/logs/'+runID+'/'+galID + '_logs.json', 'r')
            log = json.load(a_file)
            a_file.close()
            if log[-1]['status'] == 'done':
                return
            elif log[-1]['status'] == 'running':
                fit_params = log[-1]
                resume = True
    
    if resume == False:
        fit_params = run_params['individual_longer'].copy()
        if fit_params['n_live'] == 'stage1':
            # infer nlive from individual run logs
            if runID_individual in os.listdir('pipes/logs'):
                if galID+'_logs.json' in os.listdir('pipes/logs/'+runID_individual):
                    a_file = open('pipes/logs/'+runID_individual+'/'+galID + '_logs.json', 'r')
                    indi_log = json.load(a_file)
                    a_file.close()
                    fit_params['n_live'] = indi_log[-1]['n_live']
                else:
                    raise ValueError(f"Cannot find log file from stage1 of vorbin {vorbini} to infer n_live value.")
    
    # load in galaxy and fit instructions
    galaxy = pipes.galaxy(galID, data_obj.load_vorbin_spec, spectrum_exists=True,
                            photometry_exists=False)
    fit_instructions = get_fit_instructions_individual(run_params, priors_from_global)
        
    if resume == False:
        # log
        log_start(runID, galID, fit_params)


    fit_ = pipes.fit(galaxy, fit_instructions, run=runID)
    fit_.setup_IS_fit()

    fit_.fit_IS(
        verbose = verbose,
        n_live = fit_params['n_live'],
        sampler = fit_params['sampler'],
        equal_weight_samples = fit_params['equal_weight_samples'],
        n_eff = fit_params['n_eff'],
        pool = fit_params['pool'],
        discard_exploration = fit_params['discard_exploration'],
        delete_raw_files = False
    )
        
    post_sample_count = len(fit_.results['samples2d'])
    print(f"Posterior sample size of n_live={fit_params['n_live']} run:", post_sample_count)
            
    if fit_params['target_n_samp'] is not None:
        while post_sample_count < fit_params['target_n_samp']:
            
            # log
            log_end(runID, galID, fit_params, post_sample_count, "continue with higher n_eff")

            adjusted_n_eff = 1.1*(fit_params['target_n_samp']/post_sample_count) * fit_params['n_eff']
            print(f'adjusting n_eff to {adjusted_n_eff}')
            fit_params['n_eff'] = adjusted_n_eff
            fit_params['n_like_max'] = np.inf
            
            # need to remove existing .h5 file before continuing
            print("rm " + fit_.fname + ".h5")
            os.system("rm " + fit_.fname[:-1] + ".h5")
            
            # log
            log_start(runID, galID, fit_params)
            
            # continue fit with increased n_eff
            fit_ = pipes.fit(galaxy, fit_instructions, run=runID)
            fit_.setup_IS_fit()
            fit_.fit_IS(
                verbose = verbose,
                n_live = fit_params['n_live'],
                sampler = fit_params['sampler'],
                equal_weight_samples = fit_params['equal_weight_samples'],
                n_eff = fit_params['n_eff'],
                pool = fit_params['pool'],
                discard_exploration = fit_params['discard_exploration'],
                delete_raw_files = False
            )
            
            post_sample_count = len(fit_.results['samples2d'])
            print(f"Posterior sample size of n_live={fit_params['n_live']} run:", post_sample_count)
        
        # success!
        # log
        log_end(runID, galID, fit_params, post_sample_count, "done")
        
        if run_params['individual_longer']['delete_raw_files']:
            os.system("rm " + fit_.fname + "*")
    
        #make_diagnostic_plots(fit_, run_params['individual']['diagnostic_plot_choice'])
        
def make_diagnostice_plots_stage1(run_params, vorbini, data_obj, runID):
    galID = run_params['galaxy_ID'] + f'_vorbin{vorbini}'
    galaxy = pipes.galaxy(galID, data_obj.load_vorbin_spec, spectrum_exists=True,
                            photometry_exists=False)
                            
    # check for all matching runIDs
    file_list = os.listdir('pipes/posterior')
    runID_list = []
    for ri in file_list:
        if runID in ri:
            runID_list.append(ri)
    
    for ri in runID_list:
        if galID+'.h5' in os.listdir('pipes/posterior/'+ri):
            # create folder if not already exists
            if ri not in os.listdir("pipes/plots"):
                os.mkdir("pipes/plots/" + ri)
            if check_if_plot_needed(galID, ri, run_params['individual']['diagnostic_plot_choice']):
                fit = pipes.fit(galaxy, {}, run=ri)
                make_diagnostic_plots(fit, run_params['individual']['diagnostic_plot_choice'])

def post_val_cube_stage1(data_obj, vorbin_info, vorbin_map, params, param_prefix,
                         save_path=None, overwrite=False):
    # calculate properties in each vorbin, generate a map and find minimum Nsamp
    
    Nvorbin = max(vorbin_info['bin_no'])+1
    
    # check if old version already exists in file, if true, load it
    if save_path is not None and overwrite == False:
        if os.path.isfile(save_path):
            post_val_cube = {}
            file = h5py.File(save_path, "r")
            for k in file.keys():
                post_val_cube[k] = np.array(file[k])

            # reconstruct the table
            post_val_table = {}

            for param in params:
                post_val_table[param] = np.ones((len(vorbin_info), 3)) * np.nan

            for i in range(Nvorbin):
                spaxel_coord = np.array(np.where(vorbin_to_IFU_mask(i, vorbin_map))).T[0]
                for param in params:
                    post_val_table[param][i,:] = post_val_cube[param][spaxel_coord[0], spaxel_coord[1], :]

            return post_val_cube, post_val_table
    
    # old version does not exist, or instructed to overwrite, begin calculations
    post_val_cube = {}
    post_val_table = {}

    for param in params:
        post_val_cube[param] = np.ones((np.shape(vorbin_map)[0], np.shape(vorbin_map)[1], 3)) * np.nan
        post_val_table[param] = np.ones((len(vorbin_info), 3)) * np.nan

    for i in range(Nvorbin):

        runID = vorbin_info.loc[i]['runID']
        galID = vorbin_info.loc[i]['galID']

        if runID is not None:

            galaxy = pipes.galaxy(galID, data_obj.load_vorbin_spec, spectrum_exists=True,
                                    photometry_exists=False)

            fit = pipes.fit(galaxy, {}, run=runID)

            if hasattr(fit, 'posterior'):
                bp_gal = bagpipes_gal(fit, "psb_two_step")
                bp_gal.get_zmet_evo()

                post_vals = {}
                for j,param in enumerate(params):
                    # first look for the param in the basic bagpipes quantities
                    if param_prefix[j]+param in fit.posterior.samples.keys():
                        post_vals[param] = np.percentile(fit.posterior.samples[param_prefix[j]+param],
                                                                    (16,50,84))
                    # otherwise look for the parameter in the bp_results object
                    else:
                        post_vals[param] = np.percentile(getattr(bp_gal, param),
                                                                    (16,50,84))
                    post_val_table[param][i,:] = post_vals[param]

                for ind in np.array(np.where(vorbin_to_IFU_mask(i, vorbin_map))).T:
                    for param in params:
                        post_val_cube[param][ind[0],ind[1],:] = post_vals[param]

    # save out maps as h5 file
    if save_path is not None:
        file = h5py.File(save_path, "w")

        for k in post_val_cube.keys():
            file.create_dataset(k, data=post_val_cube[k])

        file.close()
        
    return post_val_cube, post_val_table
