import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
import glob
import yaml
import pprint

import dacbench
sns.set_style("white")

experiment_folder = sys.argv[1]

def calculate_hitting_ratio(eval_timesteps, eval_runtime_means, opt_mean, opt_std, start_ratio):
    start_point = max(eval_timesteps) * start_ratio / 100
    start_id = next(x[0] for x in enumerate(eval_timesteps) if x[1] > start_point) - 1
    close_to_theory = np.where(eval_runtime_means[start_id:] <= opt_mean + .25*opt_std)[0]
    n_eval_iterations = len(eval_timesteps[start_id:])
    n_hittings = len(close_to_theory)
    n_hitting_ratio = n_hittings / n_eval_iterations
    return n_eval_iterations, n_hittings, n_hitting_ratio

def calculate_auc(n, eval_runtime_means, opt_mean):
    # infinite values marked as 10 times the time limit used during training
    inf_val = 1e20*0.8*n*n
    means = [eval_runtime_means[i] if eval_runtime_means[i]!=np.inf else inf_val for i in range(len(eval_runtime_means))]
    means = means - opt_mean + 1 # plus 1 to avoid log(0) (when mean = opt_mean)
    means = [np.log(v) for v in means]
    return np.trapz(means)

eval_data_fn = f"{experiment_folder}/eval/evaluations.npz"

eval_data = np.load(eval_data_fn, allow_pickle=True)
    
instance_set = eval_data["instance_set"].item()
n_insts = len(eval_data["inst_ids"])

eval_timesteps = eval_data["eval_timesteps"]

# note that in this example (example 02), we only evaluated on a single instance during the training. Therefore, n_insts is equal to 1. In scenarios where we train the agent on multiple-instance scenarios, the evaluation data will be recorded for all instances.
for i in range(n_insts):
    inst_id = eval_data["inst_ids"][i]
    instance = instance_set[inst_id]
    
    # number of training steps
    nsteps = eval_data["eval_timesteps"][-1]
    
    n = instance["size"]
    
    # optimal runtime 
    opt_mean = eval_data["optimal_runtime_means"][i]
    opt_std = eval_data["optimal_runtime_stds"][i]

    # mean/std of learnt policies
    eval_runtime_means = [ls[i] for ls in eval_data["eval_runtime_means"]]
    eval_runtime_stds = [ls[i] for ls in eval_data["eval_runtime_stds"]]
    # those values should be positive
    eval_runtime_means = [np.absolute(v) for v in eval_runtime_means]
    eval_runtime_stds = [np.absolute(v) for v in eval_runtime_stds]
    
    # best results
    eval_best_mean = min(eval_runtime_means)
    eval_best_std = eval_runtime_stds[np.argmin(eval_runtime_means)]

    # where we hit the optimal (full run)
    close_to_theory = np.where(eval_runtime_means <= opt_mean + .25*opt_std)[0]
    n_eval_iterations = len(eval_timesteps)
    n_hittings = len(close_to_theory)
    hitting_ratio = n_hittings / n_eval_iterations
    
    # where we hit the optimal (only after 80% budget)
    n_eval_iterations_50, n_hittings_50, hitting_ratio_50 = calculate_hitting_ratio(eval_timesteps, eval_runtime_means, opt_mean, opt_std, 50)
    n_eval_iterations_80, n_hittings_80, hitting_ratio_80 = calculate_hitting_ratio(eval_timesteps, eval_runtime_means, opt_mean, opt_std, 80)
            
    # smoothness & lagone autocorrelation: 
    # will be calculated while plotting, as we need to convert inf to a value, otherwise sd_diff and avg_diff will be NaN
    
    #print(f"#hittings: {len(close_to_theory)}/{len(eval_timesteps)} (={len(close_to_theory)/len(eval_timesteps):.2f})")     
    
    # for plots
    plot_title = os.path.dirname(eval_data_fn)
    instance_short_name = str(instance)
    for s in [".csv","{","}",":","'",","]:
        instance_short_name = instance_short_name.replace(s,"")
    instance_short_name = instance_short_name.replace(" ","_")
    
    # ...... plot policy of the best trained agent .....
    best_policy_plot_file = f"{os.path.dirname(eval_data_fn)}/best-policy-{instance_short_name}.png"
    
    # optimal policy
    optimal_policy = eval_data["optimal_policies"][i]
    optimal_runtime = eval_data["optimal_runtime_means"][i]

    # mean runtime of learnt policies
    eval_runtime_means = [ls[i] for ls in eval_data["eval_runtime_means"]]

    # best policy
    best_mean_runtime_id = np.argmin(eval_runtime_means)
    best_mean_runtime = np.min(eval_runtime_means)
    best_policy = eval_data["eval_policies"][best_mean_runtime_id][i]
    #print(best_policy)
    best_gap = (best_mean_runtime - optimal_runtime) / optimal_runtime
    #print(f"Instance {instance_short_name}:")
    #print(f"\tOptimal runtime: {optimal_runtime:.2f}")
    #print(f"\tBest policy: {' '.join([str(x) for x in best_policy])}")
    #print(f"\tBest runtime: {best_mean_runtime:.2f}")
    #print(f"\tGap: {best_gap*100:.2f}%")

    # plot the best policy
    plt.plot(range(n), optimal_policy, label="optimal", c="r")
    plt.plot(range(n), best_policy, label="best", c="b")
    plt.legend()
    plt.title(plot_title + "; " + str(instance_short_name))
    plt.text(n/2, max(optimal_policy)/2, f"Opt / Best: {optimal_runtime:.2f} / {best_mean_runtime:.2f} ({best_gap*100:.2f})%")
    plt.savefig(best_policy_plot_file)
    plt.clf()
    
    # ...... making progress plot .....
    progress_plot_file = f"{os.path.dirname(eval_data_fn)}/progress-{instance_short_name}.png"
    
    # cap inf values (for plotting only)
    inf_val = (opt_mean + opt_std) * 2
    
    # some values are not inf but also very large, we will set them as inf
    inf_val = min(inf_val, max(eval_runtime_means))

    # replace inf with inf_val (for plotting only)
    eval_runtime_means = np.asarray([v if v!=np.inf else inf_val for v in eval_runtime_means])
    eval_runtime_stds = np.asarray([v if v!=np.inf else 0 for v in eval_runtime_stds])
    
    # smoothness
    sd_diff = np.std(np.diff(eval_runtime_means)).round(2)
    avg_diff = np.mean(np.diff(eval_runtime_means)).round(2)
    
    # lag one autocorrelation
    lagone = pd.Series(eval_runtime_means).autocorr(lag=1).round(2)

    # area under the curve
    auc = calculate_auc(n, eval_runtime_means, opt_mean)

    fig = plt.figure(figsize=(10,4));

    # plot the optimal
    color_opt = "sandybrown"
    _ = plt.step(eval_timesteps, [opt_mean] * len(eval_timesteps), where='post', label='optimal', ls="--", color=color_opt);
    u = [opt_mean + opt_std] * len(eval_timesteps)
    l = [opt_mean - opt_std] * len(eval_timesteps)
    _ = plt.fill_between(eval_timesteps, u, l, alpha=0.2, step='post', color=color_opt);

    eval_runtime_means = np.clip(eval_runtime_means, 0, inf_val)
    eval_runtime_stds = np.clip(eval_runtime_stds, 0, inf_val)

    # RL
    color_rl = "tab:blue"
    _ = plt.step(eval_timesteps, eval_runtime_means, where='post', label='RL',color=color_rl);
    u = eval_runtime_means + eval_runtime_stds
    u = [min(u[v], inf_val) for v in range(len(u))] # make sure we don't jump over inf_val in the plot
    l = eval_runtime_means - eval_runtime_stds
    _ = plt.fill_between(eval_timesteps, u, l, alpha=0.2, step='post',color=color_rl);

    # plot the inf line
    _ = plt.axhline(y=inf_val, c="red");
    _ = plt.text(0, inf_val, "inf", color="red",
        ha="right", va="center");

    # plot points where we are close to the optimal
    _ = plt.scatter(eval_timesteps[close_to_theory], eval_runtime_means[close_to_theory], color="green");

    _ = plt.xlim([0, max(eval_timesteps)]);
    _ = plt.ylim([max(min(l),0), inf_val+100]);
    _ = plt.legend();
    _ = plt.title(plot_title + "; " + instance_short_name);
    
    _ = plt.savefig(progress_plot_file)
    _ = plt.clf()
    
    # read configs
    exp_dir = os.path.dirname(os.path.dirname(eval_data_fn))
    exp_name = os.path.basename(exp_dir)
    config_file = f"{exp_dir}/config.yml"
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
        # agent config
        agent_config = config["agent"]
        # portfolio size
        instance = instance_set[i]
        n = instance["size"]
        k = n
        if "action_choices" in config["bench"]:
            k = len(config["bench"]["action_choices"])
    
    # print summary results
    results = {"eval_data_fn": eval_data_fn, 
                "exp_name": exp_name,
                "instance": instance, 
                "n": n,
                "k": k,
                "nsteps": nsteps,
                "opt_mean": opt_mean, "opt_std": opt_std, "eval_best_mean": eval_best_mean, "eval_best_std": eval_best_std,
                "n_eval_iterations": n_eval_iterations, "n_hittings": n_hittings, "hitting_ratio": hitting_ratio, 
                "n_eval_iterations_80": n_eval_iterations_80, "n_hittings_80": n_hittings_80, "hitting_ratio_80": hitting_ratio_80,
                "n_eval_iterations_50": n_eval_iterations_50, "n_hittings_50": n_hittings_50, "hitting_ratio_50": hitting_ratio_50, 
                "sd_diff": sd_diff, "avg_diff": avg_diff, "lagone": lagone,
                "auc": auc,
                "best_mean_runtime": best_mean_runtime,
                "best_gap": best_gap,
                "agent_config": agent_config,
                "progress_plot": progress_plot_file, 
                "best_policy_plot": best_policy_plot_file
                }
    
    pprint.pprint(results)

    # store results in file
    output_path = os.path.join(experiment_folder, "results.txt")
    with open(output_path, "w") as f:
        # send pretty-printed dict into the file
        pprint.pprint(results, stream=f)

    print(f"Results written to {output_path}")

