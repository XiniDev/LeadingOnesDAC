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
from pathlib import Path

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

def analyze_single_experiment(eval_data_fn, output_dir=None):
    """Analyze a single experiment's results."""
    
    if output_dir is None:
        output_dir = os.path.dirname(eval_data_fn)
    
    eval_data = np.load(eval_data_fn, allow_pickle=True)
    
    instance_set = eval_data["instance_set"].item()
    n_insts = len(eval_data["inst_ids"])
    
    eval_timesteps = eval_data["eval_timesteps"]
    
    all_results = []
    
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
        best_policy_plot_file = f"{output_dir}/best-policy-{instance_short_name}.png"
        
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
        best_policy_timestep = eval_timesteps[best_mean_runtime_id]

        # plot the best policy
        plt.figure(figsize=(8, 6))
        plt.plot(range(n), optimal_policy, label="optimal", c="r")
        plt.plot(range(n), best_policy, label="best", c="b")
        plt.legend()
        plt.title(plot_title + "; " + str(instance_short_name))
        plt.text(n/2, max(optimal_policy)/2, f"Opt / Best: {optimal_runtime:.2f} / {best_mean_runtime:.2f} ({best_gap*100:.2f})%")
        plt.savefig(best_policy_plot_file)
        plt.close()
        
        # ...... making progress plot .....
        progress_plot_file = f"{output_dir}/progress-{instance_short_name}.png"
        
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

        fig = plt.figure(figsize=(10,4))

        # plot the optimal
        color_opt = "sandybrown"
        plt.step(eval_timesteps, [opt_mean] * len(eval_timesteps), where='post', label='optimal', ls="--", color=color_opt)
        u = [opt_mean + opt_std] * len(eval_timesteps)
        l = [opt_mean - opt_std] * len(eval_timesteps)
        plt.fill_between(eval_timesteps, u, l, alpha=0.2, step='post', color=color_opt)

        eval_runtime_means = np.clip(eval_runtime_means, 0, inf_val)
        eval_runtime_stds = np.clip(eval_runtime_stds, 0, inf_val)

        # RL
        color_rl = "tab:blue"
        plt.step(eval_timesteps, eval_runtime_means, where='post', label='RL',color=color_rl)
        u = eval_runtime_means + eval_runtime_stds
        u = [min(u[v], inf_val) for v in range(len(u))] # make sure we don't jump over inf_val in the plot
        l = eval_runtime_means - eval_runtime_stds
        plt.fill_between(eval_timesteps, u, l, alpha=0.2, step='post',color=color_rl)

        # plot the inf line
        plt.axhline(y=inf_val, c="red")
        plt.text(0, inf_val, "inf", color="red", ha="right", va="center")

        # plot points where we are close to the optimal
        plt.scatter(eval_timesteps[close_to_theory], eval_runtime_means[close_to_theory], color="green")

        plt.xlim([0, max(eval_timesteps)])
        plt.ylim([max(min(l),0), inf_val+100])
        plt.legend()
        plt.title(plot_title + "; " + instance_short_name)
        
        plt.savefig(progress_plot_file)
        plt.close()
        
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
        
        # Get seed if available
        seed_file = f"{exp_dir}/seed.txt"
        seed = None
        if os.path.exists(seed_file):
            with open(seed_file, "r") as f:
                seed_line = f.readline().strip()
                seed = int(seed_line.split(": ")[1])
        
        # compile results
        results = {
            "eval_data_fn": eval_data_fn, 
            "exp_name": exp_name,
            "seed": seed,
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
            "best_policy_timestep": best_policy_timestep,
            "agent_config": agent_config,
            "progress_plot": progress_plot_file, 
            "best_policy_plot": best_policy_plot_file
        }
        
        all_results.append(results)
    
    return all_results

def aggregate_results(all_run_results):
    """Aggregate results across multiple runs."""
    
    # Extract numeric metrics for aggregation
    metrics_to_aggregate = [
        'eval_best_mean', 'eval_best_std',
        'hitting_ratio', 
        'hitting_ratio_80',
        'hitting_ratio_50',
        'sd_diff', 'avg_diff', 'lagone',
        'auc',
        'best_mean_runtime',
        'best_gap',
        "best_policy_timestep"
    ]
    
    aggregated = {}
    
    for metric in metrics_to_aggregate:
        values = [result[metric] for run in all_run_results for result in run]
        aggregated[f"{metric}_mean"] = np.mean(values)
        aggregated[f"{metric}_std"] = np.std(values)
        aggregated[f"{metric}_min"] = np.min(values)
        aggregated[f"{metric}_max"] = np.max(values)
    
    # Add non-numeric info from first result
    first_result = all_run_results[0][0]
    aggregated['exp_name'] = first_result['exp_name']
    aggregated['instance'] = first_result['instance']
    aggregated['n'] = first_result['n']
    aggregated['k'] = first_result['k']
    aggregated['nsteps'] = first_result['nsteps']
    aggregated['opt_mean'] = first_result['opt_mean']
    aggregated['opt_std'] = first_result['opt_std']
    aggregated['agent_config'] = first_result['agent_config']
    aggregated['n_runs'] = len(all_run_results)
    
    return aggregated

# def create_comparison_plots(experiment_folder, seed_dirs):
#     """Create plots comparing performance across multiple runs."""
    
#     all_eval_data = []
#     seeds = []
    
#     # Load all evaluation data
#     for seed_dir in seed_dirs:
#         eval_data_fn = os.path.join(seed_dir, "eval", "evaluations.npz")
#         if os.path.exists(eval_data_fn):
#             eval_data = np.load(eval_data_fn, allow_pickle=True)
#             all_eval_data.append(eval_data)
#             seeds.append(os.path.basename(seed_dir))
    
#     if not all_eval_data:
#         return
    
#     # Create comparison plot for first instance
#     plt.figure(figsize=(12, 6))
    
#     # Get common data
#     eval_timesteps = all_eval_data[0]["eval_timesteps"]
#     opt_mean = all_eval_data[0]["optimal_runtime_means"][0]
#     opt_std = all_eval_data[0]["optimal_runtime_stds"][0]
    
#     # Plot optimal
#     plt.step(eval_timesteps, [opt_mean] * len(eval_timesteps), where='post', 
#              label='optimal', ls="--", color="sandybrown", linewidth=2)
    
#     # Plot each run
#     colors = plt.cm.tab10(np.linspace(0, 1, len(all_eval_data)))
    
#     for i, (eval_data, seed, color) in enumerate(zip(all_eval_data, seeds, colors)):
#         eval_runtime_means = [ls[0] for ls in eval_data["eval_runtime_means"]]
#         eval_runtime_means = [np.absolute(v) for v in eval_runtime_means]
        
#         # Cap inf values for plotting
#         inf_val = (opt_mean + opt_std) * 2
#         eval_runtime_means = [v if v!=np.inf else inf_val for v in eval_runtime_means]
#         print(eval_runtime_means)
        
#         plt.step(eval_timesteps, eval_runtime_means, where='post', 
#                 label=f'Run {i+1} (seed: {seed[:8]}...)', color=color, alpha=0.7)
    
#     # Calculate and plot mean across runs
#     all_means = []
#     for eval_data in all_eval_data:
#         means = [ls[0] for ls in eval_data["eval_runtime_means"]]
#         means = [np.absolute(v) for v in means]
#         means = [v if v!=np.inf else inf_val for v in means]
#         all_means.append(means)
    
#     mean_across_runs = np.mean(all_means, axis=0)
#     std_across_runs = np.std(all_means, axis=0)
    
#     plt.step(eval_timesteps, mean_across_runs, where='post', 
#              label='Mean across runs', color='black', linewidth=2)
#     plt.fill_between(eval_timesteps, 
#                      mean_across_runs - std_across_runs, 
#                      mean_across_runs + std_across_runs, 
#                      alpha=0.2, step='post', color='black')
    
#     plt.xlim([0, max(eval_timesteps)])
#     plt.xlabel('Training Steps')
#     plt.ylabel('Runtime')
#     plt.title('Learning Progress Across Multiple Runs')
#     plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
#     plt.tight_layout()
    
#     comparison_plot_file = os.path.join(experiment_folder, "comparison_plot.png")
#     plt.savefig(comparison_plot_file, dpi=150, bbox_inches='tight')
#     plt.close()
    
#     print(f"Comparison plot saved to {comparison_plot_file}")

def create_comparison_plots(experiment_folder, seed_dirs):
    """Create plots comparing performance across multiple runs."""
    
    all_eval_data = []
    seeds = []
    
    # Load all evaluation data
    for seed_dir in seed_dirs:
        eval_data_fn = os.path.join(seed_dir, "eval", "evaluations.npz")
        if os.path.exists(eval_data_fn):
            eval_data = np.load(eval_data_fn, allow_pickle=True)
            all_eval_data.append(eval_data)
            seeds.append(os.path.basename(seed_dir))
    
    if not all_eval_data:
        return
    
    # Create comparison plot for first instance
    fig = plt.figure(figsize=(10, 4))
    
    # Get common data
    eval_timesteps = all_eval_data[0]["eval_timesteps"]
    opt_mean = all_eval_data[0]["optimal_runtime_means"][0]
    opt_std = all_eval_data[0]["optimal_runtime_stds"][0]
    
    # Set inf_val for capping
    inf_val = (opt_mean + opt_std) * 2
    
    # Plot optimal with fill_between
    color_opt = "sandybrown"
    plt.step(eval_timesteps, [opt_mean] * len(eval_timesteps), where='post', 
             label='optimal', ls="--", color=color_opt, linewidth=2)
    u = [opt_mean + opt_std] * len(eval_timesteps)
    l = [opt_mean - opt_std] * len(eval_timesteps)
    plt.fill_between(eval_timesteps, u, l, alpha=0.2, step='post', color=color_opt)
    
    # Calculate mean and std across runs
    all_means = []
    for eval_data in all_eval_data:
        means = [ls[0] for ls in eval_data["eval_runtime_means"]]
        means = [np.absolute(v) for v in means]
        means = [v if v!=np.inf else inf_val for v in means]
        all_means.append(means)
    
    mean_across_runs = np.mean(all_means, axis=0)
    std_across_runs = np.std(all_means, axis=0)
    
    # Clip values to avoid plotting issues
    mean_across_runs = np.clip(mean_across_runs, 0, inf_val)
    std_across_runs = np.clip(std_across_runs, 0, inf_val)
    
    # Plot RL (mean across runs) with fill_between
    color_rl = "tab:blue"
    plt.step(eval_timesteps, mean_across_runs, where='post', 
             label='RL (Mean across runs)', color=color_rl, linewidth=2)
    u = mean_across_runs + std_across_runs
    u = [min(u[v], inf_val) for v in range(len(u))]  # make sure we don't jump over inf_val in the plot
    l = mean_across_runs - std_across_runs
    plt.fill_between(eval_timesteps, u, l, alpha=0.2, step='post', color=color_rl)
    
    # Plot individual runs with lighter colors
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_eval_data)))
    for i, (eval_data, seed, color) in enumerate(zip(all_eval_data, seeds, colors)):
        eval_runtime_means = [ls[0] for ls in eval_data["eval_runtime_means"]]
        eval_runtime_means = [np.absolute(v) for v in eval_runtime_means]
        eval_runtime_means = [v if v!=np.inf else inf_val for v in eval_runtime_means]
        
        plt.step(eval_timesteps, eval_runtime_means, where='post', 
                label=f'Run {i+1} (seed: {seed[:8]}...)', color=color, alpha=0.3, linewidth=1)
    
    # Plot the inf line
    plt.axhline(y=inf_val, c="red")
    plt.text(0, inf_val, "inf", color="red", ha="right", va="center")
    
    # Plot points where we are close to the optimal (optional - you may need to define close_to_theory)
    # You can uncomment and modify this if you have the close_to_theory logic
    # close_to_theory = np.abs(mean_across_runs - opt_mean) < opt_std
    # plt.scatter(eval_timesteps[close_to_theory], mean_across_runs[close_to_theory], color="green")
    
    # Set limits and labels
    plt.xlim([0, max(eval_timesteps)])
    plt.ylim([max(min(l), 0), inf_val + 100])
    plt.xlabel('Training Steps')
    plt.ylabel('Runtime')
    plt.title('Learning Progress Across Multiple Runs')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    comparison_plot_file = os.path.join(experiment_folder, "comparison_plot.png")
    plt.savefig(comparison_plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plot saved to {comparison_plot_file}")

def main():
    # Check if this is a repeated experiment or single run
    subdirs = [d for d in os.listdir(experiment_folder) 
               if os.path.isdir(os.path.join(experiment_folder, d)) and d.isdigit()]
    
    if subdirs:  # This is a repeated experiment
        print(f"Detected repeated experiment with {len(subdirs)} runs")
        
        all_run_results = []
        
        # Analyze each run
        for seed_dir in sorted(subdirs):
            print(f"\nAnalyzing run with seed {seed_dir}...")
            eval_data_fn = os.path.join(experiment_folder, seed_dir, "eval", "evaluations.npz")
            
            if os.path.exists(eval_data_fn):
                run_results = analyze_single_experiment(eval_data_fn)
                all_run_results.append(run_results)
                
                # Save individual results
                output_path = os.path.join(experiment_folder, seed_dir, "results.txt")
                with open(output_path, "w") as f:
                    for result in run_results:
                        pprint.pprint(result, stream=f)
                        f.write("\n" + "="*80 + "\n")
                print(f"Individual results written to {output_path}")
        
        # Create aggregated results
        if all_run_results:
            aggregated = aggregate_results(all_run_results)
            
            # Save aggregated results
            with open(os.path.join(experiment_folder, "aggregated.pkl"), "wb") as f:
                pickle.dump(aggregated, f)
            agg_output_path = os.path.join(experiment_folder, "aggregated_results.txt")
            with open(agg_output_path, "w") as f:
                f.write("AGGREGATED RESULTS ACROSS ALL RUNS\n")
                f.write("="*80 + "\n\n")
                pprint.pprint(aggregated, stream=f)
            
            # Print summary
            print("\n" + "="*80)
            print("AGGREGATED RESULTS SUMMARY")
            print("="*80)
            print(f"Number of runs: {aggregated['n_runs']}")
            print(f"Best gap: {aggregated['best_gap_mean']*100:.2f}% ± {aggregated['best_gap_std']*100:.2f}%")
            print(f"Best policy timestep: {int(aggregated['best_policy_timestep_mean'])} ± {int(aggregated['best_policy_timestep_std'])}")
            print(f"Hitting ratio: {aggregated['hitting_ratio_mean']:.3f} ± {aggregated['hitting_ratio_std']:.3f}")
            print(f"AUC: {aggregated['auc_mean']:.2f} ± {aggregated['auc_std']:.2f}")
            
            print(f"\nAggregated results written to {agg_output_path}")
            
            # Create comparison plots
            seed_dirs_full = [os.path.join(experiment_folder, d) for d in subdirs]
            create_comparison_plots(experiment_folder, seed_dirs_full)
        
    else:  # This is a single run
        print("Detected single experiment run")
        eval_data_fn = os.path.join(experiment_folder, "eval", "evaluations.npz")
        
        if os.path.exists(eval_data_fn):
            results = analyze_single_experiment(eval_data_fn)
            
            # Print and save results
            for result in results:
                pprint.pprint(result)
                print("\n" + "="*80 + "\n")
            
            # Save results
            output_path = os.path.join(experiment_folder, "results.txt")
            with open(output_path, "w") as f:
                for result in results:
                    pprint.pprint(result, stream=f)
                    f.write("\n" + "="*80 + "\n")
            
            print(f"Results written to {output_path}")
        else:
            print(f"Error: Could not find evaluations.npz in {experiment_folder}")

if __name__ == "__main__":
    main()