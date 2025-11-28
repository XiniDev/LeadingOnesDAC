import os
import yaml
import sys
import numpy as np

# load trained agents

nSeeds = 5

scriptDir = "../../scripts/"
curDir = os.path.dirname(__file__)
homeDir = os.path.dirname(os.path.dirname(os.path.dirname(curDir)))
dacbenchDir = os.path.abspath(os.path.join(homeDir, "DACBench"))

#setting = "train-default"
setting = "train-gamma0.7-mse_loss"
alias = "evenly_spread"

setting_params = {"train-default": {"gamma": 0.998, "loss_function": "mse_loss", "batchsize": 2048},
                  "train-gamma0.7-mse_loss": {"gamma": 0.7, "loss_function": "mse_loss", "batchsize": 2048}}

sizes = [50, 100, 150]
instance_set_path = "lo_rls_50_100_150_random.csv"

for k in [3,5,10,20]:
    for run_id in range(nSeeds):

        # create experiment folder
        exp_dir = f"{setting}/k{k}-{alias}-run{run_id}"
        if os.path.isdir(exp_dir) is False:
            os.mkdir(exp_dir)

        # experiment config
        seed = int(f"{str(run_id+1)}{str(run_id+1)}")
        exp_params = {
            "n_cores": 1,
            "n_episodes": 1_000_000,
            "n_steps": 1_000_000,
            "eval_interval": 2000,
            "n_eval_episodes_per_instance": 50,
            "save_agent_at_every_eval": True,
            "seed": seed,
            "use_formula": True,
            "use_cuda": False,
            "log_level": 1
            }

        # bench config
        bench_params = {
            "name": "Theory",
            "discrete_action": True,
            "problem": "LeadingOnes",
            "observation_description": "n,f(x)",
            "reward_choice": "imp_minus_evals",
            "seed": seed
            }
        if alias == "evenly_spread":
            action_choices = {}
            for inst_id in range(len(sizes)):
                n = sizes[inst_id]
                action_choices[inst_id] = [i * int(n/k) + 1 for i in range(k)]
        elif alias == "powers_of_2":
            action_choices = [2**i for i in range(k)]
        else:
            action_choices = list(range(1,k+1))
        bench_params["alias"] = alias
        bench_params["action_choices"] = action_choices
        bench_params["instance_set_path"] = instance_set_path

        # eval_env config
        eval_env_params = {
            "reward_choice": "minus_evals",
            "cutoff": 1e5,
            }

        # agent config
        agent_params = {"name": "ddqn_local",
                        "epsilon": 0.2,
                        "begin_learning_after": 10_000,
                        "batch_size": setting_params[setting]["batchsize"],
                        "gamma": setting_params[setting]["gamma"],
                        "loss_function": setting_params[setting]["loss_function"]
        }
        
        # write config to yaml file
        config = {"experiment": exp_params,
                "bench": bench_params,
                "eval_env": eval_env_params,
                "agent": agent_params}
        config_file = f"{exp_dir}/config.yml"
        with open(config_file, 'w') as f:
            yaml.dump(config, f, explicit_start=True)

        # command
        cmd = f"sbatch -export=EXPDIR={exp_dir} run-train.slurm"
        print(cmd)
