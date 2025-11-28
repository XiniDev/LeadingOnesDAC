import os
import yaml
import sys
import numpy as np

nSeeds = 5

scriptDir = "../../scripts/"
curDir = os.path.dirname(__file__)
homeDir = os.path.dirname(os.path.dirname(os.path.dirname(curDir)))
dacbenchDir = os.path.abspath(os.path.join(homeDir, "DACBench"))

expDir = os.path.dirname(curDir)
sys.path.append(expDir)
from info import training_budget

gamma = 0.99
loss_function = "smooth_l1_loss"
epsilon_decay = True
epsilon_decay_end_value = 0.01

#epsilon_decay = False
#epsilon_decay_end_value = 0

cmds = []
for n in [100]:
#for n in [150, 200]:
    for k in [3,10,15,20]:
    #for k in [3,5,8]:
        for alias in ["evenly_spread","initial_segment","powers_of_2"][:2]:
        #for alias in ["evenly_spread"]:
            #for epsilon in [0.2, 0.5]:
            for epsilon in [0.2]:
                for epsilon_decay_end_point in [0.5, 0.7, 0.9]:
                #for epsilon_decay_end_point in [0]:
                    #for batch_size in [2048, 4096, 8192]:
                    for batch_size in [2048]:
                        for run_id in range(nSeeds):

                            # create experiment folder
                            exp_dir = f"n{n}-k{k}-{alias}-epsilon_{epsilon}-epsilon_decay_{epsilon_decay}-epsilon_decay_end_point_{epsilon_decay_end_point}-batch_size_{batch_size}-run{run_id}"
                            if os.path.isdir(exp_dir) is False:
                                os.mkdir(exp_dir)

                            # experiment config
                            seed = int(f"{str(run_id+1)}{str(run_id+1)}")
                            exp_params = {
                                "n_cores": 1,
                                "n_episodes": 1_000_000,
                                "n_steps": training_budget[n],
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
                                action_choices = [i * int(n/k) + 1 for i in range(k)]
                            elif alias == "powers_of_2":
                                action_choices = [2**i for i in range(k)]
                            else:
                                action_choices = list(range(1,k+1))
                            instance_set_path = f"lo_rls_{n}_random.csv"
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
                                            "epsilon": epsilon,
                                            "epsilon_decay": epsilon_decay,
                                            "epsilon_decay_end_point": epsilon_decay_end_point,
                                            "epsilon_decay_end_value":epsilon_decay_end_value,
                                            "begin_learning_after": 10_000,
                                            "batch_size": batch_size,
                                            "gamma": gamma,
                                            "loss_function": loss_function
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
                            extra = ";".join([
                                'eval "$(conda shell.bash hook)"',
                                #"conda init bash",
                                "conda activate leadingones",
                                f"export PYTHONPATH={dacbenchDir}:$PYTHONPATH",
                                f"cd {curDir}"])
                            run_script = os.path.abspath(f"{scriptDir}/run_experiment.py")
                            cmd = f"{extra}; python -u {run_script} -s {os.path.abspath(exp_dir)}/config.yml -o {os.path.abspath(exp_dir)} 2>&1 | tee {os.path.abspath(exp_dir)}/out"
                            cmds.append(cmd)

with open("cmds.txt", "wt") as f:
    f.write("\n".join(cmds))
