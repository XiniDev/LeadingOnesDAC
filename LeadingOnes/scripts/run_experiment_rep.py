import os
# tell all BLAS/OpenMP backends to only use 1 thread per process
os.environ["OMP_NUM_THREADS"]   = "1"
os.environ["MKL_NUM_THREADS"]   = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
# also tell PyTorch itself to only use 1 thread
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import argparse
# import os

import gymnasium as gym
import sys

sys.path.append(os.path.dirname(__file__))
import shutil
import time
import random
import numpy as np

# import torch
from torch.nn import functional as F

from concurrent.futures import ProcessPoolExecutor, as_completed

from ddqn_local.ddqn import DQN
from ddqn_local.tdqn import TDQN as TDQN
from ddqn_local.tdqn_original import TDQN as TDQNOriginal
from utils import make_env, read_config

from ddqn_local.dyna_ddqn import DynaDQN

class TorchFQFEnvWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        # sample once to infer true obs shape
        sample, _ = env.reset()
        flat = np.array(sample).ravel()
        # tell Gym/PTA that this is the new shape
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=flat.shape,
            dtype=flat.dtype
        )

    def reset(self, **kwargs):
        # Gymnasium API returns (obs, info)
        obs, _ = self.env.reset(**kwargs)
        return np.array(obs).ravel()

    def step(self, action):
        out = self.env.step(action)
        # Gymnasium step: (obs, reward, terminated, truncated, info)
        if len(out) == 5:
            obs, reward, terminated, truncated, info = out
            done = terminated or truncated
        else:
            obs, reward, done, info = out
        return np.array(obs).ravel(), reward, done, info

def run_single_experiment(config_yml_fn, out_dir, seed=None):

    (
        exp_params,
        bench_params,
        agent_params,
        train_env_params,
        eval_env_params,
    ) = read_config(config_yml_fn)

    # Set random seeds if provided
    if seed is None:
        seed = exp_params["seed"]

    if exp_params["n_cores"] > 1:
        print("WARNING: n_cores>1 is not yet supported")

    log_dir = f"{out_dir}"
    tb_log_dir = f"{out_dir}/tb_logs"
    if os.path.isdir(out_dir) is False:
        os.mkdir(out_dir)
    if (os.path.isfile(out_dir + "/config.yml") is False) or (os.path.samefile(config_yml_fn, out_dir + "/config.yml") is False):
        shutil.copyfile(config_yml_fn, out_dir + "/config.yml")

    if exp_params["use_formula"]:
        print("Using formula for evaluation (instead of running the algorithm itself)")

    # get state_dim and action_dim
    temp_env = make_env(bench_params, train_env_params)
    s = temp_env.reset()
    print(temp_env.observation_space)  # DEBUG
    print(s)  # DEBUG
    state_dim = len(s)
    if isinstance(temp_env.action_space, gym.spaces.Discrete):
        action_dim = temp_env.action_space.n
    else:
        action_dim = temp_env.action_space.shape[0]

    # create train_env and eval_env
    train_env = make_env(bench_params, train_env_params)
    eval_env = make_env(bench_params, eval_env_params)

    # get loss function
    assert agent_params["loss_function"] in ["mse_loss", "smooth_l1_loss"]
    loss_function = getattr(F, agent_params["loss_function"])

    # start the training for ddqn_local agent
    if agent_params["name"] == "ddqn_local":
        agent = DQN(
            state_dim=state_dim,
            action_dim=action_dim,
            env=train_env,
            eval_env=eval_env,
            out_dir=out_dir,
            gamma=agent_params["gamma"],
            loss_function=loss_function,
            seed=seed,
        )
        print(agent.__dict__)
        agent.train(
            episodes=exp_params["n_episodes"],
            max_env_time_steps=int(1e9),
            epsilon=agent_params["epsilon"],
            epsilon_decay=agent_params["epsilon_decay"],
            epsilon_decay_end_point=agent_params["epsilon_decay_end_point"],
            epsilon_decay_end_value=agent_params["epsilon_decay_end_value"],
            eval_every_n_steps=exp_params["eval_interval"],
            save_agent_at_every_eval=exp_params["save_agent_at_every_eval"],
            n_eval_episodes_per_instance=exp_params["n_eval_episodes_per_instance"],
            max_train_time_steps=exp_params["n_steps"],
            begin_learning_after=agent_params["begin_learning_after"],
            batch_size=agent_params["batch_size"],
            log_level=exp_params["log_level"],
            use_formula=exp_params["use_formula"]
        )

    elif agent_params["name"] == "tdqn_local":
        assert "skip_dim" in agent_params
        assert "skip_batch_size" in agent_params
        agent = TDQN(
            state_dim=state_dim,
            action_dim=action_dim,
            skip_dim=agent_params["skip_dim"],
            env=train_env,
            eval_env=eval_env,
            out_dir=out_dir,
            gamma=agent_params["gamma"],
            loss_function=loss_function,
            seed=seed,
        )
        print(agent.__dict__)
        agent.train(
            episodes=exp_params["n_episodes"],
            max_env_time_steps=int(1e9),
            epsilon=agent_params["epsilon"],
            epsilon_decay=agent_params["epsilon_decay"],
            epsilon_decay_end_point=agent_params["epsilon_decay_end_point"],
            epsilon_decay_end_value=agent_params["epsilon_decay_end_value"],
            eval_every_n_steps=exp_params["eval_interval"],
            save_agent_at_every_eval=exp_params["save_agent_at_every_eval"],
            n_eval_episodes_per_instance=exp_params["n_eval_episodes_per_instance"],
            max_train_time_steps=exp_params["n_steps"],
            begin_learning_after=agent_params["begin_learning_after"],
            batch_size=agent_params["batch_size"],
            skip_batch_size=agent_params["skip_batch_size"],
            log_level=exp_params["log_level"],
            use_formula=exp_params["use_formula"]
        )

    elif agent_params["name"] == "tdqn_original":
        assert "skip_dim" in agent_params
        assert "skip_batch_size" in agent_params
        agent = TDQNOriginal(
            state_dim=state_dim,
            action_dim=action_dim,
            skip_dim=agent_params["skip_dim"],
            env=train_env,
            eval_env=eval_env,
            out_dir=out_dir,
            gamma=agent_params["gamma"],
            loss_function=loss_function,
            seed=seed,
        )
        print(agent.__dict__)
        agent.train(
            episodes=exp_params["n_episodes"],
            max_env_time_steps=int(1e9),
            epsilon=agent_params["epsilon"],
            epsilon_decay=agent_params["epsilon_decay"],
            epsilon_decay_end_point=agent_params["epsilon_decay_end_point"],
            epsilon_decay_end_value=agent_params["epsilon_decay_end_value"],
            eval_every_n_steps=exp_params["eval_interval"],
            save_agent_at_every_eval=exp_params["save_agent_at_every_eval"],
            n_eval_episodes_per_instance=exp_params["n_eval_episodes_per_instance"],
            max_train_time_steps=exp_params["n_steps"],
            begin_learning_after=agent_params["begin_learning_after"],
            batch_size=agent_params["batch_size"],
            skip_batch_size=agent_params["skip_batch_size"],
            log_level=exp_params["log_level"],
            use_formula=exp_params["use_formula"]
        )

    elif agent_params["name"] == "dyna_ddqn_local":
        agent = DynaDQN(
            state_dim=state_dim,
            action_dim=action_dim,
            env=train_env,
            eval_env=eval_env,
            out_dir=out_dir,
            gamma=agent_params["gamma"],
            loss_function=loss_function,
            seed=seed,
            # Dyna parameters
            late_sa_concat=agent_params.get("late_sa_concat", False),
            use_embedding=agent_params.get("use_embedding", False),
            hidden_scale=agent_params.get("hidden_scale", 0),
            regularisation=agent_params.get("regularisation", "none"),
            reg_wd=agent_params.get("reg_wd", 0.0),
            reg_exclude_bias_1d=agent_params.get("reg_exclude_bias_1d", False),
            expectation_losses=agent_params.get("expectation_losses", False),
            expectation_losses_alpha=agent_params.get("expectation_losses_alpha", 0.5),
            expectation_losses_mid=agent_params.get("expectation_losses_mid", 0.4),
            expectation_losses_end=agent_params.get("expectation_losses_end", 0.8),
            compute_rewards_dones=agent_params.get("compute_rewards_dones", False),
            bellman_approx=agent_params.get("bellman_approx", False),
            loss_ratio=agent_params.get("loss_ratio", [1.0, 1.0, 1.0]),
            adaptive_planning=agent_params.get("adaptive_planning", "none"),
            n_planning_steps=agent_params.get("n_planning_steps", 10),
            n_planning_steps_range=agent_params.get("n_planning_steps_range", [1, 10]),
            adaptive_planning_end=agent_params.get("adaptive_planning_end", 0.5),
            model_learning_rate=agent_params.get("model_learning_rate", 0.001),
            action_selection=agent_params.get("action_selection", "random"),
            action_selection_epsilon=agent_params.get("action_selection_epsilon", 0.2),
            # Priority sweeping parameters
            prioritized_sweeping=agent_params.get("prioritized_sweeping", False),
            ps_theta=agent_params.get("ps_theta", 0.001),
            ps_epsilon_opt=agent_params.get("ps_epsilon_opt", 0.01),
            ps_max_queue_size=agent_params.get("ps_max_queue_size", 1000),
            ps_identity_fallback=agent_params.get("ps_identity_fallback", False),
            # Dyna Q+
            dyna_q_plus=agent_params.get("dyna_q_plus", False),
            dqplus_kappa=agent_params.get("dqplus_kappa", 0.001),
            dqplus_bonus_fn=agent_params.get("dqplus_bonus_fn", "sqrt")

        )
        print(agent.__dict__)
        agent.train(
            episodes=exp_params["n_episodes"],
            max_env_time_steps=int(1e9),
            epsilon=agent_params["epsilon"],
            epsilon_decay=agent_params["epsilon_decay"],
            epsilon_decay_end_point=agent_params["epsilon_decay_end_point"],
            epsilon_decay_end_value=agent_params["epsilon_decay_end_value"],
            eval_every_n_steps=exp_params["eval_interval"],
            save_agent_at_every_eval=exp_params["save_agent_at_every_eval"],
            n_eval_episodes_per_instance=exp_params["n_eval_episodes_per_instance"],
            max_train_time_steps=exp_params["n_steps"],
            begin_learning_after=agent_params["begin_learning_after"],
            batch_size=agent_params["batch_size"],
            log_level=exp_params["log_level"],
            use_formula=exp_params["use_formula"]
        )

    else:
        print(f"Sorry, agent {agent_params['name']} is not yet supported")

    return


def main():
    start_time = time.time()

    random.seed(None)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir", "-o", type=str, default="output", help="output folder"
    )
    parser.add_argument(
        "--setting-file", "-s", type=str, help="yml file with all settings"
    )
    parser.add_argument(
        "--repeat", "-r", type=int, help="repeat experiments x times"
    )
    args = parser.parse_args()

    config_yml_fn = args.setting_file

    # Handle repeat experiments
    reps = args.repeat
    if reps is not None and reps > 1:
        print(f"Running experiment {reps} times")

        # Create main output directory
        main_out_dir = args.out_dir
        if not os.path.exists(main_out_dir):
            os.makedirs(main_out_dir)

        # Save a copy of the config in the main directory
        shutil.copyfile(config_yml_fn, os.path.join(main_out_dir, "config.yml"))

        # Keep track of all seeds used
        all_seeds = []
        futures = []

        # Run experiments with different seeds
        with ProcessPoolExecutor(max_workers=min(reps, os.cpu_count() or 1)) as exe:
            for i in range(reps):
                # Generate a random seed for this run using OS randomness
                # This ensures truly random seeds even when running multiple times quickly
                seed = int.from_bytes(os.urandom(4), 'big')
                all_seeds.append(seed)
                print(f"\n{'='*50}")
                print(f"Run {i+1}/{reps} with seed: {seed}")
                print(f"{'='*50}\n")

                # Create subdirectory named with the seed
                run_out_dir = os.path.join(main_out_dir, str(seed))

                # Run single experiment
                os.makedirs(run_out_dir, exist_ok=True)
                futures.append(
                    exe.submit(run_single_experiment, config_yml_fn, run_out_dir, seed)
                )

                # Save seed information to a file in the run directory
                with open(os.path.join(run_out_dir, "seed.txt"), "w") as f:
                    f.write(f"Random seed: {seed}\n")
                    f.write(f"Run number: {i+1}/{reps}\n")

            # Wait for all to finish (and raise on any exception)
            for fut in as_completed(futures):
                fut.result()

        # Create a summary file in the main directory after all runs complete
        with open(os.path.join(main_out_dir, "experiment_summary.txt"), "w") as f:
            f.write(f"Experiment repeated {reps} times\n")
            f.write(f"Configuration file: {config_yml_fn}\n")
            f.write(f"Total runtime: {time.time() - start_time:.2f} seconds\n")
            f.write(f"Average time per run: {(time.time() - start_time) / reps:.2f} seconds\n")
            f.write("\nRun directories (named by seed):\n")
            for seed in all_seeds:
                f.write(f"  - {seed}\n")

    else:
        # Single run (no repeat)
        if reps == 1:
            print("Note: -r 1 specified, running single experiment")

        out_dir = args.out_dir
        run_single_experiment(config_yml_fn, out_dir)

    total_time = time.time() - start_time
    print(f"Total runtime: {total_time}")

if __name__ == "__main__":
    main()