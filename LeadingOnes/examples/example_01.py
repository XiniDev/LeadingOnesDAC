from dacbench.benchmarks import TheoryBenchmark
from dacbench.envs.policies.theory.theory_policies import TheoryOptimalAgent, TheoryOptimalDiscreteAgent
from dacbench.agents import DynamicRandomAgent

import sys
import os
import shutil
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from scripts.runtime_calculation import expected_run_time, variance_in_run_time
from scripts.ddqn_local.ddqn import DQN, LeadingOnesEval


"""
In this example, we will train a DDQN agent on a LeadingOnes scenario with n=50 (problem size), k=3 (portfolio size), evenly spread (portfolio type), and with a random initial solution.
To monitor the progress of the training, we will evaluate the currently trained policy at every 2000 training steps. 
A useful feature: at each evaluation, instead of running the policy multiple times and collecting empirical mean/std of the policy's performance, we will use a formula to calculate theoretical mean/std of the policy's performance. This would help to significantly reduce the computational cost of the experiment.
"""

# benchmark configuration
bench_config = {
    "instance_set_path": "lo_rls_50_random.csv", # n=50, the initial solution is generated u.a.r
    "action_choices": [1, 17, 33] # action choices for evenly spread portfolio, given that n=50 and k=3
}

# random seed
seed = 42

# create enviroment for the training
bench = TheoryBenchmark(config=bench_config)
train_env = bench.get_environment(test_env=False) # enviroment used for generating training samples. When test_env is False, each episode will be capped by 0.8*n^2 (as stated in our paper). This is to avoid wasting too much time on bad policies (where each episode can take extremely long to finish).
eval_env = bench.get_environment(test_env=True) # enviroment used for the evaluation. When test_env is True, each episode won't be capped. Note that this doesn't matter when formula is used (as in this example) since we never run the policy.


# initialise a DDQN agent
out_dir = "./example-01-ddqn-output"  # where training' results are saved
state_dim = train_env.observation_space.shape[0]
action_dim = train_env.action_space.n
if os.path.isdir(out_dir):
    shutil.rmtree(out_dir)
os.mkdir(out_dir)
agent = DQN(state_dim, action_dim, env=train_env, eval_env=eval_env, out_dir=out_dir, gamma=0.95, seed=seed)

# start the training, using formula for the evaluation (use_formula=True)
# we will train for 10_000 steps
print("\nTraining a DDQN agent...")
best_model_path = agent.train(
    episodes=1_000_000,  # set this number to a very large number, so max_env_time_steps is used as training limit
    max_train_time_steps=10_000,
    eval_every_n_steps=1000,
    begin_learning_after=2000,
    batch_size=2048,
    use_formula=True
)
print(f"Training is complete. The best policy is saved to {best_model_path}")

# create an evaluation environment
test_env = bench.get_environment(test_env=True) # when test_env is True, each episode won't be capped. Note that this doesn't matter when formula is used (as in this example) since we never run the policy.

# load the best trained model
print("\nLoading the best trained DDQN agent...")
eval_agent = DQN(state_dim, action_dim, env=test_env)
eval_agent.load(best_model_path)

# evaluate the best trained policy on n=50, k=3 and evenly_spread portfolio setting. 
# we will use formula for the evaluation
print("\nEvaluating on n=50, k=3 and evenly_spead portfolio setting...")
evaluator = LeadingOnesEval(eval_env=eval_env, agent=eval_agent, use_formula=True)
runtime_means, runtime_stds = evaluator.eval(1)
# get the corresponding optimal mean/std
optimal_runtime_means, optimal_runtime_stds = evaluator.optimal_runtime_means, evaluator.optimal_runtime_stds
# calculate optimality gap. This is a single-instance scenario, so there is only one mean/std value returned by the evaluator.
optimality_gap = (runtime_means[0] - optimal_runtime_means[0]) / optimal_runtime_means[0] * 100
print(f"Optimality gap (%): {optimality_gap:.4f}")

# evaluate the trained policy on an unseen problem size (n=100) 
print("\nEvaluating on n=100, k=3 and evenly_spead portfolio setting...")
bench_config = {
    "instance_set_path": "lo_rls_50_random.csv", # n=50, the initial solution is generated u.a.r
    "action_choices": [1, 34, 67] # action choices for evenly spread portfolio, given that n=100 and k=3
}
bench = TheoryBenchmark(config=bench_config)
eval_env = bench.get_environment(test_env=True) 
evaluator = LeadingOnesEval(eval_env=eval_env, agent=eval_agent, use_formula=True)
runtime_means, runtime_stds = evaluator.eval(1)
# get the corresponding optimal mean/std
optimal_runtime_means, optimal_runtime_stds = evaluator.optimal_runtime_means, evaluator.optimal_runtime_stds
# calculate optimality gap. This is a single-instance scenario, so there is only one mean/std value returned by the evaluator.
optimality_gap = (runtime_means[0] - optimal_runtime_means[0]) / optimal_runtime_means[0] * 100
print(f"Optimality gap (%): {optimality_gap:.4f}")

