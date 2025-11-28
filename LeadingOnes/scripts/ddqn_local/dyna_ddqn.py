import pickle
import gzip

from typing import Union

import scipy.signal
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable
from itertools import count
from collections import namedtuple
import time
import sys
import os
import json
from collections import defaultdict
import heapq

sys.path.append(os.path.dirname(__file__))

from ddqn import (
    device, 
    tt, 
    soft_update, 
    hard_update, 
    Q, 
    ReplayBuffer,
    DQN
)

from leadingones_eval import LeadingOnesEval

class EnvironmentModel(nn.Module):
    """
    NN model for predicting next state and reward given current state and action
    """
    def __init__(self, 
                 state_dim,
                 action_dim,
                 output_dim,
                 hidden_dim=0,
                 late_sa_concat=False,
                 use_embedding=False,
                 compute_rewards_dones=False):
        super(EnvironmentModel, self).__init__()

        self.late_sa_concat = late_sa_concat
        self.use_embedding = use_embedding
        self.compute_rewards_dones = compute_rewards_dones

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.input_dim = 1 + self.action_dim
        self.output_dim = output_dim

        if hidden_dim == 0:
            self.hidden_dim = int((self.input_dim + self.output_dim) * 2 / 3)
        else:
            self.hidden_dim = hidden_dim

        # Concat computed hidden layer vs concat state and action on first layer
        if self.late_sa_concat:
            self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        else:
            self.h_s = nn.Linear(self.state_dim, self.hidden_dim)
            if self.use_embedding:
                self.h_a = nn.Embedding(self.action_dim, self.hidden_dim)
            else:
                self.h_a = nn.Linear(self.action_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Separate heads for next state and reward prediction
        self.next_state_head = nn.Linear(self.hidden_dim, self.output_dim)

        if not self.compute_rewards_dones:
            self.reward_vec_head = nn.Linear(self.hidden_dim, self.output_dim)
            self.done_vec_head = nn.Linear(self.hidden_dim, self.output_dim)
        else:
            self.reward_vec_head = None
            self.done_vec_head = None

    def forward(self, state, action):
        # Batch training, use one-hot encoding
        # State is in the format: tensor([[n, l], ...])
        # Actions is in the format: tensor([k, ...])

        # l_norm : Normalised scalar for states (omitting n -> l/n)
        # k_oh : One hot encoding for actions

        n = state[:, 0].float()
        l = state[:, 1].float()
        l_norm = (l / n).unsqueeze(1)

        k_oh = (
            F.one_hot(action.long(), num_classes=self.action_dim)
            .float()
            .to(state.device)
        )

        if self.late_sa_concat:
            x = torch.cat([l_norm, k_oh], dim=1)
            x = F.relu(self.fc1(x))
        else:
            action_proj = action.long() if self.use_embedding else k_oh
            x = F.relu(self.h_s(state) + self.h_a(action_proj))

        h = F.relu(self.fc2(x))

        # Next state, reward, and dones are stochastic (a distribution of s', r, d can happen from any pair (s, a))
        # Get raw logits for training next state (CE loss)
        # All returns are in [B, n+1] size, because B for batch size, and n+1 possible outcomes for each pair (s, a)
        next_state_logits = self.next_state_head(h)

        if not self.compute_rewards_dones:
            reward_vec = self.reward_vec_head(h)
            done_logits_vec = self.done_vec_head(h)
        else:
            reward_vec = None
            done_logits_vec = None

        return next_state_logits, reward_vec, done_logits_vec

class DynaDQN(DQN):
    """
    Simple Dyna double DQN Agent
    """
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        env: gym.Env,
        eval_env: gym.Env = None,
        extra_eval_env: gym.Env = None,
        vision: bool = False,
        out_dir: str = "./output/",
        gamma: float = 0.99,
        loss_function = F.mse_loss,
        use_double_dqn = True,
        seed: int = 42,
        # Dyna parameters
        late_sa_concat: bool = False,
        use_embedding: bool = False,
        hidden_scale: int = 0,
        regularisation: str = "none",
        reg_wd: float = 0.0,
        reg_exclude_bias_1d: bool = False,
        expectation_losses: bool = False,
        expectation_losses_alpha: Union[float, list[float, float, float]] = 0.5,
        expectation_losses_mid: float = 0.4,
        expectation_losses_end: float = 0.8,
        compute_rewards_dones: bool = False,
        bellman_approx: bool = False,
        loss_ratio: list[float, float, float] = [1.0, 1.0, 1.0],
        adaptive_planning: str = "none",
        n_planning_steps: int = 10,
        n_planning_steps_range: list[int, int] = [1, 10],
        adaptive_planning_end: float = 0.5,
        model_learning_rate: float = 0.001,
        action_selection: str = "random",
        action_selection_epsilon: float = 0.2,
        prioritized_sweeping: bool = False,
        ps_theta: float = 1e-3,
        ps_epsilon_opt: float = 1e-2,
        ps_max_queue_size: int = 1000,
        ps_identity_fallback: bool = False,
        dyna_q_plus: bool = False,
        dqplus_kappa: float = 1e-3,
        dqplus_bonus_fn: str = "sqrt",
    ):
        """
        Initialize the Dyna DQN Agent
        :param state_dim: dimensionality of the input states
        :param action_dim: dimensionality of the output actions
        :param gamma: discount factor
        :param env: environment to train on
        :param eval_env: environment to evaluate on
        :param extra_eval_env: another environment to evaluate on (optional)
        :param vision: boolean flag to indicate if the input state is an image or not
        :param compute_rewards_dones: boolean flag to indicate if it should directly use the formula for rewards and dones
        :param n_planning_steps: number of planning steps to perform per real step
        :param model_learning_rate: learning rate for the environment model
        """
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            env=env,
            eval_env=eval_env,
            extra_eval_env=extra_eval_env,
            vision=vision,
            out_dir=out_dir,
            gamma=gamma,
            loss_function=loss_function,
            use_double_dqn=use_double_dqn,
            seed=seed
        )

        # Environment model architecture
        self.late_sa_concat = late_sa_concat

        # Initialize environment model
        # Because the way that the state is defined [n, l], can use the state instead of state_dim for defining the env model dimensions
        state = self._env.get_state()

        self.expectation_losses = expectation_losses
        self.expectation_losses_alpha = expectation_losses_alpha
        self._el_alpha = (float(expectation_losses_alpha)
                        if isinstance(expectation_losses_alpha, (int, float))
                        else float(expectation_losses_alpha[0]))
        self.expectation_losses_mid = expectation_losses_mid
        self.expectation_losses_end = expectation_losses_end

        self.compute_rewards_dones = compute_rewards_dones

        self.bellman_approx = bellman_approx
        self.loss_ratio = loss_ratio
        self.n = int(state[0])
        out_dim = self.n+1
        hidden_dim = 64 * int(self.n / 50) * hidden_scale
        self._env_model = EnvironmentModel(state_dim=state_dim,
                                           action_dim=action_dim,
                                           output_dim=out_dim,
                                           hidden_dim=hidden_dim,
                                           late_sa_concat=late_sa_concat,
                                           use_embedding=use_embedding,
                                           compute_rewards_dones=compute_rewards_dones).to(device)

        # Regularisation to set weight decay after model creation
        self.regularisation = regularisation
        self.reg_wd = float(reg_wd)
        self.reg_exclude_bias_1d = reg_exclude_bias_1d

        use_decay = (self.regularisation in {"l2", "l2w"}) and self.reg_wd > 0.0
        use_adamw = self.regularisation in {"l2w"}

        if use_decay:
            groups = self._param_groups_for_weight_decay(
                self._env_model, wd=self.reg_wd, exclude_bias_1d=self.reg_exclude_bias_1d
            )
            Optim = optim.AdamW if use_adamw else optim.Adam
            self._model_optimizer = Optim(groups, lr=model_learning_rate)
        else:
            self._model_optimizer = optim.Adam(self._env_model.parameters(), lr=model_learning_rate)

        all_ls = torch.arange(0, out_dim, dtype=torch.float32)
        all_ns = torch.full((out_dim,), float(self.n), dtype=torch.float32)
        self.all_next_states = torch.stack([all_ns, all_ls], dim=1)

        self.adaptive_planning = adaptive_planning
        self.n_planning_steps = n_planning_steps
        self.n_planning_steps_range = n_planning_steps_range
        self.adaptive_planning_end = adaptive_planning_end

        # How the model selects actions in planning
        self.action_selection = action_selection
        self.action_selection_epsilon = action_selection_epsilon

        # Prioritised sweeping
        # ps_epsilon_opt and ps_identity_fallback unused not enough testing done yet (could be something to work on in the future)
        self.use_modps = prioritized_sweeping
        self.ps_theta = ps_theta
        self.ps_epsilon_opt = ps_epsilon_opt
        self.ps_max_queue_size = ps_max_queue_size
        self.ps_identity_fallback = ps_identity_fallback

        # Predecessor counts: mapping next_l -> dict of (prev_l, action) -> count
        self.predecessors = defaultdict(lambda: defaultdict(float))

        # Priority queue over l (states), store as list of (-priority, l)
        self._ps_queue = []
        self._ps_entry_finder = {}

        self._recent_ls = []

        self.dyna_q_plus = dyna_q_plus
        self.dqplus_kappa = dqplus_kappa
        self.dqplus_bonus_fn = dqplus_bonus_fn
        self._global_step = 0
        self._sa_last_time = torch.zeros((self.n + 1, self._action_dim), dtype=torch.long)

    def _param_groups_for_weight_decay(self, model, wd: float, exclude_bias_1d: bool = True):
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if exclude_bias_1d and (name.endswith(".bias") or p.ndim == 1):
                no_decay.append(p)
            else:
                decay.append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": wd})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

    def _ps_enqueue_state(self, l, priority):
        # Must be above threshold
        if priority < self.ps_theta:
            return

        existing = self._ps_entry_finder.get(l)
        if existing is not None and existing >= priority:
            return

        self._ps_entry_finder[l] = priority
        heapq.heappush(self._ps_queue, (-priority, l))

        if len(self._ps_queue) > self.ps_max_queue_size:
            pass

    def _ps_pop_state(self):
        # Pop highest-priority state l from the ps queue
        while self._ps_queue:
            neg_pri, l = heapq.heappop(self._ps_queue)
            pri = -neg_pri
            current = self._ps_entry_finder.get(l)
            if current is None:
                continue
            if abs(current - pri) > 1e-9:
                continue
            del self._ps_entry_finder[l]
            return l, pri
        return None, None

    def _dqplus_bonus(self, states: torch.Tensor, actions: torch.Tensor) -> Union[None, torch.Tensor]:
        # Compute Dyna-Q+ exploration bonus kappa * f(tau) for each (state, action) in batch
        if not self.dyna_q_plus:
            return None

        device = states.device
        l = states[:, 1].long().clamp(min=0, max=self.n)
        a = actions.long()

        last = self._sa_last_time[l.cpu(), a.cpu()].to(device=device, dtype=torch.float32)

        # tau = timestep - last seen (s,a)
        t = float(self._global_step)
        tau = torch.clamp(t - last, min=0.0)

        # f = schedule types
        if self.dqplus_bonus_fn == "sqrt":
            b = self.dqplus_kappa * torch.sqrt(tau + 1.0)
        elif self.dqplus_bonus_fn == "log":
            b = self.dqplus_kappa * torch.log(tau + 1.0)
        else:
            b = self.dqplus_kappa * tau

        return b

    def _compute_rewards_dones(self, batch_states, next_state_probs):
        # Compute E[reward], E[done] analytically from l' (using formula, so no learned heads)
        device = batch_states.device
        n = self.n
        B = batch_states.size(0)

        l_cur = batch_states[:, 1].unsqueeze(1)
        l_primes = torch.arange(0, n+1, device=device).unsqueeze(0)
        delta = (l_primes - l_cur).float()

        # n_evals is 1 for RLS mutation algorithm
        n_evals = 1.0
        max_evals = float(self._env.max_evals)

        # Rewards formula taken directly from the theory env
        choice = self._env.reward_choice
        if choice == "imp_div_evals":
            reward_mat = (delta - 0.5) / n_evals
        elif choice == "imp_minus_evals":
            reward_mat = delta - n_evals
        elif choice == "minus_evals":
            reward_mat = torch.full_like(delta, -n_evals)
        elif choice == "minus_evals_normalised":
            reward_mat = torch.full_like(delta, -n_evals / max_evals)
        elif choice == "imp_minus_evals_normalised":
            reward_mat = (delta - n_evals) / max_evals
        elif choice == "imp":
            reward_mat = delta - 0.5
        else:
            raise ValueError(f"Unknown reward_choice {choice}")

        done_mat = (l_primes == n).float()

        exp_reward = (next_state_probs * reward_mat).sum(dim=1)
        exp_done = (next_state_probs * done_mat).sum(dim=1)

        return exp_reward, exp_done

    def update_alpha(self,
                    begin_learning_after: int,
                    max_train_time_steps: int,
                    total_steps: int) -> float:
        a = self.expectation_losses_alpha
        if isinstance(a, (int, float)):
            # If alpha constant
            return float(a)

        # If tuple
        a_start, a_mid, a_end = a

        t0 = begin_learning_after
        T  = max(1, max_train_time_steps - begin_learning_after)
        t1 = t0 + int(T * self.expectation_losses_mid)
        t2 = t0 + int(T * self.expectation_losses_end)
        s  = total_steps

        if s < t0:
            return a_start
        if s < t1:
            w = (s - t0) / max(1, (t1 - t0))
            return a_start + w * (a_mid - a_start)
        if s < t2:
            w = (s - t1) / max(1, (t2 - t1))
            return a_mid + w * (a_end - a_mid)
        return a_end


    def update_model(self, batch_states, batch_actions, batch_next_states, batch_rewards, batch_terminal_flags):
        # Update the environment model
        (
            pred_next_state_logits,
            reward_vec,
            done_logits_vec
        ) = self._env_model(batch_states, batch_actions)

        true_lprime = batch_next_states[:, 1].long()

        # Loss ratio stuff
        ns_fac = self.loss_ratio[0]
        r_fac = self.loss_ratio[1]
        d_fac = self.loss_ratio[2]

        # Compute losses
        # CE for next states
        ns_loss = F.cross_entropy(pred_next_state_logits, true_lprime)

        if not self.compute_rewards_dones:
            # Learn reward and dones per l'
            idx = torch.arange(batch_states.size(0), device=batch_states.device)
            r_pred = reward_vec[idx, batch_next_states[:,1].long()]
            d_logits = done_logits_vec[idx, batch_next_states[:,1].long()]

            if self.expectation_losses:
                probs = F.softmax(pred_next_state_logits, dim=1)
                exp_reward = (probs * reward_vec).sum(dim=1)
                exp_done = (probs * F.sigmoid(done_logits_vec)).sum(dim=1)

                # Pure expectation is not as good, add anchor to fix both
                a = self._el_alpha
                r_loss = (
                    a * F.mse_loss(r_pred, batch_rewards.float())
                    + (1 - a) * F.mse_loss(exp_reward, batch_rewards.float())
                )
                d_loss = (
                    a * F.binary_cross_entropy_with_logits(d_logits, batch_terminal_flags.float())
                    + (1 - a) * F.binary_cross_entropy(exp_done, batch_terminal_flags.float())
                )
            else:
                # MSE for reward, BCE for dones
                r_loss = F.mse_loss(r_pred, batch_rewards.float())
                d_loss = F.binary_cross_entropy_with_logits(d_logits, batch_terminal_flags.float())

            total_model_loss = ns_fac * ns_loss + r_fac * r_loss + d_fac * d_loss
        else:
            # Do the same for computed rewards and dones, except use the formula
            probs = F.softmax(pred_next_state_logits, dim=1)
            exp_reward, exp_done = self._compute_rewards_dones(batch_states, probs)

            r_loss = F.mse_loss(exp_reward, batch_rewards.float())
            d_loss = F.binary_cross_entropy(exp_done, batch_terminal_flags.float())

            total_model_loss = ns_fac * ns_loss + r_fac * r_loss + d_fac * d_loss


        self._model_optimizer.zero_grad()
        total_model_loss.backward()
        self._model_optimizer.step()

        return total_model_loss.item()

    def compute_expected_bellman_target(self, states, actions, bonus: torch.Tensor = None):
        # Get model predictions (logits, rewards, dones) without grads
        with torch.no_grad():
            (
                pred_next_state_logits,
                reward_vec,
                done_logits_vec
            ) = self._env_model(states, actions)

            probs = F.softmax(pred_next_state_logits, dim=1)

            # Get the q value for all possible next states
            n = self.n
            q_online_ns = self._q(self.all_next_states)
            q_target_ns = self._q_target(self.all_next_states)

            # Max-Q for each candidate next state
            if self.use_double_dqn:
                maxq = q_target_ns[
                    torch.arange(n+1),
                    torch.argmax(q_online_ns, dim=1)]
            else:
                maxq = q_target_ns.max(dim=1).values

            # Compute the expected reward and done too
            if not self.compute_rewards_dones:
                if not self.bellman_approx:
                    # Full TD target per outcome
                    td_per_outcome = reward_vec + (1 - torch.sigmoid(done_logits_vec)) * self._gamma * maxq

                    # Dyna q+ bonus
                    if bonus is not None:
                        td_per_outcome = td_per_outcome + bonus.unsqueeze(1)

                    # Expected Bellman target as weighted sum
                    target = (probs * td_per_outcome).sum(dim=1)
                else:
                    # Expected Bellman target using each individual expectation (no covarience)
                    exp_reward = (probs * reward_vec).sum(dim=1)
                    # Dyna q+ bonus
                    if bonus is not None:
                        exp_reward = exp_reward + bonus
                    exp_done = (probs * torch.sigmoid(done_logits_vec)).sum(dim=1)
                    exp_maxq = (probs * maxq).sum(dim=1)
                    target = (
                        exp_reward
                        + (1 - exp_done)
                        * self._gamma
                        * exp_maxq
                    )
            else:
                exp_reward, exp_done = self._compute_rewards_dones(states, probs)
                # Dyna q+ bonus
                if bonus is not None:
                    exp_reward = exp_reward + bonus
                exp_maxq = (probs * maxq).sum(dim=1)

                # Expected Bellman target (approximation: done and maxq uncorrelated)
                target = (
                    exp_reward
                    + (1 - exp_done)
                    * self._gamma
                    * exp_maxq
                )

        return target

    def update_n_plan(self,
                      begin_learning_after: int,
                      max_train_time_steps: int,
                      total_steps: int) -> int:
        if self.adaptive_planning == "none":
            return self.n_planning_steps

        n_start, n_end = self.n_planning_steps_range

        t0 = begin_learning_after
        T = max(1, max_train_time_steps - begin_learning_after)
        t1 = t0 + int(T * self.adaptive_planning_end)
        s  = total_steps

        if s < t0:
            return n_start
        if s >= t1:
            return n_end

        if self.adaptive_planning == "ramp":
            # Linear interpolation during ramp
            w = (s - t0) / max(1, (t1 - t0))
            val = round(n_start + w * (n_end - n_start))
            return int(max(0, val))
        elif self.adaptive_planning == "jump":
            return int(n_start)

        return int(self.n_planning_steps)

    def planning_step(self, batch_size):
        """
        Perform planning using the learned mode
        - Sample states randomly from previously observed states
        - Sample actions randomly previously taken by the states
        - Predict next states and rewards (and terminals) using the model
        - Update network using formula (double or not)
        - Uses expected Bellman backup instead of single sample backup
        """
        if len(self._replay_buffer._data.states) < batch_size:
            return

        # Sample states from replay buffer
        batch_indices = self.rng.choice(len(self._replay_buffer._data.states), batch_size)
        batch_states = np.array([self._replay_buffer._data.states[i] for i in batch_indices])
        batch_states = tt(batch_states)

        # Get Q values
        q_values = self._q(batch_states)

        # Choose random actions with no grad
        with torch.no_grad():
            if self.action_selection == "random":
                rand_actions = self.rng.integers(0, self._action_dim, size=batch_size)
                actions = torch.from_numpy(rand_actions).long().to(batch_states.device)
            elif self.action_selection == "greedy":
                actions = torch.argmax(q_values, dim=1)
            elif self.action_selection == "epsilon":
                actions = torch.argmax(q_values, dim=1)
                r = self.rng.random()
                if r < self.action_selection_epsilon:
                    rand_actions = self.rng.integers(0, self._action_dim, size=batch_size)
                    actions = torch.from_numpy(rand_actions).long().to(batch_states.device)

        # Dyna Q+
        bonus = self._dqplus_bonus(batch_states, actions)
        target = self.compute_expected_bellman_target(batch_states, actions, bonus)

        # Compute current Q(s,a)
        current_q = q_values[torch.arange(batch_size), actions]

        # Loss and Q-network update
        loss = self._loss_function(current_q, target)
        self._q_optimizer.zero_grad()
        loss.backward()
        self._q_optimizer.step()

    def perform_priority_sweeping(self, batch_size, batch_states, batch_actions, batch_next_states):
        # Algorithm 2, Lines 9-17
        # Build predecessors
        # batch_states, batch_actions, batch_next_states are from replay buffer
        l_prev = batch_states[:, 1].long()
        l_curr = batch_next_states[:, 1].long()
        for i in range(batch_size):
            lp = int(l_prev[i].item())
            a = int(batch_actions[i].item())
            lc = int(l_curr[i].item())
            self.predecessors[lc][(lp, a)] += 1.0

        # Get unique (l_prev, action) pairs from the batch
        # So only need to perform model-based full backup for each distinct (l_prev, action)
        paired = torch.stack([l_prev, batch_actions.long()], dim=1)
        unique_pairs, inverse = torch.unique(paired, return_inverse=True, dim=0)
        l_prev_unique = unique_pairs[:, 0]
        a_unique = unique_pairs[:, 1]
        M = unique_pairs.size(0)
        
        # Build state tensors [n, l_prev]
        states_prev = torch.stack([
            torch.full((M,), float(self.n), device=batch_states.device),
            l_prev_unique.float()
        ], dim=1)
        actions_prev = a_unique.to(states_prev.device)

        # Line 9: Get max_a Q_old(s,a)
        with torch.no_grad():
            q_vals_before = self._q(states_prev)
            old_max_vals, old_argmax = q_vals_before.max(dim=1)
            q_action_old = q_vals_before[torch.arange(M), actions_prev.long()]

        # Line 10: Compute expected target
        targets = self.compute_expected_bellman_target(states_prev, actions_prev)

        # Line 10+11: Perform the gradient step toward that target (the full backup)
        current_q = self._q(states_prev)[torch.arange(M), actions_prev.long()]
        loss = self._loss_function(current_q, targets)
        self._q_optimizer.zero_grad()
        loss_mean = loss.mean() if loss.dim() > 0 else loss
        loss_mean.backward()
        self._q_optimizer.step()
        soft_update(self._q_target, self._q, 0.01)

        # Line 12: Measure change and compute priorities
        with torch.no_grad():
            q_vals_after = self._q(states_prev)
            new_max_vals, new_argmax = q_vals_after.max(dim=1)
            q_action_new = q_vals_after[torch.arange(M), actions_prev.long()]

            # Line 12: p <- Q(s,a) − Q_old
            # delta_max and delta_action for determining priority
            delta_action = (q_action_new - q_action_old).abs()
            delta_max = (new_max_vals - old_max_vals).abs()

            # Line 14-15: Ensure it is optimal actions (greedy)
            # Make buffer for greedy might not always be super optimal - nn random
            was_greedy_old = q_action_old >= old_max_vals - self.ps_epsilon_opt
            is_greedy_new = q_action_new >= new_max_vals - self.ps_epsilon_opt
            greedy_identity_changed = old_argmax != new_argmax

            # Determine raw priority for each unique predecessor
            # if Q_old = Q_max or Q(s,a) = Q_max; change priority only for the greedy actions
            # Fallback also optional stuff might have been useful addition
            priority = torch.zeros(M, device=states_prev.device)
            mask_action = was_greedy_old | is_greedy_new
            priority[mask_action] = delta_action[mask_action]
            if self.ps_identity_fallback:
                mask_identity = (~mask_action) & greedy_identity_changed
                priority[mask_identity] = delta_max[mask_identity]

        # Aggregate priority per predecessor state l_prev_unique
        l_vals = l_prev_unique.tolist()
        for i in range(M):
            l_val = int(l_vals[i])
            pr = priority[i].item()
            # Line 13: Compare priority with theta
            if pr > self.ps_theta:
                # Line 16: Insert s to priority queue with priority p
                self._ps_enqueue_state(l_val, pr)

        # Line 17: updates <- 1
        planning_steps_used = 1

        # Algoritghm 2, Lines 18+
        # Line 18: Continue until we've used up the budget of significant backups or queue is empty
        while planning_steps_used < self.n_planning_steps:
            # Line 19: Pop s from queue
            l_succ, _ = self._ps_pop_state()
            if l_succ is None:
                break

            # collect all (l_prev, a) predecessors of l_succ
            pred_items = list(self.predecessors[l_succ].keys())
            if not len(pred_items) > 0:
                break

            l_prev_list, a_list = zip(*pred_items)
            P = len(l_prev_list)

            # Line 20: For each predecessor (l_prev, a) that empirically leads to l_succ
            # Build states_prev and actions_prev
            states_prev = torch.stack([
                torch.full((P,), float(self.n), device=batch_states.device),
                torch.tensor(l_prev_list, dtype=torch.float32, device=batch_states.device)
            ], dim=1)
            actions_prev = torch.tensor(a_list, device=states_prev.device)

            # Line 21: cache old Q(s',·)
            with torch.no_grad():
                q_before = self._q(states_prev)
                old_max, old_argmax = q_before.max(dim=1)
                q_action_old = q_before[torch.arange(P), actions_prev.long()]

            # Line 22: Full expected backup targets via model
            bonus = self._dqplus_bonus(states_prev, actions_prev)
            targets = self.compute_expected_bellman_target(states_prev, actions_prev, bonus)

            # Line 23: Gradient step toward target (the backup)
            current_q = self._q(states_prev)[torch.arange(P), actions_prev.long()]
            loss = self._loss_function(current_q, targets)
            self._q_optimizer.zero_grad()
            loss_mean = loss.mean() if loss.dim() > 0 else loss
            loss_mean.backward()
            self._q_optimizer.step()
            soft_update(self._q_target, self._q, 0.01)

            # Line 24: Measure new Q(s',·)
            with torch.no_grad():
                q_after = self._q(states_prev)
                new_max, new_argmax = q_after.max(dim=1)
                q_action_new = q_after[torch.arange(P), actions_prev.long()]

            # Line 24: p <- Q(s,a) − Q_old
            delta_action = (q_action_new - q_action_old).abs()
            delta_max = (new_max - old_max).abs()

            # Line 27-28: Ensure it is optimal actions (greedy)
            was_greedy_old = q_action_old >= old_max - self.ps_epsilon_opt
            is_greedy_new = q_action_new >= new_max - self.ps_epsilon_opt
            mask_greedy = was_greedy_old | is_greedy_new

            # Build priority
            priority = torch.zeros(P, device=states_prev.device)
            priority[mask_greedy] = delta_action[mask_greedy]
            if self.ps_identity_fallback:
                mask_identity = (~mask_greedy) & (old_argmax != new_argmax)
                priority[mask_identity] = delta_max[mask_identity]

            # Line 25: Enqueue all above theta in one small loop
            valid = (priority > self.ps_theta).nonzero(as_tuple=True)[0]
            for idx in valid:
                lp = int(l_prev_list[idx])
                pr = priority[idx].item()
                # Line 29: Enqueue s' into priority queue with priority p
                self._ps_enqueue_state(lp, pr)
                # Line 26: Updates += 1
                planning_steps_used += 1
                if planning_steps_used >= self.n_planning_steps:
                    break

    def train(
        self,
        episodes: int,
        max_env_time_steps: int = 1_000_000,
        epsilon: float = 0.2,
        epsilon_decay: bool = False,
        epsilon_decay_end_point: float = 0.5,
        epsilon_decay_end_value: float = 0.05,
        eval_every_n_steps: int = 1000,
        n_eval_episodes_per_instance: int = 20,
        save_agent_at_every_eval: bool = True,
        max_train_time_steps: int = 1_000_000,
        begin_learning_after: int = 10_000,
        batch_size: int = 2_048,
        log_level=1,
        use_formula=True
    ):
        """
        Training loop
        :param episodes: maximum number of episodes to train for
        :param max_env_time_steps: maximum number of steps in the environment to perform per episode
        :param epsilon: constant epsilon for exploration when selecting actions
        :param eval_every_n_steps: interval of steps after which to evaluate the trained agent
        :param max_train_time_steps: maximum number of steps to train
        :param epsilon_decay: whether epsilon decay is enabled. ONLY WORK IF TRAINING BUDGET IS BASED ON max_train_time_steps.
        :param log_level:
            (1) basic log: evaluation scores and evaluation episodes' infos
            (2) extensive log: (1) and discounted rewards per episode (evaluation), average value-action estimate per episode (evaluation), average discounted rewards per episode (evaluation), average loss per batch
        :return:
        """

        total_steps = 0
        start_time = time.time()

        self.evaluator = LeadingOnesEval(eval_env=self._eval_env,
                                         agent=self,
                                         use_formula=use_formula,
                                         n_eval_episodes_per_instance=n_eval_episodes_per_instance,
                                         log_path=os.path.join(self.out_dir, "eval"),
                                         save_agent_at_every_eval=save_agent_at_every_eval,
                                         verbose=log_level,
                                         name = "eval")

        if self._extra_eval_env:
            self.extra_evaluator = LeadingOnesEval(eval_env=self._extra_eval_env,
                                         agent=self,
                                         use_formula=use_formula,
                                         n_eval_episodes_per_instance=n_eval_episodes_per_instance,
                                         log_path=os.path.join(self.out_dir, "extra_eval"),
                                         save_agent_at_every_eval=False,    # we already save the agent via self.evaluator (if needed), so no need to re-save it here
                                         verbose=log_level,
                                         name = "extra")

        s = self._env.get_state()
        epsilon_start = epsilon
        for e in range(episodes):
            ep_loss = []
            ep_model_loss = []
            for t in range(max_env_time_steps):
                
                if epsilon_decay:
                    epsilon = self.update_epsilon(begin_learning_after, max_train_time_steps, epsilon_start, epsilon_decay_end_point, epsilon_decay_end_value, total_steps)

                #print(f"epsilon: {epsilon:.5f}")
                a = self.act(
                    s, epsilon if total_steps > begin_learning_after else 1.0
                )

                if self.dyna_q_plus:
                    # Mark (l, a) as last tried now (in real env time)
                    l_prev = int(s[1])
                    self._sa_last_time[l_prev, int(a)] = total_steps

                ns, r, tr, d, _ = self._env.step(a)
                total_steps += 1
                self._global_step = total_steps
                #print("#episodes=%d, #steps=%d" % (e + 1, total_steps), end="\r")

                if (total_steps % eval_every_n_steps) == 0:
                    self.evaluator.eval(total_steps)
                    if self._extra_eval_env:
                        self._extra_eval_env(total_steps)
    
                # Update replay buffer
                self._replay_buffer.add_transition(s, a, ns, r, d)
                if begin_learning_after < total_steps:
                    (
                        batch_states,
                        batch_actions,
                        batch_next_states,
                        batch_rewards,
                        batch_terminal_flags,
                    ) = self._replay_buffer.random_next_batch(batch_size)

                    ########### Begin Q-learning update
                    if self.use_double_dqn:
                        target = (
                            batch_rewards
                            + (1 - batch_terminal_flags)
                            * self._gamma
                            * self._q_target(batch_next_states)[
                                torch.arange(batch_size).long(),
                                torch.argmax(self._q(batch_next_states), dim=1),
                            ]
                        )
                    else:
                        target = (
                            batch_rewards
                            + (1 - batch_terminal_flags)
                            * self._gamma
                            * self._q_target(batch_next_states).max(dim=1).values
                        )
                        
                    current_prediction = self._q(batch_states)[
                        torch.arange(batch_size).long(), batch_actions.long()
                    ]

                    loss = self._loss_function(current_prediction, target.detach())
                    if log_level > 1:
                        ep_loss.append(loss.detach().numpy())

                    self._q_optimizer.zero_grad()
                    loss.backward()
                    self._q_optimizer.step()

                    soft_update(self._q_target, self._q, 0.01)
                    ########### End double Q-learning update

                    ########### Begin Dyna Q update
                    if self.expectation_losses:
                        self._el_alpha = self.update_alpha(begin_learning_after, max_train_time_steps, total_steps)
                    model_loss = self.update_model(batch_states, batch_actions, batch_next_states, 
                                                   batch_rewards, batch_terminal_flags)
                    if log_level > 1:
                        ep_model_loss.append(model_loss)

                    self.n_planning_steps = self.update_n_plan(begin_learning_after, max_train_time_steps, total_steps)

                    if self.use_modps:
                        # Algorithm 2 in paper:
                        # https://lenabayeva.wordpress.com/wp-content/uploads/2015/03/aamasreport2011.pdf
                        self.perform_priority_sweeping(batch_size, batch_states, batch_actions, batch_next_states)
                    else:
                        for _ in range(self.n_planning_steps):
                            self.planning_step(min(batch_size, len(self._replay_buffer._data.states)))

                        soft_update(self._q_target, self._q, 0.01)
                    ########### End Dyna Q update

                if d:
                    break
                s = ns
                if total_steps >= max_train_time_steps:
                    break
            
            s, _ = self._env.reset()
            
            if total_steps >= max_train_time_steps:
                break

        best_model_path = os.path.join(os.path.join(self.out_dir, "eval"), "best_model.pt")
        return best_model_path
        

    def __repr__(self):
        return "DynaDDQN"


    def save_model(self, model_path):
        torch.save({
            'q_state_dict': self._q.state_dict(),
            'env_model_state_dict': self._env_model.state_dict(),
        }, os.path.join(model_path + ".pt"))

    def load(self, path):
        checkpoint = torch.load(path)
        self._q.load_state_dict(checkpoint['q_state_dict'])
        if 'env_model_state_dict' in checkpoint:
            self._env_model.load_state_dict(checkpoint['env_model_state_dict'])
