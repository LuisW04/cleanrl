import copy
import numpy as np
import torch
import torch.nn.functional as F
from cleanrl_utils.support.support_models import PredictionTransformer
from cleanrl_utils.support.context_buffer import ContextBuffer
from cleanrl_utils.support.dataset_collector import encode_objects, build_slots
from cleanrl_utils.support.events import Layout, build_pool, make_window, \
    time_to_event, event_matrix, pack_countdown, get_targets
from collections import namedtuple, defaultdict, deque
import json
import os
import csv


RADII = (0, 8, 32) #(0, 4, 8, 16, 32)
NEVER = 255 # an event that never occurs
Column = namedtuple("Column", "name header fmt values group help", defaults=("",))

class SupportBuffer: # ring buffer used by the SupportSystem 
    def __init__(self, capacity, num_envs, num_slots, num_labels, obs_shape=(4, 84, 84)):
        self.capacity, self.num_envs = C, E = capacity, num_envs
        self.obs = np.zeros((C, E, *obs_shape), np.uint8)
        self.objects = np.zeros((C, E, num_slots, 5), np.int32)
        self.prev_actions = np.zeros((C, E), np.int64)
        self.terminations = np.zeros((C, E), bool)
        self.truncations = np.zeros((C, E), bool)
        self.predictions = np.zeros((C, E, num_labels), np.float32) #predictions made during data collection
        self.countdown = np.full((capacity, num_envs, num_labels), NEVER, dtype=np.uint8)
        self.rewards = np.zeros((C, E), np.float32)
        self.suprise = np.zeros((C, E), np.int8)
        self.total_steps, self.labeled_until = 0, 0 # all steps < labeled_until are labeled

    def index(self, start, stop):
        return np.arange(start, stop) % self.capacity

    def append(self, obs, objects, prev_action, reward, terminations, truncations, predictions):
        t = self.total_steps % self.capacity
        self.obs[t], self.objects[t], self.prev_actions[t], self.rewards[t] = obs, objects, prev_action, reward
        self.terminations[t], self.truncations[t], self.predictions[t] = terminations, truncations, predictions
        self.total_steps += 1

    def sample_windows(self, rng, batch_size, T): # -> [B, T, 4, 84, 84], [B, T], [B, T, L]
        low, high = max(0, self.total_steps - self.capacity), self.labeled_until
        if high - low < T:
            return None #not enough data labeled
        n = 4 * batch_size #since some window can be invalid, we draw more samples than we need
        s = rng.integers(low, high - T + 1, size=n)
        e = rng.integers(0, self.num_envs, size=n)
        inner = (s[:, None] + np.arange(1, T)) % self.capacity #[n, T-1]
        starts = self.terminations[inner, e[:, None]] | self.truncations[inner, e[:, None]] #[n, T-1] starts[i, j] = term/trunc[inner[i, j], e[i]]
        ok = ~starts.any(axis=1)
        s, e = s[ok][:batch_size], e[ok][:batch_size]
        if len(s) == 0:
            return None
        idx = (s[:, None] + np.arange(T)) % self.capacity #[B, T]
        e = e[:, None] #[B, 1]
        act = self.prev_actions[idx, e]
        act = np.where(self.terminations[idx, e] | self.truncations[idx, e], 0, act)
        return self.obs[idx, e], act, self.countdown[idx, e]


class SupportSystem:
    # 1. initialization =======================================================================================================================
    def __init__(self, envs, device, total_updates, seed=0,# general
               geometry_events=False, target_rate=0.3, start_horizon=32, max_horizon=128, use_balanced_horizons=False, # label pool
               buffer_size=100_000, batch_size=64, seq_len=16, updates_per_iter=4, lr=1e-4, ema_decay=0.995, min_samples=20_000, # support model
               skill_low=0.1, skill_high=0.7, skill_decay=0.9, gate_step_factor=0.05, # skill, gating, selection
               selection_cutoff=0.5, max_label_corr=0.9, novelty_exp=1.0, relevance_exp=1.0, # ||
               min_events=30, relevance_window=20_000, relevance_decay=0.9, relevance_floor=0.05, # relevance
               gain_weight=1.0, death_weight=1.0, suprise_weight=1.0, outcomes_as_features=False, # outcomes
               dropout_enabled=True, dropout_prob=0.2, all_off_prob=0.05, # dropout
               ):
        # 1. Core: envs, layout, pool
        self.device, self.num_envs = device, len(envs.envs)
        self.rng = np.random.default_rng(seed); envs.reset(seed=seed)
        self.slots, player_category = build_slots(envs.envs[0].unwrapped) # object slots of game (kept for diagnose_slots)
        self.num_slots = len(self.slots)
        self.layout = Layout.from_slots(self.slots, player_category) # maps object categories to slot indices
        self.pool = build_pool(self.layout, geometry_events=geometry_events) # pool of possible high_level features
        self.names = [event.name for event in self.pool] #TODO names as 2nd return of build_pool
        self.L = L = len(self.pool)
        self.outcomes_as_features = outcomes_as_features # normally false
        self.total_updates = total_updates # needed to increase feature selection hysteresis margins over time (similar to simmulated annealing)
        # 2. Support model
        self.model = PredictionTransformer(n_labels=L, n_actions=envs.single_action_space.n, max_len=seq_len).to(device) # given frame window predicts features
        self.ema = copy.deepcopy(self.model).eval() # exponential moving average of model for stability
        for parameter in self.ema.parameters(): parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.seq_len = seq_len # window size (frames) of training example
        self.batch_size = batch_size # windows per gradient step
        self.updates_per_iter = updates_per_iter # gradient steps per PPO iteration
        self.ema_decay = ema_decay # decay of model's moving average
        self.min_samples = min_samples # min buffer size before training/gating can start
        self.context = ContextBuffer(self.ema, self.num_envs, seq_len, device) # recent frames per env for prediction
        self.buffer = SupportBuffer(buffer_size // self.num_envs, self.num_envs, self.num_slots, L) # ring buffer storing labeled rollout data 
        self._loss_ema = self._base_ema = None # running loss and baseline (see _train)
        self.update_count = 0 # number of times update() has been called
        # 3. High level features: horizons, rates, statistics (features sometimes referred to as labels)
        self.target_rate = target_rate # horizons adapt such that events occur with rate ~ target_rate
        self.max_horizon = max_horizon # max possible horizon (in steps)
        self.horizon = np.full(L, start_horizon, dtype=np.int64) # current horizon per feature
        self.min_horizon = 4 # features with smaller horizons are considered irrelevant (relevance=0)
        self.horizon_interval = 5 # change horizons every n updates
        self.horizon_tolerance = 0.2 # min relative deviation required for horizon change
        self.horizon_max_step = 0.3 # max horizon change at once (in log space)
    #TODO EXPERIMENTAL balanced horizons       
        self.use_balanced_horizons = use_balanced_horizons # chooses horizons to optimize skill/novelty tradeoff
        self.balanced_horizon_step = 0.1 # log space step per change of balance rule
        self.balanced_horizon_deadband = 0.1 # don't change horizon if |ramp - novelty| < deadband
        self.balanced_horizon_warmup = 500 # start without balanced horizons so they have enough data
        self.min_events = min_events # events needed before feature counts as observed
        self.rate = np.zeros(L) # frequency of positive samples
        self.positives = np.zeros(L) # decayed number of positive samples
        self.events_seen = np.zeros(L) # decayed number of observed events
        self.stats_decay = 0.999 # decay of statistics
        self.n_seen = 0 # number of samples in statistic
        self.sum_x, self.sum_xy = np.zeros(L), np.zeros((L, L)) # running sums for label correlation
        self.label_corr = np.zeros((L, L)) # label to label correlation (to detect redundancy and outcome copies)
        self.max_label_corr = max_label_corr # higher correlated features count as duplicates
        # 4. Skill, probe, novelty
        self.skill = np.zeros(L) # how well the support model predicts each label (0 = base rate, 1 = perfect prediction)
        self.skill_decay = skill_decay # decay of skill average
        self.skill_low, self.skill_high = skill_low, skill_high # this range is stretched from 0 to 1 by ramp
        self.encoder = None # agent encoder for probe (set by set_encoder)
        self.probe_skill = np.zeros(L) # estimates how well the agent already knows each feature
        self.novelty_exp = novelty_exp # novelty = 1 - probe_skill/skill, used for weighting
        # 5. Outcomes, relevance
        suprise_names = [name for name in self.names if name.startswith("suprise")] # suprise = temporal-difference error between agent's estimate and actual value
        self.outcome_columns = np.array([self.names.index(n) for n in ("reward", "episode_end", *suprise_names)], dtype=int) # feature indices of outcomes
        self.is_outcome = np.isin(np.arange(L), self.outcome_columns) # mask version of outcome_columns
        self.outcome_weights = [gain_weight, death_weight] + [suprise_weight] * len(suprise_names) # relative weight for each outcome
        self.outcome_tags = [self.names[c].replace("reward", "rew").replace("episode_end", "end")
                             .replace("suprise_up_", "up").replace("suprise_down_", "dn")
                             for c in self.outcome_columns] # short names: rew, end, up1, up2, dn1, dn2
        self.relevance = np.zeros(L) # correlation with outcome for each feature (max over outcome)
        self.explained = np.zeros(L) # fraction of outcome uncertainty each feature explains (max over outcome)
        self.relevance_by_outcome = None # [L, outcomes] relevance per outcome
        self.explained_by_outcome = None # [L, outcomes] explained fraction per outcome
        self.outcome_min_positives = 100 # relevance only considers outcomes with sufficient positive examples
        self.surprise_tolerance = 2.0 # ignore smaller fluctuations
        self.surprise_decay = 0.99 # decay of running TD-error std
        self.td_std = None # running std of TD-error (scale of suprise)
        self.relevance_window = relevance_window # recent samples used for relevance
        self.relevance_decay = relevance_decay # decay of relevance average
        self.relevance_floor = relevance_floor # lower bound of normalization
        self.relevance_exp = relevance_exp # relevance exponent used for weighting
        # 6. Gates, selection
        self.selected = np.zeros(L, dtype=bool) # currently selected features
        self.active = np.zeros(L, dtype=bool) # features with sufficient events (hysteresis)
        self.gate = torch.zeros(L, device=device) # gate per feature (0 = closed, 1 = open)
        self.selection_cutoff = selection_cutoff # select all features that have a score of at least selection_cutoff * max_score (selection_cutoff=1 => only 1 feature selected, acts like top_k)
        self.hysteresis_final = 0.25 # final hysteresis margin: enter at cutoff*(1+margin), stay at cutoff*(1-margin)
        self.min_target = 0.01 # a selected feature must have at least this target
        self.gate_step_factor = gate_step_factor # gate change speed
        self.default = torch.zeros(L, device=device) # value for closed gate (base rate)
        self.ramp, self.novelty, self.weight = np.zeros(L), np.zeros(L), np.zeros(L) # factors of score (kept for logging)
        self.score = np.zeros(L) # score = ramp * weight * boost (* active)
        self.target = np.zeros(L) # target gate value determined by score
        self.weight_floor = 0.2 # lower bound of weights (_gate_target)
        self.rate_free, self.corr_free = 0.5, 0.5 # higher (rates|correlation with selected features) are penalized
        # 7. Dropout (used to measure how the return changes because of each feature)
        self.dropout_enabled = dropout_enabled
        self.dropout_prob = dropout_prob # probability that feature is disabled
        self.all_off_prob = all_off_prob # probability that all features are disabled
        self.min_gate_for_eval = 0.05 # feature only counts in evaluation if mean gate is above this in episode
        self.eval_window_eps = 1500 # num of episodes used for evaluation
        self.min_eps_for_eval = 300 # episodes needed for first evaluation
        self.min_group_size = 30 # min episoded per group (on / off) for z-value
        self.trust_tolerance_z = 1.0 # trust = 1 until z < -tolerance
        self.trust_scale_z = 2.0 # z range over which trust falls from 1 to 0
        self.trust_recovery_rate = 0.01 # trust recovers per evaluation with insufficient data
        self.benefit_z_threshold = 2.0 # features with higher z are boosted
        self.benefit_boost = 0.5 # max relative score boost #TODO maybe benefit_weight, adopt it more organically into score formula
        self.benefit_boost_range = 1.0 # z tange above threshold where boost is max
        self.feature_on = torch.ones(self.num_envs, L, dtype=torch.bool, device=device) # current mask per env
        self.all_off = np.zeros(self.num_envs, dtype=bool) # current episode of env has all features disabled
        self.gate_sum_in_eps = torch.zeros(self.num_envs, L, device=device) # gate sum over episode's updates (for mean gate) 
        self.updates_in_eps = np.zeros(self.num_envs) # num of updates in episode
        self.finished_eps = deque(maxlen=self.eval_window_eps) # (return, mask, active features, all_off) of finished episodes
        self.new_eps_since_eval = 0 # num of finished episodes since last evaluation
        self.benefit, self.benefit_z = np.zeros(L), np.zeros(L) # return gain (on - off) per feature and its z-value (Welch's t-test)
        self.total_benefit, self.total_z = 0.0, 0.0 # return gain (on - off) for all features and its z-value
        self.system_trust_floor = 0.5 # min value for system trust
        self.feature_trust, self.system_trust = np.ones(L), 1.0 # discount factors for negative benefits (per feature / all features)
        for env_id in range(self.num_envs): self._draw_feature_mask(env_id)
        # 8. Diagnostics
        self.sensitivity = None # agent sensitivity per feature (see measure_feature_sensitivity)
        self.selected_before = np.zeros(L, dtype=bool) # feature selection of previous update 
        self.n_selection_changes = 0 # total num of features that entered/left the selection
        self.return_all_off = float('nan') # for logging the return when the support model is turned off due to dropout
        self.return_with_features = float('nan') # for logging the return when the support model is turned on
        self.relative_total_benefit = float('nan') # for logging how much better the agent performs when the support model is enabled over when it is disabled

    @property
    def n_features(self):
        return self.L

    # encoder is the agents network, used to see how well the agent can predict the features themselves
    def set_encoder(self, encoder, probe_lr=1e-3):
        self.encoder = encoder
        with torch.no_grad():
            dim = encoder(torch.zeros(1, *self.buffer.obs.shape[2:], device=self.device)).shape[-1]
        self.probe = torch.nn.Linear(dim, self.L).to(self.device)
        self.probe_opt = torch.optim.Adam(self.probe.parameters(), lr=probe_lr)

    def set_gate(self, gate):
        self.gate = torch.as_tensor(gate, dtype=torch.float32, device=self.device)

    def set_dropout_enabled(self, enabled): # not used right now
        self.dropout_enabled = enabled
        for env_id in range(self.num_envs):
            self._draw_feature_mask(env_id)

    #called after envs.reset(). frames: uint8 [E, 4, 84, 84], objects: int32 [E, S, 5]
    def reset(self, obs, envs):
        zeros = np.zeros(self.num_envs, bool) #for termination, truncation
        return self._predict(obs, self._get_objects(envs), None, np.zeros(self.num_envs, np.float32), zeros, zeros)

    # 2. Rollout =======================================================================================================================
    #called after envs.step() -> predictions [E, L]
    def step(self, obs, envs, action, reward, terminations, truncations):
        return self._predict(obs, self._get_objects(envs), action, reward, terminations, truncations)

    def _predict(self, obs, objects, action, reward, terminations, truncations):
        obs = obs.cpu().numpy() if torch.is_tensor(obs) else np.asarray(obs) # reset/step use different obs
        if action is not None:
            done = np.logical_or(terminations, truncations)
            self.context.update(action, torch.as_tensor(done, device=self.device))
        predictions = self.context.step(torch.as_tensor(obs, device=self.device))
        self.buffer.append(obs, objects, self.context.new_action.cpu().numpy(), reward, 
                           terminations, truncations, predictions.cpu().numpy())
        return self._apply_gate(predictions)

    def _apply_gate(self, predictions):
        scale = torch.sqrt(torch.clamp(self.default * (1 - self.default), min=0.01))
        rescale = 1.0 / (1.0 - self.dropout_prob) if self.dropout_enabled else 1.0
        gate = self.gate[None, :] * self.feature_on.float() * rescale
        return (gate * (predictions - self.default) / scale).clamp(-5, 5)
        #return self.gate * predictions + (1 - self.gate) * self.default

    def store_suprise(self, deltas, rewards): # both [T, E]
        T, buf = len(deltas), self.buffer
        rows = buf.index(buf.total_steps - 1 - T, buf.total_steps - 1)
        reward_rows = buf.index(buf.total_steps - T, buf.total_steps) # reward of transition s -> s+1 is at idx s+1
        assert np.allclose(buf.rewards[reward_rows], rewards.detach().cpu().numpy()), "store_suprise: row missmatch" # arg rewards only used for this check
        d, decay = deltas.detach().cpu().numpy(), self.surprise_decay
        std, size = float(d.std()), np.abs(d)
        self.td_std = std if self.td_std is None else decay * self.td_std + (1 - decay) * std
        level = (size > self.surprise_tolerance * self.td_std).astype(np.int8)
        level += (size > 1.5 * self.surprise_tolerance * self.td_std).astype(np.int8)
        self.buffer.suprise[rows % self.buffer.capacity] = np.sign(d).astype(np.int8) * level

    def episode_ends(self, env_id, episode_return): # for dropout we record which features contributed to the return
        mean_gate = (self.gate_sum_in_eps[env_id] + self.gate) / (self.updates_in_eps[env_id] + 1)
        self.finished_eps.append((episode_return, self.feature_on[env_id].clone().cpu().numpy(),
                              (mean_gate > self.min_gate_for_eval).cpu().numpy(), 
                              bool(self.all_off[env_id])))
        self.new_eps_since_eval += 1
        self._draw_feature_mask(env_id)

    # 3. Update =======================================================================================================================
    #called once per PPO iteration, labels, trains and returns skalars for TensorBoard
    def update(self):
        self.update_count += 1
        self._label_new_data()
        if self.buffer.labeled_until * self.num_envs >= self.min_samples:
            if self.update_count % self.horizon_interval == 0:
                self._update_horizons()
        loss = self._train()
        if self.encoder is not None and self.active.any():
            self._train_probe()
        self._update_benefit()
        self.gate_sum_in_eps += self.gate[None, :]
        self.updates_in_eps += 1
        self._move_gate(self._gate_target())
        self.n_selection_changes += int((self.selected != self.selected_before).sum())
        self.selected_before = self.selected.copy()
        return self.get_scalar_stats(loss)

    # 3.1 data, labels
    def _get_objects(self, envs):
        return encode_objects([e.unwrapped.objects for e in envs.envs], self.num_slots)

    def _label_new_data(self):
        buf = self.buffer
        ready = buf.total_steps - (int(self.max_horizon) + 1)
        start = buf.labeled_until
        if ready <= start:
            return
        first = max(0, start - 1) # start - 1 because of prev_objects
        idx = buf.index(first, buf.total_steps)
        window = make_window(buf.objects[idx], buf.rewards[idx], buf.terminations[idx], buf.truncations[idx], buf.suprise[idx])
        countdown = time_to_event(self.pool, window, self.layout)
        skip, n = start - first, ready - start 
        new = idx[skip:skip + n]
        countdown = pack_countdown(countdown[skip:skip + n]) # uint8 [n, E, L]
        buf.countdown[new] = countdown
        buf.labeled_until = ready
        self.events_seen = self.stats_decay * self.events_seen + (countdown == 0).sum(axis=(0, 1))
        targets = get_targets(countdown, self.horizon)
        self._update_skill(buf.predictions[new], targets) # evaluate support model using newly labeled data
        if self.encoder is not None:
            self._update_probe_skill(buf.obs[new], targets)
        self._accumulate_label_statistics(targets)

    def _future_outcomes(self, rewards, terminations, truncations): # features that correlate with outcomes are more useful
        num_frames = rewards.shape[0]
        gain = np.zeros_like(rewards) # dtype=np.float32
        death = np.zeros_like(rewards, dtype=bool)
        alive = np.ones_like(rewards, dtype=bool)
        for k in range(1, min(self.outcome_horizon, num_frames - 1) + 1):
            n = num_frames - k # later frames don't have k more frames after them
            gain[:n] += alive[:n] * rewards[k:]
            death[:n] |= alive[:n] & terminations[k:]
            alive[:n] &= ~(terminations[k:] | truncations[k:])
        return gain, death
    # 3.2 statistics, horizons
    def _accumulate_label_statistics(self, targets): # targets [n, E, L]
        x = targets.reshape(-1, self.L).astype(np.float32) # [n*E, L]
        d = self.stats_decay
        self.n_seen = d * self.n_seen + len(x)
        self.sum_x = d * self.sum_x + x.sum(axis=0)
        self.sum_xy = d * self.sum_xy + x.T @ x
        self.rate = self.sum_x / self.n_seen
        self.default = torch.as_tensor(self.rate, dtype=torch.float32, device=self.device)
        activate = self.events_seen >= self.min_events
        deactivate = self.events_seen < 0.5 * self.min_events
        self.active = (self.active | activate) & ~deactivate

    @staticmethod
    def _correlation(a, b): # used to measure correlation between features and outcomes
        a, b = a - a.mean(axis=0), b - b.mean(axis=0)
        return (a.T @ b / len(a)) / (a.std(axis=0)[:, None] * b.std(axis=0)[None, :] + 1e-8)
 
    def _update_label_corr(self):
        if self.n_seen < 1:
            return
        mean = self.sum_x / self.n_seen
        cov = self.sum_xy / self.n_seen - np.outer(mean, mean)
        var = np.diag(cov).copy()
        constant = var < 1e-8 # almost never/always positive => no correlation
        std = np.sqrt(np.where(constant, 1.0, var))
        corr = np.clip(np.abs(cov / np.outer(std, std)), 0.0, 1.0) # abs because negatively correlated labels are also redundant
        corr[constant, :] = 0.0
        corr[:, constant] = 0.0
        self.label_corr = corr
       
    def _update_skill(self, predictions, targets):
        p = np.clip(predictions, 1e-6, 1 - 1e-6).reshape(-1, self.L) #clipping to prevent log(0)
        y = targets.reshape(-1, self.L).astype(np.float32)
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=0) #BCE loss 
        rate = y.mean(axis=0)
        r = np.clip(rate, 1e-6, 1 - 1e-6)
        base = -(r * np.log(r) + (1 - r) * np.log(1 - r))
        if self._loss_ema is None:
            self._loss_ema, self._base_ema = loss,  base
        else:
            self._loss_ema = self.skill_decay * self._loss_ema + (1 - self.skill_decay) * loss
            self._base_ema = self.skill_decay * self._base_ema + (1 - self.skill_decay) * base
        self.skill = np.where(self._base_ema > 1e-3, 1 - self._loss_ema / np.maximum(self._base_ema, 1e-3), 0)

    def _update_horizons(self):
        buf = self.buffer
        low = max(0, buf.total_steps - buf.capacity, buf.labeled_until - self.relevance_window)
        if buf.labeled_until - low < 2:
            return
        countdown = buf.countdown[buf.index(low, buf.labeled_until)].reshape(-1, self.L)
        balanced = self.use_balanced_horizons and self.update_count >= self.balanced_horizon_warmup
        new, change = self._horizon_rate_rule(countdown, labels=np.flatnonzero(self.is_outcome) if balanced else None) 
        if balanced:
            balanced_new, balanced_change = self._horizon_balance_rule()
            new = np.where(self.is_outcome, new, balanced_new) # outcomes do not use the balanced rule
            change = np.where(self.is_outcome, change, balanced_change)
        self.horizon = np.where(change, new, self.horizon)

    def _horizon_rate_rule(self, countdown, labels=None): # horizon <- max_horizon s.t. event_rate <= target_rate
        proposed = self._choose_horizons(countdown, labels)
        log_now = np.log(self.horizon)
        diff = np.log(np.maximum(proposed, 1)) - log_now
        step = np.clip(diff, -self.horizon_max_step, self.horizon_max_step)
        moved = np.exp(log_now + step)
        new = np.clip(np.where(step > 0, np.ceil(moved), np.floor(moved)), 1, self.max_horizon).astype(np.int64)
        reaches_max = (proposed >= self.max_horizon) & (self.horizon < self.max_horizon)
        change = (self.events_seen >= self.min_events) & ((np.abs(diff) > self.horizon_tolerance) | reaches_max)
        return new, change       

    def _horizon_balance_rule(self): # move horizon s.t. reliability (ramp) and novelty are balanced
        gap = self.ramp - self.novelty
        direction = np.sign(gap) * ( np.abs(gap) > self.balanced_horizon_deadband) # +1, -1 or 0
        moved = np.rint(self.horizon * np.exp(self.balanced_horizon_step * direction))
        new = np.where(direction > 0, np.maximum(moved, self.horizon + 1), np.minimum(moved, self.horizon - 1))
        new = np.clip(new, self.min_horizon, self.max_horizon).astype(np.int64)
        change = (direction != 0) & (self.events_seen >= self.min_events)
        return new, change

    # computes per label max horizon with event_rate <= target_rate. countdown: unit8 [N, L] (NEVER = 255)
    def _choose_horizons(self, countdown, labels=None, power_of_two=False):
        labels = np.arange(self.L) if labels is None else labels
        horizon = self.horizon.copy()
        for label in labels:
            counts = np.bincount(countdown[:, label], minlength=NEVER+1)[:self.max_horizon + 1]
            rate_at = counts.cumsum() / len(countdown)
            horizon[label] = max((rate_at <= self.target_rate).sum() - 1, 1)
        if power_of_two:
            horizon = np.clip(2 ** np.round(np.log2(horizon)).astype(int), 1, self.max_horizon)
        return horizon

    # 3.3. train support model
    def _train(self):
        if not self.active.any():
            return
        buf = self.buffer
        if buf.labeled_until * self.num_envs < self.min_samples:
            return None #not enough labeled data for a training run
        self.model.train()
        losses = []
        active = torch.as_tensor(self.active, dtype=torch.float32, device=self.device) #inactive labels are not trained
        for _ in range(self.updates_per_iter):
            batch = buf.sample_windows(self.rng, self.batch_size, self.seq_len)
            if batch is None:
                break
            obs, actions, countdown = (torch.as_tensor(x, device=self.device) for x in batch)
            targets = get_targets(countdown, self.horizon)
            logits = self.model(obs, actions) # [B, T, L] 
            bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
            loss = (bce * active).sum() / (active.sum() * logits.shape[0] * logits.shape[1])
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            with torch.no_grad():
                for p_ema, p in zip(self.ema.parameters(), self.model.parameters()):
                    p_ema.mul_(self.ema_decay).add_(p, alpha= 1 - self.ema_decay)
                for b_ema, b in zip(self.ema.buffers(), self.model.buffers()):
                    b_ema.copy_(b)
            losses.append(loss.item())
        return float(np.mean(losses)) if losses else None

    # 3.4. probe, novelty
    @torch.no_grad()
    def _encode(self, obs): #uses the agents network to encode obs for the probe
        chunks = np.array_split(obs, max(1, len(obs) // 512))
        return torch.cat([self.encoder(torch.as_tensor(c, device=self.device).float() / 255.0)
                          for c in chunks])

    def _train_probe(self):
        batch = self.buffer.sample_windows(self.rng, 256, 1)
        if batch is None:
            return
        obs, _, countdown = batch
        targets = get_targets(countdown, self.horizon)
        with torch.no_grad():
            h = self._encode(np.asarray(obs[:, 0].cpu() if torch.is_tensor(obs) else obs[:, 0]))
        y = torch.as_tensor(targets[:, 0], dtype=torch.float32, device=self.device)
        a = torch.as_tensor(self.active, dtype=torch.float32, device=self.device)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(self.probe(h), y, reduction="none")
        loss = (bce * a).sum() / (a.sum().clamp(min=1) * len(y))
        self.probe_opt.zero_grad()
        loss.backward()
        self.probe_opt.step()

    def _update_probe_skill(self, obs, targets):
        obs = obs.reshape(-1, *obs.shape[2:])
        y = targets.reshape(-1, self.L).astype(np.float32)
        with torch.no_grad():
            p = torch.sigmoid(self.probe(self._encode(obs))).cpu().numpy()
        p = np.clip(p, 1e-4, 1 - 1e-4)
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=0)
        rate = np.clip(y.mean(axis=0), 1e-6, 1 - 1e-6)
        base = -(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))
        skill = np.where(base > 1e-3, 1 - loss / np.maximum(base, 1e-3), 0.0)
        self.probe_skill = self.skill_decay * self.probe_skill + (1 - self.skill_decay) * skill

    # 3.5 relevance
    def _relevance(self): # measures correlation between each feature and each outcome
        buf = self.buffer
        low = max(0, buf.total_steps - buf.capacity, buf.labeled_until - self.relevance_window)
        if buf.labeled_until - low < 2:
            return self.relevance
        countdown = buf.countdown[buf.index(low, buf.labeled_until)].reshape(-1, self.L)
        columns = np.flatnonzero(self.active & ~self.is_outcome & (self.horizon >= self.min_horizon))
        relevance, self.explained = np.zeros(self.L), np.zeros(self.L)
        if len(columns) > 0:
            horizon = self.horizon[columns][None, :]
            labels = (countdown[:, columns] <= horizon).astype(np.float32)
            p_label, i_label, e = labels.mean(axis=0), 1 - labels.mean(axis=0), 1e-12
            per_outcome = []
            explained_list = [] # for logging only
            for weight, outcome in zip(self.outcome_weights, self.outcome_columns):
                if self.events_seen[outcome] < self.min_events:
                    per_outcome.append(np.zeros(len(columns)))
                    explained_list.append(np.zeros(len(columns))); continue
                y = (countdown[:, [outcome]] <= horizon).astype(np.float32)
                p_outcome = y.mean(axis=0); i_outcome = 1 - p_outcome
                p_both = (labels * y).mean(axis=0)
                joints = [p_both, p_label - p_both, p_outcome - p_both, i_label - p_outcome + p_both]
                prods = [p_label * p_outcome, p_label * i_outcome, i_label * p_outcome, i_label * i_outcome]
                mutual_information = sum(np.maximum(j, 0) * np.log((np.maximum(j, 0) + e) / (p + e))
                            for j, p in zip(joints, prods))
                entropy = -(p_outcome * np.log(p_outcome + e) + i_outcome * np.log(i_outcome + e))
                explained = np.clip(mutual_information / np.maximum(entropy, 1e-9), 0.0, 1.0)
                explained_list.append(explained)
                per_outcome.append(weight * explained / max(explained.max(), self.relevance_floor))
            self.explained[columns] = np.max(explained_list, axis=0)
            self.explained_by_outcome = np.zeros((self.L, len(self.outcome_tags)))
            self.explained_by_outcome[columns] = np.stack(explained_list, axis=1) # [L, O]
            self.relevance_by_outcome = np.zeros((self.L, len(per_outcome)))
            self.relevance_by_outcome[columns] = np.stack(per_outcome, axis=1)
            relevance[columns] = self.relevance_by_outcome[columns].max(axis=1)
        relevance[self.outcome_columns] = 1.0 if self.outcomes_as_features else 0.0
        d = self.relevance_decay
        return relevance if not self.relevance.any() else d * self.relevance + (1 - d) * relevance

    def _relevance_overlap(self, tag_a, tag_b): # how much overlap is between the different outcomes
        if self.relevance_by_outcome is None:
            return 0
        a = self.relevance_by_outcome[:, self.outcome_tags.index(tag_a)]
        b = self.relevance_by_outcome[:, self.outcome_tags.index(tag_b)]
        total = np.maximum(a, b).sum()
        return float(np.minimum(a, b).sum() / total) if total > 0 else 0.0

    # 3.6 dropout
    def _draw_feature_mask(self, env_id): # new dropout mask for new episode
        self.gate_sum_in_eps[env_id] = 0.0
        self.updates_in_eps[env_id] = 0.0
        if not self.dropout_enabled:
            self.feature_on[env_id] = True
            self.all_off[env_id] = False
            return
        mask = torch.rand(self.L, device=self.device) >= self.dropout_prob
        self.all_off[env_id] = np.random.rand() < self.all_off_prob
        if self.all_off[env_id]:
            mask[:] = False
        self.feature_on[env_id] = mask

    @staticmethod # mean return of on - off; z = (x̄1 - x̄2) / sqrt( s1²/n1 + s2²/n2 ) Welch's t-test
    def _diff_of_means(returns, on, off, min_group_size):
        r = returns[:, None]
        n_on, n_off = on.sum(0), off.sum(0)
        mean_on = (on * r).sum(0) / np.maximum(n_on, 1)
        mean_off = (off * r).sum(0) / np.maximum(n_off, 1)
        var_on = (on * (r - mean_on) ** 2).sum(0) / np.maximum(n_on - 1, 1)
        var_off = (off * (r - mean_off) ** 2).sum(0) / np.maximum(n_off - 1, 1)
        standard_error = np.sqrt(var_on / np.maximum(n_on, 1) + var_off / np.maximum(n_off, 1))
        enough_data = (n_on >= min_group_size) & (n_off >= min_group_size)
        diff = np.where(enough_data, mean_on - mean_off, 0.0)
        z = np.where(enough_data, diff / np.maximum(standard_error, 1e-9), 0.0)
        return diff, z, enough_data #TODO should z be named t?

    def _update_benefit(self):
        if len(self.finished_eps) < self.min_eps_for_eval or self.new_eps_since_eval == 0:
            return
        self.new_eps_since_eval = 0
        returns = np.array([e[0] for e in self.finished_eps], dtype=np.float64)
        raw_returns = returns.copy()
        feature_on = np.stack([e[1] for e in self.finished_eps])
        active = np.stack([e[2] for e in self.finished_eps])
        all_off = np.array([e[3] for e in self.finished_eps])[:, None]

        window = min(100, len(returns)) # detrend returns
        padded = np.pad(returns, (window // 2, window - 1 - window // 2), mode="edge")
        returns = returns - np.convolve(padded, np.ones(window) / window, mode="valid")

        self.benefit, self.benefit_z, enough = self._diff_of_means(
            returns, feature_on & active & ~all_off, ~feature_on & active & ~all_off, self.min_group_size)
        total, total_z, enough_total = self._diff_of_means(returns, ~all_off, all_off, self.min_group_size)
        self.total_benefit, self.total_z = float(total[0]), float(total_z[0])
        no_support = all_off[:, 0]
        if no_support.sum() >= self.min_group_size and (~no_support).sum() >= self.min_group_size:
            self.return_all_off = float(raw_returns[no_support].mean())
            self.return_with_features = float(raw_returns[~no_support].mean())
            self.relative_total_benefit = (self.return_with_features - self.return_all_off) / max(abs(self.return_all_off), 1e-6)
        
        trust_from_z = lambda z: np.clip(1.0 + (z + self.trust_tolerance_z) / self.trust_scale_z, 0.0, 1.0)
        recover = lambda trust: trust + self.trust_recovery_rate * (1.0 - trust)
        self.feature_trust = np.where(enough, trust_from_z(self.benefit_z), recover(self.feature_trust))
        self.system_trust = max(self.system_trust_floor, float(trust_from_z(self.total_z)) if enough_total[0] else recover(self.system_trust))

    # 3.7 gates, selection
    def _gate_target(self):
        self.ramp = np.clip((self.skill - self.skill_low) / (self.skill_high - self.skill_low), 0.0, 1.0) # _/‾ shape
        self.relevance = self._relevance()
        self.novelty = np.clip((self.skill - self.probe_skill) / np.maximum(self.skill, 0.05), 0.0, 1.0)
        rate_factor = np.clip((1.0 - self.rate) / (1.0 - self.rate_free), 0.0, 1.0)
        self.weight = self.relevance ** self.relevance_exp * self.novelty ** self.novelty_exp * rate_factor
        boost = 1.0 + self.benefit_boost * np.clip((self.benefit_z - self.benefit_z_threshold) / self.benefit_boost_range, 0.0, 1.0) # boost features that have proven themselves benefitial
        self.score = self.ramp * self.weight * boost * self.active
        return self._select_features()

    def _select_features(self): # sets self.selected and self.target, returns target for each feature
        self._update_label_corr()
        previously_selected = self.selected.copy() # for hysteresis
        margin = self.hysteresis_final * min(self.update_count / max(self.total_updates, 1), 1.0)
        margin = min(margin, 1.0 / max(self.selection_cutoff, 1e-6) - 1.0)
        remaining = self.score > 0 # all valid features that have not been selected yet
        self.selected = np.zeros(self.L, dtype=bool)
        target = np.zeros(self.L)
        max_corr = np.zeros(self.L) if self.outcomes_as_features else np.max(self.label_corr[self.outcome_columns], axis=0)
        first = None # stop the loop after effectiveness drops below selection_cutoff of first effectiveness
        while remaining.any():
            penalty = np.clip((max_corr - self.corr_free) / max(1.0 - self.corr_free, 1e-6), 0.0, 1.0)
            effective = self.score * self.feature_trust * (1.0 - penalty) * remaining
            i = int(effective.argmax())
            if first is None:
                first = effective[i]
            curoff = self.selection_cutoff * first
            enter, stay = curoff * (1.0 + margin), curoff * (1.0 - margin)
            if effective[i] < max(self.min_target, stay):
                break # no remaining feature passes the minimum threshold
            remaining[i] = False
            if effective[i] < max(self.min_target, stay if previously_selected[i] else enter):
                continue # feature doesn't qualify but others still can
            self.selected[i] = True
            target[i] = effective[i]
            max_corr = np.maximum(max_corr, self.label_corr[i])
        self.target = np.clip(target, 0.0, 1.0)
        return target * self.system_trust

    def _move_gate(self, target_gate):
        gate = self.gate.cpu().numpy()
        self.set_gate(gate + self.gate_step_factor * (target_gate - gate))

    # 4. diagnosis, output
    def get_scalar_stats(self, loss=None):
        act, sel = self.active, self.selected
        mean = lambda x, m: float(x[m].mean()) if m.any() else 0.0
        gate = self.gate.detach().cpu().numpy()
        stats = {
            #"n_active": float(act.sum()),
            "n_selected": float(sel.sum()),
            "skill_mean_active": mean(self.skill, act),
            "skill_mean_selected": mean(self.skill, sel),
            "relevance_mean_active": mean(self.relevance, act),
            "relevance_mean_selected": mean(self.relevance, sel),
            "gate_mean_active": mean(gate, act),
            "gate_mean_selected": mean(gate, sel),
            "gate_sum": float(gate.sum()),
            "relevance/overlap_up": self._relevance_overlap("up1", "up2"),
            "relevance/overlap_dn": self._relevance_overlap("dn1", "dn2"),
            "relevance/overlap_rew_up1": self._relevance_overlap("rew", "up1"),
            "n_selection_changes": self.n_selection_changes
        }
        if self.encoder is not None:
            stats["probe_mean_skill_active"] = mean(self.probe_skill, act)
            stats["probe_mean_skill_selected"] = mean(self.probe_skill, sel)
            stats["skill_minus_probe_active"] = mean(self.skill - self.probe_skill, act)
            stats["skill_minus_probe_selected"] = mean(self.skill - self.probe_skill, sel)
        if loss is not None:
            stats["loss"] = loss
        if self.dropout_enabled:
            stats["dropout/total_benefit_z"] = self.total_z
            stats["dropout/system_trust"] = self.system_trust
            stats["dropout/features_evaluated"] = int((self.benefit_z != 0).sum())
            if np.isfinite(self.return_all_off):
                stats["dropout/return_all_off"] = self.return_all_off
            if np.isfinite(self.return_with_features):
                stats["dropout/return_with_features"] = self.return_with_features
            if np.isfinite(self.relative_total_benefit):
                stats["dropout/relative_total_benefit"] = self.relative_total_benefit

        return stats

    @torch.no_grad() # measures how sensitive the agent is to each feature, called before save
    def measure_feature_sensitivity(self, agent, obs, prediction, action):
        _, base_logp, _, base_value = agent.get_action_and_value(obs, prediction, action)
        shuffle = torch.randperm(len(obs), device = obs.device)
        result = []
        for i in range(prediction.shape[1]):
            changed = prediction.clone()
            changed[:, i] = prediction[shuffle, i]
            _, logp, _, value = agent.get_action_and_value(obs, changed, action)
            result.append((logp - base_logp).abs().mean() + (value.flatten() - base_value.flatten()).abs().mean())
    
        self.sensitivity = torch.stack(result).cpu().numpy() # [L]

    def diagnose_slots(self):
        buf = self.buffer
        steps = min(buf.total_steps, buf.capacity)
        present = (buf.objects[:steps, :, :, :4] != 0).any(axis=-1).mean(axis=(0, 1))
        by_category = defaultdict(list)
        for slot, p in zip(self.slots, present):
            by_category[slot["category"]].append(p)
        lines = []
        for category, p in sorted(by_category.items()):
            lines.append(f"{category:24s} slots={len(p):4d} takes up: mean={np.mean(p):.2f} max={np.max(p):.2f}")
        return lines

    def _feature_table(self):
        def arr(x):
            if x is None:
                return np.full(self.L, np.nan)
            return (x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)).astype(float)
        g = lambda name: getattr(self, name, None)    
        rel_by_out, expl_by_out = g("relevance_by_outcome"), g("explained_by_outcome")
        correlation = self.label_corr.copy()
        np.fill_diagonal(correlation, 0.0)
        partner = correlation.argmax(axis=1)
        active = np.asarray(self.active, dtype=bool)
        selected = np.asarray(getattr(self, "selected", np.zeros(self.L)), dtype=bool)
        via = np.array([self.outcome_tags[int(rel_by_out[i].argmax())] if rel_by_out is not None and 
                        rel_by_out[i].max() > 0 else "---" for i in range(self.L)])
        similar = np.array([f"({self.names[partner[i]]}, {correlation[i, partner[i]]:.2f})" for i in range(self.L)])
        columns = [
            Column("flag", "", "{}", np.where(selected, "#", "."), "always", "# selected, . active"), 
            Column("gate", "gate", "{:6.2f}", arr(g("gate")), "core", "weight of F"),
            Column("target", "target", "{:6.2f}", arr(g("target")), "core", "goal value for gate"),
            Column("score", "score", "{:6.2f}", arr(g("score")), "core", "determines target (based on ramp, weight)"),
            Column("ramp", "ramp", "{:6.2f}", arr(g("ramp")), "score", "skill scaled and clipped by skill_low/high"),
            Column("novelty", "nov", "{:6.2f}", arr(g("novelty")), "score", "normalized difference of skill and probe skill"),
            Column("weight", "w", "{:6.2f}", arr(g("weight")), "score", "weighted prod of relevance, novelty and rate_factor"),
            Column("skill", "skill", "{:6.2f}", arr(g("skill")), "quality", "how well SupportSystem predicts F"),
            Column("probe_skill", "probe", "{:6.2f}", np.clip(arr(g("probe_skill")), -9.99, 1.0), "quality", "how well Agent alone predicts F"),
            Column("agent_sensitivity", "agent", "{:8.1e}", arr(g("sensitivity")), "quality", "how sensitive is Agent to F"),
            Column("relevance", "rel", "{:6.2f}", arr(g("relevance")), "relevance", "explained, normalized per outcome"),
            Column("explained", "expl", "{:6.2f}", arr(g("explained")), "relevance", "proportion of outcome uncertainty explained by F"),
            Column("via", "via", "{:>4}", via, "relevance", "outcome with highest relevance"),
            Column("rate", "rate", "{:7.2%}", arr(g("rate")), "stats", "frequency of F"),
            Column("horizon", "hor", "{:4.0f}", arr(g("horizon")), "stats", "prediction horizon"),
            Column("events", "events", "{:7.1f}", arr(g("events_seen")), "events", "decayed event count"),
            #Column("benefit", "ben", "{:6.2f}", arr(g("benefit")), "dropout", "return increase caused by feature (according to Dropout)"),
            Column("benefit_z", "ben_z", "{:6.2f}", arr(g("benefit_z")), "dropout", "benefit divided by standard error"),
            Column("feature_trust", "trust", "{:6.2f}", arr(g("feature_trust")), "dropout", "target discount factor based on benefit_z")
        ]
        for k, tag in enumerate(self.outcome_tags):
            columns.append(Column(f"rel_{tag}", f"r_{tag}", "{:5.2f}", arr(None if rel_by_out is None else rel_by_out[:, k]), "outcomes", f"relevance via {tag}"))
            columns.append(Column(f"expl_{tag}", f"e_{tag}", "{:5.2f}", arr(None if expl_by_out is None else expl_by_out[:, k]), "outcomes_raw", f"explained via {tag} (raw)"))
        columns += [Column("name", "name", "{:<30}", np.array(self.names), "always"),
                   Column("similar", "(similar feature, corr)", "{:<40}", similar, "similar"),
                   Column("active", "active", "{:d}", active, "meta"), 
                   Column("selected", "selected", "{:d}", selected, "meta")]
        assert len({c.name for c in columns}) == len(columns), "columns may not share the same name"
        return columns

    #groups control which columns are displayed in the table
    def write_table(self, path, step, groups=("core", "score", "quality", "relevance", "stats", "similar", "dropout")):
        columns = self._feature_table() # other groups: "events", "outcomes", "outcomes_raw", 
        by_name = {c.name: c.values for c in columns}
        is_empty = lambda c: c.values.dtype.kind == "f" and np.isnan(c.values).all()
        shown = [c for c in columns if (c.group in groups or c.group == "always") and not is_empty(c)]
        nr = lambda name: np.nan_to_num(by_name[name].astype(float))
        order = np.lexsort((-nr("skill"), -nr("score"), -np.where(self.selected, nr("target"), 0.0), 
                            -np.where(self.selected, nr("gate"), 0.0), ~by_name["active"], ~by_name["selected"])) # last key is primary
        cells = {c.name: [c.fmt.format(v) for v in c.values] for c in shown}
        width = {c.name: max([len(c.header)] + [len(s) for s in cells[c.name]]) for c in shown}
        pad = lambda c, s: s.ljust(width[c.name]) if "<" in c.fmt else s.rjust(width[c.name])
        lines = [f"global_step={step}, update_count={self.update_count} | flag: (# selected, . active)"]
        lines += [f"{c.header}: {c.help}" for c in shown if c.help] + ["=" * 100]
        lines.append(" ".join(pad(c, c.header) for c in shown))
        lines += [" ".join(pad(c, cells[c.name][i]) for c in shown) for i in order if by_name["active"][i]]
        inactive = [self.names[i] for i in order if not by_name["active"][i]]
        lines.append(f"inactive features ({len(inactive)}/{self.L}): {inactive}")
        lines += self.diagnose_slots()
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def append_log(self, path, step):
        columns = [c for c in self._feature_table() if c.name != "flag"]
        def cell(c, i):
            v, kind = c.values[i], c.values.dtype.kind
            return float(f"{v:.5g}") if kind == "f" else int(v) if kind == "b" else v
        new_file = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["step"] + [c.name for c in columns])
            for i in range(self.L):
                writer.writerow([step] + [cell(c, i) for c in columns])

    def save(self, path_prefix, global_step):
        torch.save({"model": self.model.state_dict(), "ema": self.ema.state_dict()}, f"{path_prefix}.pt")
        #maybe add model config data here as json
        self.write_table(f"{path_prefix}_table.txt", global_step)
        self.append_log(f"{path_prefix}_log.csv", global_step)

