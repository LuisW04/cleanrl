import copy
import numpy as np
import torch
import torch.nn.functional as F
from cleanrl_utils.support.context_buffer import ContextBuffer
from cleanrl_utils.support.dataset_collector import encode_objects
import json
import os
import csv
#import sys
#module_dir = os.path.abspath("~/projects/bachelor-thesis/src")
#sys.path.insert(0, module_dir)

# activate these imports with: export PYTHONPATH=$PYTHONPATH:~/projects/bachelor-thesis/src
from label_data import label_file, initial_padding, build_label_config
from data_analysis import generate_candidate_events

RADII = (0, 8, 32) #(0, 4, 8, 16, 32)
NEVER = 255 # an event that never occurs

class SupportBuffer:
    def __init__(self, capacity, num_envs, num_slots, num_labels, obs_shape=(4, 84, 84)):
        self.capacity, self.num_envs = C, E = capacity, num_envs
        self.obs = np.zeros((C, E, *obs_shape), np.uint8)
        self.objects = np.zeros((C, E, num_slots, 5), np.int32)
        self.prev_actions = np.zeros((C, E), np.int64)
        self.terminations = np.zeros((C, E), bool)
        self.truncations = np.zeros((C, E), bool)
        self.predictions = np.zeros((C, E, num_labels), np.float32) #predictions made during data collection
        self.labels = np.zeros((C, E, num_labels), np.uint8)
        self.countdown = np.full((capacity, num_envs, num_labels), NEVER, dtype=np.uint8)
        self.rewards = np.zeros((C, E), np.float32)
        self.gain = np.zeros((C, E), np.float32)
        self.death = np.zeros((C, E), bool)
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
        return self.obs[idx, e], self.prev_actions[idx, e], self.labels[idx, e]


class SupportSystem:
    def __init__(self, make_model, metadata, num_envs, device, feature_specs=None, buffer_size=100_000, 
                 batch_size=64, seq_len=16, updates_per_iter=4, lr=1e-4, ema_tau=0.995, min_samples=20_000, 
                 skill_decay=0.9, stop_fraction=0.2, skill_low=0.1, skill_high=0.7, gate_step_factor=0.05, max_label_corr=0.9,
                 min_events=30, relevance_window=20_000, relevance_decay=0.9, seed=0, gain_weight=1.0, death_weight=1.0,
                 relevance_exp=1.0, novelty_exp=1.0, target_rate=0.3, max_horizon=128, outcome_horizon=10):
        #TODO instead of this init code pile, one line per variable + explanation comment, grouped thematically
        self.device, self.updates_per_iter, self.rng = device, updates_per_iter, np.random.default_rng(seed)
        self.num_envs, self.batch_size, self.seq_len, self.target_rate = num_envs, batch_size, seq_len, target_rate
        self.min_samples, self.skill_decay, self.ema_tau = min_samples, skill_decay, ema_tau
        self.stop_fraction, self.skill_low, self.skill_high = stop_fraction, skill_low, skill_high
        self.gate_step_factor, self.max_label_corr = gate_step_factor, max_label_corr
        self.relevance_window, self.relevance_decay = relevance_window, relevance_decay
        self.max_horizon, self.outcome_horizon = max_horizon, outcome_horizon #TODO maybe determine outcome horizon dynamically
        self.min_events = min_events
        self.horizon = None
        self.num_slots = metadata["num_slots"]
        self.outcome_min_positives = min_events * (outcome_horizon + 1) #TODO
        
        if feature_specs is not None:   #TODO rework this so that metadata and feature_specs are no longer args at some point
            self.label_config = build_label_config(metadata, (), feature_specs)
        else:
            feature_specs, self.label_config = self._build_features(metadata)
        self.names = [f["name"] for f in feature_specs]
        self.L = L = len(self.names)

        self.model = make_model(L, seq_len).to(device)
        self.ema = copy.deepcopy(self.model).eval() # exponential moving average of the support model
        self._loss_ema = self._base_ema = None
        for p in self.ema.parameters():
            p.requires_grad_(False)
        
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.context = ContextBuffer(self.ema, num_envs, seq_len, device, feature_mask=torch.arange(L, device=device))
        self.buffer = SupportBuffer(buffer_size //num_envs, num_envs, metadata["num_slots"], L)
        
        self.gate, self.default = torch.ones(L, device=device), torch.zeros(L, device=device) #default for closed gates
        self.skill, self.rate, self.relevance, self.positives, self.target, self.score = np.zeros(L), np.zeros(L), np.zeros(L), np.zeros(L), np.zeros(L), np.zeros(L)
        self.n_seen, self.sum_x, self.sum_xy, self.label_corr = 0, np.zeros(L), np.zeros((L, L)), np.zeros((L, L))
        self.selected, self.active, self.stats_decay = np.zeros(L, dtype=bool), np.zeros(L, dtype=bool), 0.999
        self.rate_free, self.corr_free = 0.5, 0.5 # features with values above the free rates are punished
        self.weight_floor = 0.2 # could be an arg too, used in _gate_target()

        self.gain_weight, self.death_weight = gain_weight, death_weight
        self.relevance_exp, self.novelty_exp = relevance_exp, novelty_exp

        self.encoder, self.probe_skill = None, np.zeros(L)
        self.events_seen = np.zeros(L)

    @property
    def n_features(self):
        return self.L
    
    def set_gate(self, gate):
        self.gate = torch.as_tensor(gate, dtype=torch.float32, device=self.device)

    # encoder is the agents network, used to see how well the agent can predict the features themselves
    def set_encoder(self, encoder, probe_lr=1e-3):
        self.encoder = encoder
        with torch.no_grad():
            dim = encoder(torch.zeros(1, *self.buffer.obs.shape[2:], device=self.device)).shape[-1]
        self.probe = torch.nn.Linear(dim, self.L).to(self.device)
        self.probe_opt = torch.optim.Adam(self.probe.parameters(), lr=probe_lr)

    #called after envs.reset(). frames: uint8 [E, 4, 84, 84], objects: int32 [E, S, 5]
    def reset(self, obs, envs):
        zeros = np.zeros(self.num_envs, bool) #for termination, truncation
        return self._predict(obs, self._get_objects(envs), None, np.zeros(self.num_envs, np.float32), zeros, zeros)

    #called after envs.step() -> predictions [E, L]
    def step(self, obs, envs, action, reward, terminations, truncations):
        return self._predict(obs, self._get_objects(envs), action, reward, terminations, truncations)

    #called once per PPO iteration, labels, trains and returns skalars for TensorBoard
    def update(self):
        self._label_new_data()
        if self.horizon is None: # horizons are computed after min_samples collected
            if self.buffer.labeled_until * self.num_envs < self.min_samples:
                return {}
            self._init_horizons()
        loss = self._train()
        if self.encoder is not None and self.active.any():
            self._train_probe()
        self._move_gate(self._gate_target())
        gate = self.gate.cpu().numpy()
        return self.get_scalar_stats(loss)

    def get_scalar_stats(self, loss=None):
        act, sel = self.active, self.selected
        mean = lambda x, m: float(x[m].mean()) if m.any() else 0.0
        gate = self.gate.detach().cpu().numpy()
        stats = {
            "n_active": float(act.sum()),
            "n_selected": float(sel.sum()),
            "skill_mean_active": mean(self.skill, act),
            "skill_mean_selected": mean(self.skill, sel),
            "relevance_mean_active": mean(self.relevance, act),
            "relevance_mean_selected": mean(self.relevance, sel),
            "gate_mean_active": mean(gate, act),
            "gate_mean_selected": mean(gate, sel),
            "gate_sum": float(gate.sum())
        }
        if self.encoder is not None:
            stats["probe_mean_skill_active"] = mean(self.probe_skill, act)
            stats["probe_mean_skill_selected"] = mean(self.probe_skill, sel)
            stats["skill_minus_probe_active"] = mean(self.skill - self.probe_skill, act)
            stats["skill_minus_probe_selected"] = mean(self.skill - self.probe_skill, sel)
        if loss is not None:
            stats["loss"] = loss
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

    def save(self, path_prefix, global_step):
        torch.save({"model": self.model.state_dict(), "ema": self.ema.state_dict()}, f"{path_prefix}.pt")
        #maybe add model config data here as json
        table = self.feature_table()
        self.write_table(f"{path_prefix}_table.txt", global_step, table)
        self.append_log(f"{path_prefix}_log.csv", global_step, table)

    def feature_table(self): # generates a table with all stats for each feature
        gate = self.gate.detach().cpu().numpy()
        rows = []
        correlation = self.label_corr.copy()
        np.fill_diagonal(correlation, 0.0)
        partner = correlation.argmax(axis=1)
        for i, name in enumerate(self.names):
            row = {"name": name, "active": bool(self.active[i]), "selected": bool(self.selected[i]),
                   "gate": float(gate[i]), "target": float(self.target[i]), "score": float(self.score[i]), 
                   "skill": float(self.skill[i]), "relevance": float(self.relevance[i]), "rate": float(self.rate[i]),
                   "horizon": int(self.horizon[i]), "most_similar": self.names[partner[i]], "similar_corr": float(correlation[i, partner[i]])}
            if self.encoder is not None:
                row["probe_skill"] = float(self.probe_skill[i])
            if self.sensitivity is not None:
                row["agent_sensitivity"] = float(self.sensitivity[i])
            rows.append(row)
        return rows

    def write_table(self, path, step, table):
        rows = sorted(table, key=lambda r: -r["gate"])
        lines = [f"global_step={step} | flag: (* selected, . active, x inactive), gate: weight of feature,",
                 "target: goal value for gate, score: determines target, skill: how well SupportSystem predicts feature",
                 "rel(evance): how correlated is feature with gain/death, probe: how well can agent alone predict the feature ",
                 "rate: feature frequence, corr: highest correlation to other feature, agent: how sensitive is agent to feature",
                 "    gate  target score  skill   rel   probe   rate horizon corr  agent  name  (similar feature)"]
        for r in rows:
            flag = "*" if r["selected"] else ("." if r["active"] else "x")
            probe, agent = np.clip(r.get("probe_skill", float("nan")), -9.99, 1), r.get("agent_sensitivity", float("nan"))
            lines.append(f"{flag} {r['gate']:6.2f} {r['target']:6.2f} {r['score']:6.2f} "
                         f"{r['skill']:6.2f} {r['relevance']:6.2f} "
                         f"{probe:6.2f} {r['rate']:7.2%}  {r['horizon']:03d} {r['similar_corr']:5.2f} "
                         f"{agent:6.2f} {r['name']} ({r['most_similar']})")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def append_log(self, path, step, table):
        new_file = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["step", "name", "active", "selected", "gate", "skill", "relevance", "probe_skill", "rate", "horizon", "agent"])
            for r in table:
                writer.writerow([step, r["name"], int(r["selected"]), round(r["gate"], 4), round(r["target"], 4), round(r["score"], 4),
                                round(r["skill"], 4), round(r["relevance"], 4), round(r.get("probe_skill", float("nan")), 4),
                                f"{r['rate']:.2e}", r["horizon"], round(r.get("agent_sensitivity", float("nan")), 4)])

    # private methods ==================

    @staticmethod
    def _build_features(metadata, player_category="Player", radii=RADII):
        label_config = build_label_config(metadata, (), None, True)
        feature_specs = generate_candidate_events(label_config, player_category, radii)
        label_config["llm_features"] = feature_specs # since old code is reused here, the name "llm_features" is misleading
        return feature_specs, label_config

    def _init_horizons(self):
        buf = self.buffer
        low = max(0, buf.total_steps - buf.capacity)
        idx = buf.index(low, buf.labeled_until)
        countdown = buf.countdown[idx] # uint8 [n, E, L]
        self.horizon = self._choose_horizons(countdown.reshape(-1, self.L))
        targets = countdown <= self.horizon
        buf.labels[idx] = targets # label afterwards, since we now know the horizons
        self._accumulate_label_statistics(targets) 


    # computes per label max horizon with event_rate <= target_rate. countdown: unit8 [N, L] (NEVER = 255)
    def _choose_horizons(self, countdown, power_of_two=False):
        horizon = np.empty(self.L, dtype=int)
        for label in range(self.L):
            counts = np.bincount(countdown[:, label], minlength=NEVER+1)[:self.max_horizon + 1]
            rate_at = counts.cumsum() / len(countdown)
            horizon[label] = max((rate_at <= self.target_rate).sum() - 1, 1)
        if power_of_two:
            horizon = np.clip(2 ** np.round(np.log2(horizon)).astype(int), 1, self.max_horizon)
        return horizon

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

    @staticmethod
    def _correlation(a, b): # used to measure correlation between features and outcomes
        a, b = a - a.mean(axis=0), b - b.mean(axis=0)
        return (a.T @ b / len(a)) / (a.std(axis=0)[:, None] * b.std(axis=0)[None, :] + 1e-8)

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
        return self.gate * predictions + (1 - self.gate) * self.default

    def _move_gate(self, target_gate):
        gate = self.gate.cpu().numpy()
        self.set_gate(gate + self.gate_step_factor * (target_gate - gate))

    def _gate_target(self): #legacy gates: return np.ones_like(self.L) #return np.clip(self.skill / self.skill_target, 0, 1)
        ramp = np.clip((self.skill - self.skill_low) / (self.skill_high - self.skill_low), 0.0, 1.0) # _/‾ shape
        self.relevance = self._relevance()
        eligible = self.active & (ramp > 0) #exclude inactive/unskilled events for relevance normalization
        novelty = 1.0 - np.clip(self.probe_skill, 0.0, 1.0)
        rate_factor = np.clip((1.0 - self.rate) / (1.0 - self.rate_free), 0.0, 1.0)
        weight = self.relevance ** self.relevance_exp * novelty ** self.novelty_exp * rate_factor
        w_max = weight[eligible].max() if weight[eligible].any() else 0.0
        weight = np.clip(weight / max(w_max, self.weight_floor), 0.0, 1.0) if w_max > 0 else np.zeros(self.L)
        score = ramp * weight * self.active
        return self._select_features(score)

    def _select_features(self, score): # sets self.selected, returns target for each feature
        MIN_GATE = 0.01
        remaining = score > 0 # all valid features that have not been selected yet
        self.selected = np.zeros(self.L, dtype=bool)
        target = np.zeros(self.L)
        max_corr = np.zeros(self.L) # highest correlation with an already selected feature
        first = None # stop the loop after effectiveness drops below stop_fraction of first effectiveness
        while True:
            penalty = np.clip((max_corr - self.corr_free) / max(1.0 - self.corr_free, 1e-6), 0.0, 1.0)
            effective = score * (1 - penalty) * remaining
            i = int(effective.argmax())
            if first is None:
                first = effective[i]
            if effective[i] < max(MIN_GATE, self.stop_fraction * first):
                break
            self.selected[i], remaining[i] = True, False
            target[i] = effective[i]
            max_corr = np.maximum(max_corr, self.label_corr[i])
        self.target = target
        return target

    def _relevance(self):
        buf = self.buffer
        low = max(0, buf.total_steps - buf.capacity, buf.labeled_until - self.relevance_window)
        if buf.labeled_until - low < 2:
            return self.relevance
        idx = buf.index(low, buf.labeled_until)
        labels = buf.labels[idx].reshape(-1, self.L).astype(np.float32) # [N, L], N=Tw*E, Tw= Steps/Window
        outcomes = np.stack([buf.gain[idx].reshape(-1), buf.death[idx].reshape(-1)], axis=1) # [N, 2]
        outcomes = (outcomes > 0).astype(np.float32)

        n, e = len(labels), 1e-12
        p_label = labels.mean(axis=0)[:, None] # [L, 1]
        p_outcome = outcomes.mean(axis=0)[None, :] # [1, 2]
        p_both = labels.T @ outcomes / n # [L, 2] = P(label=1 and outcome=1)
        i_label, i_outcome = 1 - p_label, 1 - p_outcome # inverses
        joints = [p_both, p_label - p_both, p_outcome - p_both, i_label - p_outcome + p_both]
        prods = [p_label * p_outcome, p_label * i_outcome, i_label * p_outcome, i_label * i_outcome]
        mutual_information = sum(np.maximum(joint, 0) * np.log((np.maximum(joint, 0) + e) / (prod + e))
            for joint, prod in zip(joints, prods))
        outcome_entropy = -(p_outcome * np.log(p_outcome + e) + i_outcome * np.log(i_outcome + e))
        explained_fraction = np.clip(mutual_information / np.maximum(outcome_entropy, 1e-9), 0.0, 1.0)
        
        reward_events, death_events = (buf.rewards[idx] > 0).sum(), buf.terminations[idx].sum()
        explained_fraction[:, np.array([reward_events, death_events]) < self.min_events] = 0.0 # exclude rare events for stability
        outcome_weights = np.array([self.gain_weight, self.death_weight])[None, :]
        relevance = (explained_fraction * outcome_weights).max(axis=1) # [L] biggest correlation per feature

        relevance[self.events_seen < self.min_events] = 0
        d = self.relevance_decay
        return relevance if not self.relevance.any() else d * self.relevance + (1 - d) * relevance

    def _get_objects(self, envs):
        return encode_objects([e.unwrapped.objects for e in envs.envs], self.num_slots)

    def _label_new_data(self):
        buf = self.buffer
        ready = buf.total_steps - (int(self.max_horizon) + 1)
        start = buf.labeled_until
        if ready <= start:
            return
        idx = buf.index(start, buf.total_steps)
        countdown, _, _, _ = label_file(buf.objects[idx], buf.truncations[idx], buf.terminations[idx],
                                        initial_padding(buf.objects[idx]), None, self.label_config) 
        assert countdown.shape[2] == self.L, f"{countdown.shape[2]} (labels) does not match {self.L} (features)"
        n = ready - start
        countdown = countdown[:n]
        countdown =  np.where((countdown < 0) | (countdown > self.max_horizon), NEVER, countdown).astype(np.uint8)
        buf.countdown[idx[:n]] = countdown
        self.events_seen = self.stats_decay * self.events_seen + (countdown == 0).sum(axis=(0, 1))
        buf.labeled_until = ready
        gain, death = self._future_outcomes(buf.rewards[idx], buf.terminations[idx], buf.truncations[idx])
        buf.gain[idx[:n]], buf.death[idx[:n]] = gain[:n], death[:n]
        if self.horizon is None:
            return
        targets = countdown <= self.horizon #((countdown[:n] >= 0) & (countdown[:n] <= self.horizon)).astype(np.uint8) # [n, E, L]
        buf.labels[idx[:n]] = targets
        self._update_skill(buf.predictions[idx[:n]], targets) # evaluate support model using newly labeled data
        if self.encoder is not None:
            self._update_probe_skill(buf.obs[idx[:n]], targets)
        self._accumulate_label_statistics(targets)

    def _accumulate_label_statistics(self, targets): # targets [n, E, L]
        x = targets.reshape(-1, self.L).astype(np.float64) # [n*E, L]
        d = self.stats_decay
        self.n_seen = d * self.n_seen + len(x) #TODO n_seen vs events_seen vs sum_x
        self.sum_x = d * self.sum_x + x.sum(axis=0)
        self.sum_xy = d * self.sum_xy + x.T @ x
        self.rate = self.sum_x / self.n_seen
        activate = self.events_seen >= self.min_events
        deactivate = self.events_seen < 0.5 * self.min_events
        self.active = (self.active | activate) & ~deactivate
        self._update_label_corr()
        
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
        self.default = torch.as_tensor(self.rate, dtype=torch.float32, device=self.device)
        self.skill = np.where(self._base_ema > 1e-3, 1 - self._loss_ema / np.maximum(self._base_ema, 1e-3), 0)

    def _update_label_corr(self):
        mean = self.sum_x / self.n_seen
        cov = self.sum_xy / self.n_seen - np.outer(mean, mean)
        var = np.diag(cov).copy()
        std = np.sqrt(np.maximum(var, 1e-12))
        corr = np.abs(cov / np.outer(std, std)) # abs because negatively correlated labels are also redundant
        constant = var < 1e-8 # almost never/always positive => no correlation
        corr[constant, :] = 0.0
        corr[:, constant] = 0.0
        self.label_corr = corr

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
            obs, actions, targets = (torch.as_tensor(x, device=self.device) for x in batch)
            logits = self.model(obs, actions) # [B, T, L] 
            bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
            loss = (bce * active).sum() / (active.sum() * logits.shape[0] * logits.shape[1])
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            with torch.no_grad():
                for p_ema, p in zip(self.ema.parameters(), self.model.parameters()):
                    p_ema.mul_(self.ema_tau).add_(p, alpha= 1 - self.ema_tau)
                for b_ema, b in zip(self.ema.buffers(), self.model.buffers()):
                    b_ema.copy_(b)
            losses.append(loss.item())
        return float(np.mean(losses)) if losses else None

    @torch.no_grad()
    def _encode(self, obs): #uses the agents network to encode obs for the probe
        chunks = np.array_split(obs, max(1, len(obs) // 512))
        return torch.cat([self.encoder(torch.as_tensor(c, device=self.device).float() / 255.0)
                          for c in chunks])

    def _update_probe_skill(self, obs, targets):
        obs = obs.reshape(-1, *obs.shape[2:])
        y = targets.reshape(-1, self.L).astype(np.float32)
        with torch.no_grad():
            p = torch.sigmoid(self.probe(self._encode(obs))).cpu().numpy()
        p = np.clip(p, 1e-4, 1 - 1e-4)
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=0)
        rate = np.clip(self.rate, 1e-6, 1 - 1e-6)
        base = -(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))
        skill = np.where(base > 1e-3, 1 - loss / np.maximum(base, 1e-3), 0.0)
        self.probe_skill = self.skill_decay * self.probe_skill + (1 - self.skill_decay) * skill

    def _train_probe(self):
        obs, _, labels = self.buffer.sample_windows(self.rng, 256, 1)
        h = self._encode(np.asarray(obs[:, 0].cpu() if torch.is_tensor(obs) else obs[:, 0]))
        y = torch.as_tensor(labels[:, 0], dtype=torch.float32, device=self.device)
        a = torch.as_tensor(self.active, dtype=torch.float32, device=self.device)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(self.probe(h), y, reduction="none")
        loss = (bce * a).sum() / (a.sum().clamp(min=1) * len(y))
        self.probe_opt.zero_grad()
        loss.backward()
        self.probe_opt.step()
