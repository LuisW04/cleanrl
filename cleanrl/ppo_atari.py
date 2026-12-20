# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_ataripy
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from cleanrl_utils.atari_wrappers import (  # isort:skip
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)

from typing import Optional
from cleanrl_utils.support.dataset_collector import DatasetCollector
from cleanrl_utils.support.support_models import PredictionTransformer
from cleanrl_utils.support.context_buffer import ContextBuffer
from cleanrl_utils.support.support_system import SupportSystem
from datetime import datetime
import json
import dataclasses
import sys
from ocatari.core import OCAtari



collect_data = False
support_model_name =  "sq_llm" #"sq_seqlen32"
#feature mask can be used to not overwhelm the model with useless info, only used by pretrained support model
feature_mask = np.array(range(5)) #np.array([6, 7, 8, 9]) #np.array(range(6)) #np.array(range(22))
#metadata_path = "support_metadata/seaquest_metadata.json" 
feature_spec_path = None #"support_metadata/divers_collected_feature.json" #"support_metadata/llm_features_1.json"
last_save_global_step = 0

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "BreakoutNoFrameskip-v4"
    """the id of the environment"""
    total_timesteps: int = 10_000_000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 8
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.1
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

    #support model/system
    use_support_model: bool = False
    save_model_interval: int = 100_000
    critic_only_support: bool = False # EXPERIMENTAL
    
    use_support_system: bool = False
    seq_len: int = 16
    selection_cutoff: float = 0.2 # limits the number of selected features (could also use top_k instead)
    novelty_exponent: float = 1.0  
    geometry_events: bool = False # if True, SupportSystem has additional events EXPERIMENTAL
    use_balanced_horizons: bool = False # EXPERIMENTAL
    relevance_floor: float = 0.05
    suprise_weight: float = 1.0
    target_rate: float = 0.3
    all_off_prob: float = 0.05

def make_env(env_id, idx, capture_video, run_name):
    def thunk():
        env = OCAtari(env_id, mode="ram", hud=True, obs_mode="ori",  render_mode="rgb_array")
        env.ale = env._ale 
        if capture_video and idx == 0:
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        '''
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        '''
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = ClipRewardEnv(env)
        env = gym.wrappers.ResizeObservation(env, (84, 84))
        env = gym.wrappers.GrayScaleObservation(env)
        env = gym.wrappers.FrameStack(env, 4)
        return env

    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs, use_support_model = False, num_features = 0, critic_only_support=False):
        super().__init__()
        self.use_support_model, self.critic_only_support = use_support_model, critic_only_support
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(4, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)),
            nn.ReLU(),
        )
        self.prediction_network = nn.Sequential(
            layer_init(nn.Linear(512 + num_features, 512)),
            nn.ReLU()
        )
        self.actor = layer_init(nn.Linear(512, envs.single_action_space.n), std=0.01)
        self.critic = layer_init(nn.Linear(512, 1), std=1)

    def get_value(self, x, prediction=None):
        hidden = self.network(x / 255.0)
        if self.use_support_model:
            hidden = self.prediction_network(torch.cat([hidden, prediction], dim=1))
        return self.critic(hidden)

    def get_action_and_value(self, x, prediction=None, action=None):
        hidden = self.network(x / 255.0)
        support_hidden = self.prediction_network(torch.cat([hidden, prediction], dim=1)) if self.use_support_model else hidden
        actor_hidden = hidden if self.critic_only_support else support_hidden
        logits = self.actor(actor_hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(support_hidden)


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.use_support_model and args.use_support_system:
        raise ValueError("cannot use external support model and support system simultaneously.")
    if not args.use_support_system and (args.geometry_events or args.suprise_weight != 1.0 or args.seq_len != 16 or 
                                        args.selection_cutoff != 0.2 or args.target_rate != 0.3 or args.all_off_prob != 0.05 or args.use_balanced_horizons):
        raise ValueError("Support System args provided but Support System was not enabled.")
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name) for i in range(args.num_envs)],
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"
    
    if args.use_support_model:
        config = json.load(open(f"support_models/{support_model_name}_model_config.json"))
        support_model = PredictionTransformer(n_labels=config["n_labels"], n_actions=config["n_actions"], max_len=config["seq_len"], d_model=config["d_model"]).to(device)
        support_model.load_state_dict(torch.load(f"support_models/{support_model_name}.pt"))
        support_model.eval()
        context_buffer = ContextBuffer(model=support_model, num_envs=args.num_envs, T=config["seq_len"], device=device, feature_mask=feature_mask) 
        n_features = len(feature_mask)
    elif args.use_support_system:
        system = SupportSystem(envs, device, total_updates=args.num_iterations, seed=args.seed, selection_cutoff=args.selection_cutoff, seq_len=args.seq_len, novelty_exp=args.novelty_exponent, 
                               geometry_events=args.geometry_events, suprise_weight=args.suprise_weight, target_rate=args.target_rate, all_off_prob=args.all_off_prob, use_balanced_horizons=args.use_balanced_horizons)
        n_features = system.n_features
    else:
        n_features = 0
    
    agent = Agent(envs, args.use_support_model or args.use_support_system, n_features, args.critic_only_support).to(device)
    if args.use_support_system:
        system.set_encoder(agent.network)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    #saving args
    with open(f"runs/{run_name}/args.txt", "w") as f:
        f.write(f"datetime: {datetime.now()}" +"\n")
        f.write("command: "+ " ".join(sys.argv) + "\n\n")
        for k, v in dataclasses.asdict(args).items():
            f.write(f"{k}: {v}\n")
        f.write(f"collect data: {collect_data}\n")
        f.write(f"support model name: {support_model_name}\n")
        f.write(f"feature mask: {feature_mask}")
    
    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    if args.use_support_model or args.use_support_system:
        predictions = torch.zeros((args.num_steps, args.num_envs, n_features)).to(device)
    if collect_data:
        envs.reset(seed=args.seed)
        ocatari_instance = envs.envs[0].unwrapped
        num_objects = len(ocatari_instance.objects)
        dataset_collector = DatasetCollector(
            buffer_size=50000, 
            num_envs=args.num_envs, 
            obs_space=envs.single_observation_space, 
            action_space=envs.single_action_space, 
            num_objects=num_objects
        )
        
        dataset_collector.create_metadata(ocatari_instance, "extracted_data", args.exp_name)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    if args.use_support_model:
        next_prediction = context_buffer.step(next_obs)
    elif args.use_support_system:
        next_prediction = system.reset(next_obs, envs)
    else:
        next_prediction = None
    if args.use_support_model:
        last_action = torch.zeros((args.num_envs,) + envs.single_action_space.shape).to(device)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            if args.use_support_model or args.use_support_system:
                predictions[step] = next_prediction

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs, next_prediction)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob
            if args.use_support_model:
                last_action = action

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            if args.use_support_model:
                context_buffer.update(action, torch.as_tensor(next_done).to(device))
                next_prediction = context_buffer.step(torch.as_tensor(next_obs).to(device))
            elif args.use_support_system:
                next_prediction = system.step(next_obs, envs, action, reward, terminations, truncations)

            if collect_data:    
                objects = [e.unwrapped.objects for e in envs.envs]
                
                if dataset_collector.full:
                    print(f"Saving dataset for iteration {iteration}")
                    dataset_collector.save(folder_path="extracted_data", exp_name=args.exp_name)
                dataset_collector.add(
                    obs = obs[step].cpu().numpy(), 
                    action = actions[step].cpu().numpy(), 
                    reward = reward, 
                    terminated=terminations,
                    truncated=truncations,
                    objects_per_env = objects
                )

            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "final_info" in infos:
                for env_id, info in enumerate(infos["final_info"]): #for info in infos["final_info"]:
                    if info and "episode" in info:
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                        if args.use_support_system:
                            system.episode_ends(env_id, float(np.asarray(info["episode"]["r"]).squeeze()))

            # bootstrap value if not done
            with torch.no_grad():
                next_value = agent.get_value(next_obs, next_prediction).reshape(1, -1)
                advantages = torch.zeros_like(rewards).to(device)
                if args.use_support_system:
                    deltas = torch.zeros_like(rewards)
                lastgaelam = 0

                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        nextvalues = values[t + 1]
                    delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                    if args.use_support_system:
                        deltas[t] = delta
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values
        if args.use_support_system:
            system.store_suprise(deltas, rewards)

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        if args.use_support_model or args.use_support_system:
            b_predictions = predictions.reshape((-1,) + (n_features,)) if n_features != 0 else predictions

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                if args.use_support_model or args.use_support_system: 
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_predictions[mb_inds], b_actions.long()[mb_inds])  
                else:
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], None, b_actions.long()[mb_inds])  
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        if args.use_support_system:
            for name, value in system.update().items():
                writer.add_scalar(f"support/{name}", value, global_step)
        
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        first_layer = next(m for m in agent.prediction_network if isinstance(m, torch.nn.Linear))

        if global_step >= args.save_model_interval + last_save_global_step:
            print("save model, global step:", global_step)
            last_save_global_step = global_step
            torch.save(agent.state_dict(), f"runs/{run_name}/model.pt")
            if args.use_support_system:
                sample = torch.randperm(args.batch_size, device=device)[:256]
                sensitivity = system.measure_feature_sensitivity(
                    agent, b_obs[sample], b_predictions[sample], b_actions[sample].long())
                system.save(f"runs/{run_name}/support_system", global_step)
    torch.save(agent.state_dict(), f"runs/{run_name}/model.pt")
    envs.close()

    if collect_data:
        dataset_collector.save(folder_path="extracted_data", exp_name=args.exp_name)

    writer.close()
