"""Train a PPO agent on Gymnasium's Taxi-v3 environment.

Run ``python playground/learning_ppo.py`` to train and watch five episodes.
Use ``--no-render`` for headless training and evaluation.
"""

import argparse
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """PPO policy and value functions for Taxi's categorical observation."""

    def __init__(self, observation_count: int, action_count: int, decode_state):
        super().__init__()
        # Taxi's integer observation is a packed tuple. Factor it into the taxi
        # location (25), passenger location (5), and destination (4) so the
        # network can share what it learns across related states.
        state_features = []
        action_masks = []
        stops = ((0, 0), (0, 4), (4, 0), (4, 3))
        for state_id in range(observation_count):
            row, column, passenger, destination = decode_state(state_id)
            feature = np.zeros(34, dtype=np.float32)
            feature[row * 5 + column] = 1.0
            feature[25 + passenger] = 1.0
            feature[30 + destination] = 1.0
            state_features.append(feature)
            mask = np.ones(action_count, dtype=np.bool_)
            taxi_position = (row, column)
            mask[4] = passenger != 4 and taxi_position == stops[passenger]
            mask[5] = passenger == 4 and taxi_position == stops[destination]
            action_masks.append(mask)
        self.register_buffer("state_features", torch.tensor(np.asarray(state_features)))
        self.register_buffer("action_masks", torch.tensor(np.asarray(action_masks)))
        self.actor = nn.Sequential(
            nn.Linear(34, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, action_count),
        )
        self.critic = nn.Sequential(
            nn.Linear(34, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.apply(self._init_layer)
        # Keep initial policy close to uniform so useful actions are explored.
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    @staticmethod
    def _init_layer(layer):
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)

    def forward(self, observation: torch.Tensor):
        encoded = self.state_features[observation.long()]
        logits = self.actor(encoded)
        mask = self.action_masks[observation.long()]
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        return logits, self.critic(encoded).squeeze(-1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--episodes", type=int, default=5,
                        help="number of episodes to show after training")
    parser.add_argument("--no-render", action="store_true",
                        help="train and evaluate without opening a game window")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def evaluate(model, episodes=20, seed=10_000):
    env = gym.make("Taxi-v3")
    returns, successes = [], 0
    model.eval()
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total_reward = 0
        while True:
            with torch.no_grad():
                logits, _ = model(torch.tensor([obs]))
                action = logits.argmax(dim=-1).item()
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                returns.append(total_reward)
                successes += int(terminated)
                break
    env.close()
    model.train()
    return float(np.mean(returns)), successes / episodes


def taxi_potential(decode_state, state_id):
    """Negative Manhattan estimate of the remaining pickup/delivery distance."""
    row, column, passenger, destination = decode_state(state_id)
    taxi = (row, column)
    stops = ((0, 0), (0, 4), (4, 0), (4, 3))

    def distance(first, second):
        return abs(first[0] - second[0]) + abs(first[1] - second[1])

    if passenger == 4:  # passenger is already in the taxi
        remaining = distance(taxi, stops[destination])
    else:
        remaining = distance(taxi, stops[passenger]) + distance(
            stops[passenger], stops[destination]
        )
    return -float(remaining)


def train(args):
    # Tiny MLP minibatches are faster and more reproducible with one CPU thread.
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env = gym.make("Taxi-v3")
    env.action_space.seed(args.seed)
    decode_state = env.unwrapped.decode
    potentials = np.asarray(
        [taxi_potential(decode_state, state_id) for state_id in range(env.observation_space.n)],
        dtype=np.float32,
    )

    model = ActorCritic(
        env.observation_space.n, env.action_space.n, decode_state
    )
    optimizer = optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)
    gamma, gae_lambda = 0.99, 0.95
    clip_coef, value_coef, entropy_coef = 0.2, 0.5, 0.02
    max_grad_norm = 0.5

    rollout_steps = args.rollout_steps
    update_count = max(1, int(np.ceil(args.total_timesteps / rollout_steps)))
    obs, _ = env.reset(seed=args.seed)
    recent_returns = deque(maxlen=100)
    episode_return = 0.0

    for update in range(update_count):
        fraction_remaining = 1.0 - update / update_count
        for group in optimizer.param_groups:
            group["lr"] = fraction_remaining * 2.5e-4

        observations = torch.zeros(rollout_steps, dtype=torch.long)
        actions = torch.zeros(rollout_steps, dtype=torch.long)
        old_log_probs = torch.zeros(rollout_steps)
        rewards = torch.zeros(rollout_steps)
        terminateds = torch.zeros(rollout_steps)
        episode_dones = torch.zeros(rollout_steps)
        values = torch.zeros(rollout_steps)
        next_values = torch.zeros(rollout_steps)

        for step in range(rollout_steps):
            observations[step] = obs
            with torch.no_grad():
                logits, value = model(torch.tensor([obs]))
                distribution = Categorical(logits=logits)
                action = distribution.sample()
            actions[step] = action.item()
            old_log_probs[step] = distribution.log_prob(action).item()
            values[step] = value.item()

            next_obs, reward, terminated, truncated, _ = env.step(action.item())
            # Potential-based shaping gives feedback for moving toward the
            # pickup/destination while preserving Taxi's optimal policy.
            next_potential = 0.0 if terminated else potentials[next_obs]
            shaped_reward = float(reward + gamma * next_potential - potentials[obs])
            rewards[step] = shaped_reward
            episode_return += reward
            is_done = terminated or truncated
            terminateds[step] = float(terminated)
            episode_dones[step] = float(is_done)
            with torch.no_grad():
                _, next_value = model(torch.tensor([next_obs]))
                next_values[step] = next_value.item()

            if is_done:
                recent_returns.append(episode_return)
                episode_return = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs

        # Bootstrap at time-limit truncations, while ending GAE across every reset.
        advantages = torch.zeros_like(rewards)
        gae = 0.0
        for step in reversed(range(rollout_steps)):
            bootstrap_mask = 1.0 - terminateds[step]
            continuation_mask = 1.0 - episode_dones[step]
            delta = rewards[step] + gamma * next_values[step] * bootstrap_mask - values[step]
            gae = delta + gamma * gae_lambda * continuation_mask * gae
            advantages[step] = gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        batch_indices = np.arange(rollout_steps)
        for _ in range(args.update_epochs):
            np.random.shuffle(batch_indices)
            for start in range(0, rollout_steps, args.minibatch_size):
                indices = batch_indices[start:start + args.minibatch_size]
                idx = torch.as_tensor(indices, dtype=torch.long)
                logits, new_values = model(observations[idx])
                distribution = Categorical(logits=logits)
                new_log_probs = distribution.log_prob(actions[idx])
                entropy = distribution.entropy().mean()
                ratio = (new_log_probs - old_log_probs[idx]).exp()

                unclipped = -advantages[idx] * ratio
                clipped = -advantages[idx] * torch.clamp(
                    ratio, 1.0 - clip_coef, 1.0 + clip_coef
                )
                policy_loss = torch.maximum(unclipped, clipped).mean()
                value_loss = 0.5 * (new_values - returns[idx]).pow(2).mean()
                loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        if update == 0 or (update + 1) % 10 == 0 or update + 1 == update_count:
            recent = float(np.mean(recent_returns)) if recent_returns else float("nan")
            eval_return, eval_success = evaluate(model, episodes=20, seed=20_000 + update * 20)
            print(
                f"update {update + 1}/{update_count} | steps={(update + 1) * rollout_steps} "
                f"| train_return_100={recent:.1f} | eval_return={eval_return:.1f} "
                f"| eval_success={eval_success:.0%}"
            )

    env.close()
    return model


def play(model, episodes: int, render: bool):
    env = gym.make("Taxi-v3", render_mode="human" if render else None)
    model.eval()
    for episode in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        for step in range(1, 201):
            with torch.no_grad():
                logits, _ = model(torch.tensor([obs]))
                action = logits.argmax(dim=-1).item()
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                print(f"episode {episode + 1}: reward={total_reward}, steps={step}")
                break
    env.close()


def main():
    args = parse_args()
    model_path = Path(__file__).with_name("taxi_ppo.pt")
    env = gym.make("Taxi-v3")
    model = ActorCritic(
        env.observation_space.n, env.action_space.n, env.unwrapped.decode
    )
    env.close()

    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        print(f"loaded policy from {model_path}")
    else:
        model = train(args)
        torch.save(model.state_dict(), model_path)
        print(f"saved policy to {model_path}")

    play(model, args.episodes, render=not args.no_render)


if __name__ == "__main__":
    main()
