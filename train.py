import torch
from torch import optim

from agent import AgentPosition
from brain import SurvivalLSTM
from worlds.vanilla import VanillaWorld
from worlds.gym_world import GymWorld


def train_gym_agent():
    env_name = "CartPole-v1"
    world = GymWorld(env_name)
    input_size = world.observation_space.shape[0]
    output_size = world.action_space.n
    model = SurvivalLSTM(input_size=input_size, output_size=output_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 1000
    max_step = 500

    for i in range(num_epochs):
        obs, info = world.reset()
        model.reset_hidden_state()
        total_reward = 0
        for n in range(max_step):
            obs_tensor = torch.tensor(obs, dtype=torch.float).unsqueeze(0).unsqueeze(0)
            out = model(obs_tensor)
            action = torch.argmax(out, dim=-1).item()
            log_prob = torch.log(out[:, action])

            obs, reward, terminated, truncated, info = world.step(action)
            total_reward += reward

            loss = -log_prob * reward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if terminated or truncated:
                print(f"Epoch {i}: total reward = {total_reward}")
                break

    world.close()
    return world, model


def train_vanilla_agent():

    model = SurvivalLSTM()
    world = VanillaWorld()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 1000

    prev_positions = []
    max_step = 30
    # Forcing model not to repeat the recent #memory_length steps of movements
    # Larger memory_length might force the agent to draw more complex patterns,
    # while it might need longer max_step and more num_epochs to train
    memory_length = 3

    def compute_reward(position: AgentPosition):
        reward = 1.0
        if world.agent_is_dead():
            reward = -10.0
        if position in prev_positions:
            reward = -2.0
        return reward

    def train_step():
        model.reset_hidden_state()
        for n in range(max_step):
            pos = agent.pos.to_tensor()  # current position is maintained by agent.pos
            pos_copy = agent.pos.copy()
            prev_positions.append(pos_copy)  # recording visited position within #memory_length steps
            out = model(pos)  # a softmax output of the probability distribution of the 4 possible actions

            action = torch.argmax(out, dim=-1).item()
            log_prob = torch.log(out[:, action])  # compute the log probability of the chosen action
            world.step(action)

            new_pos = agent.pos
            reward = compute_reward(new_pos)
            loss = -log_prob * reward  # policy gradient update for reinforcement learning

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if len(prev_positions) > memory_length:
                prev_positions.pop(0)

            if world.agent_is_dead():
                print(f"Max step: {n}")
                break

    # training
    for i in range(num_epochs):
        print(f"Epoch num: {i}")
        # need to reset agent position every single epoch
        world.spawn_agent(model)
        agent = world.agent
        train_step()

    return world, model


if __name__ == "__main__":
    train_gym_agent()

