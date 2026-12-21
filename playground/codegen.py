import numpy as np
import torch


class T_Maze:
    def __init__(self, size=(5, 4)):
        self.size = size
        self.grid = np.ones(size)
        self.start_position = (3, 0)  # Starting at the base of the T
        self.goal_position = (1, 3)  # Goal position
        self.agent_position = self.start_position
        self.done = False

        # Define the maze structure
        self.grid[1, 1:3] = 0  # The stem of the T (open)
        self.grid[2:4, 2] = 0  # The top bar of the T (open)

    def reset(self):
        self.agent_position = self.start_position
        self.done = False
        return self.agent_position

    def step(self, action):
        """
        Action: 0 = up, 1 = right, 2 = down, 3 = left
        """
        if self.done:
            return self.agent_position, 0, self.done

        x, y = self.agent_position
        if action == 0 and x > 0 and self.grid[x - 1, y] == 0:  # move up
            x -= 1
        elif action == 1 and y < self.size[1] - 1 and self.grid[x, y + 1] == 0:  # move right
            y += 1
        elif action == 2 and x < self.size[0] - 1 and self.grid[x + 1, y] == 0:  # move down
            x += 1
        elif action == 3 and y > 0 and self.grid[x, y - 1] == 0:  # move left
            y -= 1

        self.agent_position = (x, y)

        # Check if the agent reaches the goal
        reward = 1 if self.agent_position == self.goal_position else 0
        if self.agent_position == self.goal_position:
            self.done = True

        return self.agent_position, reward, self.done

    def render(self):
        # A simple way to visualize the T-maze grid
        display = np.copy(self.grid)
        x, y = self.agent_position
        display[x, y] = 2  # Mark the agent's position
        print(display)


import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np


class QNetwork(nn.Module):
    def __init__(self, input_size, output_size):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class QLearningAgent:
    def __init__(self, env, model, lr=0.001, gamma=0.9, epsilon=0.1):
        self.env = env
        self.model = model
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def select_action(self, state):
        # epsilon-greedy policy
        if random.random() < self.epsilon:
            return random.choice([0, 1, 2, 3])  # Random action
        else:
            state = torch.tensor(state, dtype=torch.float32)
            q_values = self.model(state)
            return torch.argmax(q_values).item()  # Greedy action

    def update(self, state, action, reward, next_state, done):
        state = torch.tensor(state, dtype=torch.float32)
        next_state = torch.tensor(next_state, dtype=torch.float32)

        # Q-value update
        q_values = self.model(state)
        next_q_values = self.model(next_state)
        target = reward + (1 - done) * self.gamma * torch.max(next_q_values)

        q_value = q_values[action]
        loss = self.criterion(q_value, target)

        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def train(self, episodes=1000):
        for episode in range(episodes):
            state = self.env.reset()
            done = False
            total_reward = 0

            while not done:
                action = self.select_action(state)
                next_state, reward, done = self.env.step(action)
                total_reward += reward
                self.update(state, action, reward, next_state, done)
                state = next_state

            if episode % 100 == 0:
                print(f"Episode {episode}, Total reward: {total_reward}")


if __name__ == '__main__':
    # Initialize environment and agent
    env = T_Maze()
    model = QNetwork(input_size=2, output_size=4)  # The state is 2D (x, y), 4 possible actions
    agent = QLearningAgent(env, model)

    # Train the agent
    agent.train()

    # Example of rendering the environment during training
    state = env.reset()
    done = False
    while not done:
        env.render()
        action = agent.select_action(state)
        state, reward, done = env.step(action)
