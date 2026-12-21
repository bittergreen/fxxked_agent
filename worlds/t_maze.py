import pygame
import random
import torch

from worlds.abstract_world import AbstractWorld
from agent import VanillaAgent, AgentPosition

# Constants
SCREEN_WIDTH = 400
SCREEN_HEIGHT = 400
BACKGROUND_COLOR = (255, 255, 255)
MAZE_COLOR = (0, 0, 0)
AGENT_COLOR = (255, 0, 0)
WALL_WIDTH = 100

# T-maze dimensions
MAZE_WIDTH = 350
MAZE_HEIGHT = 350
MAZE_START_X = (SCREEN_WIDTH - MAZE_WIDTH) // 2
MAZE_START_Y = (SCREEN_HEIGHT - MAZE_HEIGHT) // 2


class TMazeWorld(AbstractWorld):
    def __init__(self):
        super().__init__()
        self.width = SCREEN_WIDTH
        self.height = SCREEN_HEIGHT
        self.walls = self._create_walls()

    def _create_walls(self):
        # Define the walls of the T-maze
        walls = [
            # Vertical path
            pygame.Rect(MAZE_START_X + MAZE_WIDTH // 2 - WALL_WIDTH // 2, MAZE_START_Y, WALL_WIDTH, MAZE_HEIGHT),
            # Horizontal path (top)
            pygame.Rect(MAZE_START_X, MAZE_START_Y, MAZE_WIDTH, WALL_WIDTH),
        ]
        return walls

    def spawn_agent(self, brain):
        # Spawn the agent at the bottom of the vertical path
        self.agent = VanillaAgent(brain=brain)
        init_x = MAZE_START_X + MAZE_WIDTH // 2 - self.agent.size // 2
        init_y = MAZE_START_Y + MAZE_HEIGHT - self.agent.size
        self.agent.set_position(AgentPosition(init_x, init_y))

    def agent_is_dead(self):
        """Check if the agent has hit a wall or gone out of bounds."""
        # Check if the agent is out of bounds of the maze
        if not pygame.Rect(MAZE_START_X, MAZE_START_Y, MAZE_WIDTH, MAZE_HEIGHT).contains(self.agent.to_rectangle()):
            return True  # Out of bounds

        # Check if the agent has collided with any of the walls
        for wall in self.walls:
            if self.agent.to_rectangle().colliderect(wall):
                return True  # Hit a wall

        return False  # Agent is fine

    def step(self, action):
        self.agent.move(action)

    def draw(self, screen):
        """Draw the maze and the agent."""
        screen.fill(BACKGROUND_COLOR)

        # Draw the T-maze walls
        for wall in self.walls:
            pygame.draw.rect(screen, MAZE_COLOR, wall)

        # Draw the agent
        if self.agent:
            pygame.draw.rect(screen, AGENT_COLOR, self.agent.to_rectangle())

        pygame.display.flip()


def simulate(brain):
    pygame.init()

    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("T-Maze World")

    world = TMazeWorld()
    steps = 0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                print("Simulation ended by user!")
                running = False

        screen.fill(BACKGROUND_COLOR)

        # Draw walls
        for wall in world.walls:
            pygame.draw.rect(screen, MAZE_COLOR, wall)
        #
        # # Get agent's action
        # info = agent.pos.to_tensor()
        # out = brain(info)
        # action = torch.argmax(out, dim=-1)
        #
        # world.step(action)

        # Draw agent
        pygame.draw.rect(screen, AGENT_COLOR, pygame.Rect(
            agent.pos.x, agent.pos.y, agent.size, agent.size))

        pygame.display.flip()

        pygame.time.Clock().tick(10)

        steps += 1

    print(f"Survived {steps} steps!")

    pygame.quit()


if __name__ == '__main__':
    brain = VanillaAgent()
    simulate(brain)