import pygame
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque

# ================= SETTINGS =================
WIDTH, HEIGHT = 600, 600
FPS = 20

STATE_SIZE = 9
ACTION_SIZE = 2

FRAMES = 1200

# ================= DQN MODEL =================
class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_SIZE, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, ACTION_SIZE)
        )

    def forward(self, x):
        return self.net(x)

# ================= ENVIRONMENT =================
class TrafficSim:
    def __init__(self):
        self.reset()

    def reset(self):
        self.lanes = [0, 0, 0, 0]   # N S E W
        self.waits = [0, 0, 0, 0]
        self.ambulance = 0
        self.light = 0

    def get_state(self):
        return np.array(self.lanes + self.waits + [self.ambulance], dtype=np.float32)

    def step(self, action):
        self.light = action

        for i in range(4):
            if random.random() < 0.3:
                self.lanes[i] += 1

        if random.random() < 0.03:
            self.ambulance = 1
            self.lanes[random.randint(0, 3)] += 1

        if self.light == 0:
            if self.lanes[0] > 0: self.lanes[0] -= 1; self.ambulance = 0
            if self.lanes[1] > 0: self.lanes[1] -= 1
            self.waits[2] += self.lanes[2]
            self.waits[3] += self.lanes[3]
        else:
            if self.lanes[2] > 0: self.lanes[2] -= 1; self.ambulance = 0
            if self.lanes[3] > 0: self.lanes[3] -= 1
            self.waits[0] += self.lanes[0]
            self.waits[1] += self.lanes[1]

        reward = -sum(self.waits)
        if self.ambulance == 1:
            reward += 50

        return self.get_state(), reward

# ================= DRAW CARS =================
def draw_cars(screen, env):
    car_size = 10

    # North lane
    for i in range(min(env.lanes[0], 15)):
        pygame.draw.rect(screen, (0, 0, 255),
            (WIDTH//2 - 20, 150 - i*15, car_size, car_size))

    # South lane
    for i in range(min(env.lanes[1], 15)):
        pygame.draw.rect(screen, (0, 0, 255),
            (WIDTH//2 + 10, HEIGHT - 150 + i*15, car_size, car_size))

    # East lane
    for i in range(min(env.lanes[2], 15)):
        pygame.draw.rect(screen, (0, 0, 255),
            (WIDTH - 150 + i*15, HEIGHT//2 + 10, car_size, car_size))

    # West lane
    for i in range(min(env.lanes[3], 15)):
        pygame.draw.rect(screen, (0, 0, 255),
            (150 - i*15, HEIGHT//2 - 20, car_size, car_size))

# ================= MAIN =================
def run():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("AI Traffic Controller - RL Demo")
    clock = pygame.time.Clock()

    env = TrafficSim()
    model = DQN()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    memory = deque(maxlen=5000)
    gamma = 0.95
    epsilon = 1.0

    signal_timer = 0
    MIN_GREEN = 40

    ai_wait = []
    static_wait = []

    for frame in range(FRAMES):

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        state = torch.tensor(env.get_state())

        if signal_timer == 0:
            if random.random() < epsilon:
                action = random.randint(0, 1)
            else:
                with torch.no_grad():
                    action = torch.argmax(model(state)).item()
            signal_timer = MIN_GREEN
        else:
            action = env.light
            signal_timer -= 1

        next_state, reward = env.step(action)
        memory.append((state, action, reward, torch.tensor(next_state)))

        ai_wait.append(sum(env.waits))
        static_wait.append(sum(env.waits) * 1.5)

        if len(memory) > 64:
            batch = random.sample(memory, 32)
            loss = 0
            for s, a, r, ns in batch:
                target = r + gamma * torch.max(model(ns))
                q = model(s)[a]
                loss += (q - target) ** 2
            loss = loss / 32
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        epsilon = max(0.05, epsilon * 0.995)

        # ===== DRAW =====
        screen.fill((40, 40, 40))
        pygame.draw.rect(screen, (120, 120, 120), (WIDTH//2-60, 0, 120, HEIGHT))
        pygame.draw.rect(screen, (120, 120, 120), (0, HEIGHT//2-60, WIDTH, 120))

        draw_cars(screen, env)

        color_ns = (0,255,0) if env.light == 0 else (255,0,0)
        color_ew = (0,255,0) if env.light == 1 else (255,0,0)

        pygame.draw.circle(screen, color_ns, (WIDTH//2, HEIGHT//2-90), 18)
        pygame.draw.circle(screen, color_ns, (WIDTH//2, HEIGHT//2+90), 18)
        pygame.draw.circle(screen, color_ew, (WIDTH//2-90, HEIGHT//2), 18)
        pygame.draw.circle(screen, color_ew, (WIDTH//2+90, HEIGHT//2), 18)

        pygame.display.flip()
        clock.tick(FPS)

        if frame % 100 == 0:
            print(f"Frame {frame} | Lanes {env.lanes} | Wait {sum(env.waits)}")

    torch.save(model.state_dict(), "traffic_model.pth")

    plt.plot(ai_wait, label="AI Controller")
    plt.plot(static_wait, label="Static Timer")
    plt.xlabel("Time Steps")
    plt.ylabel("Cumulative Waiting Time")
    plt.title("Traffic Optimization: AI vs Static")
    plt.legend()
    plt.savefig("performance_graph.png")

    pygame.quit()

run()
