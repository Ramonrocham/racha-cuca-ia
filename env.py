import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces


class SlidePuzzleEnv(gym.Env):
    """
    Ambiente unificado de Racha-Cuca (N x N) — 3 canais espaciais.
    Compatível tanto com Behavior Cloning (v1/v2) quanto com Value-RL (v4).
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        size: int = 3,
        max_steps: int | None = None,
        scramble_steps: int = 20,
        allow_stop: bool = False,
        render_mode: str | None = None,
        model_label: str = "Agente IA",
    ):
        super().__init__()
        self.size = size
        self.max_steps = max_steps if max_steps is not None else self._default_max_steps(size)
        self.scramble_steps = scramble_steps
        self.allow_stop = allow_stop
        self.render_mode = render_mode
        self.model_label = model_label

        self.action_space = spaces.Discrete(5 if allow_stop else 4)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3, size, size), dtype=np.float32
        )

        self.board = self._get_goal()
        self.empty_pos = (self.size - 1, self.size - 1)
        self.steps = 0
        self.prev_dist = 0
        self.visit_counts: dict[bytes, int] = {}
        self.stopped_by_agent = False

        # Pygame
        self.window = None
        self.clock = None
        self.font = None
        self.hud_font = None
        self.small_font = None
        self.action_probs: np.ndarray | None = None

    @staticmethod
    def _default_max_steps(size: int) -> int:
        defaults = {3: 60, 4: 160, 5: 400}
        return defaults.get(size, size * size * 16)

    def _get_goal(self) -> np.ndarray:
        goal = np.arange(1, self.size * self.size + 1, dtype=np.int32).reshape(self.size, self.size)
        goal[-1, -1] = 0
        return goal

    def _manhattan(self, board: np.ndarray) -> int:
        dist = 0
        for r in range(self.size):
            for c in range(self.size):
                val = board[r, c]
                if val != 0:
                    tr, tc = divmod(val - 1, self.size)
                    dist += abs(r - tr) + abs(c - tc)
        return int(dist)

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros((3, self.size, self.size), dtype=np.float32)
        max_val = max(1, self.size * self.size - 1)
        for r in range(self.size):
            for c in range(self.size):
                val = self.board[r, c]
                obs[0, r, c] = val / max_val
                if val != 0:
                    tr, tc = divmod(val - 1, self.size)
                    obs[1, r, c] = (r - tr) / self.size
                    obs[2, r, c] = (c - tc) / self.size
        return obs

    def get_valid_action_mask(self) -> np.ndarray:
        n_actions = 5 if self.allow_stop else 4
        return np.array([self._is_valid(a) for a in range(n_actions)], dtype=bool)

    def _is_valid(self, action: int) -> bool:
        if action == 4:
            return self.allow_stop
        r, c = self.empty_pos
        if action == 0 and r == 0:
            return False
        if action == 1 and r == self.size - 1:
            return False
        if action == 2 and c == 0:
            return False
        if action == 3 and c == self.size - 1:
            return False
        return True

    def _apply_move(self, action: int) -> None:
        r, c = self.empty_pos
        dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][action]
        nr, nc = r + dr, c + dc
        self.board[r, c], self.board[nr, nc] = self.board[nr, nc], self.board[r, c]
        self.empty_pos = (nr, nc)

    def _init_episode_state(self):
        self.steps = 0
        self.prev_dist = self._manhattan(self.board)
        self.visit_counts = {self.board.tobytes(): 1}
        self.stopped_by_agent = False
        self.action_probs = None

    def set_board(self, board: np.ndarray) -> np.ndarray:
        self.board = board.copy()
        self.size = board.shape[0]
        zeros = np.argwhere(self.board == 0)
        self.empty_pos = (int(zeros[0][0]), int(zeros[0][1]))
        self._init_episode_state()
        return self._get_obs()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "size" in options:
            self.size = options["size"]
            self.max_steps = self._default_max_steps(self.size)
        if options and "scramble_steps" in options:
            self.scramble_steps = options["scramble_steps"]

        self.board = self._get_goal()
        self.empty_pos = (self.size - 1, self.size - 1)

        last_move = -1
        opposites = {0: 1, 1: 0, 2: 3, 3: 2}
        for _ in range(self.scramble_steps):
            valid = [m for m in range(4) if m != opposites.get(last_move) and self._is_valid(m)]
            move = int(self.np_random.choice(valid))
            self._apply_move(move)
            last_move = move

        if self.scramble_steps > 0 and self._manhattan(self.board) == 0:
            valid = [m for m in range(4) if self._is_valid(m)]
            self._apply_move(int(self.np_random.choice(valid)))

        self._init_episode_state()

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), {"manhattan": self.prev_dist}

    def step(self, action: int):
        action = int(action)
        self.steps += 1

        if self.allow_stop and action == 4:
            self.stopped_by_agent = True
            solved = (self.prev_dist == 0)
            reward = 1.0 if solved else -1.0
            if self.render_mode == "human":
                self.render()
            return (
                self._get_obs(),
                reward,
                True,
                False,
                {"manhattan": self.prev_dist, "solved": solved, "stopped": True},
            )

        if not self._is_valid(action):
            reward = -1.0
        else:
            self._apply_move(action)
            self.prev_dist = self._manhattan(self.board)
            h = self.board.tobytes()
            self.visit_counts[h] = self.visit_counts.get(h, 0) + 1
            reward = -0.05

        solved = (self.prev_dist == 0)

        if not self.allow_stop:
            if solved:
                reward = 1.0
            terminated = solved
        else:
            terminated = False

        truncated = (self.steps >= self.max_steps) and not terminated

        if self.render_mode == "human":
            self.render()

        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            {"manhattan": self.prev_dist, "solved": solved, "stopped": False},
        )

    def generate_bc_episode(self, scramble_steps: int, inject_recovery_noise: bool = True):
        self.board = self._get_goal()
        self.empty_pos = (self.size - 1, self.size - 1)
        opposites = {0: 1, 1: 0, 2: 3, 3: 2}

        raw_moves = []
        last_move = -1

        for _ in range(scramble_steps):
            valid = [m for m in range(4) if m != opposites.get(last_move) and self._is_valid(m)]
            move = int(np.random.choice(valid))
            self._apply_move(move)
            raw_moves.append(move)
            last_move = move

        states, actions = [], []
        for move in reversed(raw_moves):
            optimal_action = opposites[move]
            if inject_recovery_noise and np.random.rand() < 0.15:
                wrong_moves = [m for m in range(4) if m != optimal_action and self._is_valid(m)]
                if wrong_moves:
                    err_move = int(np.random.choice(wrong_moves))
                    self._apply_move(err_move)
                    states.append(self._get_obs())
                    actions.append(opposites[err_move])
                    self._apply_move(opposites[err_move])

            states.append(self._get_obs())
            actions.append(optimal_action)
            self._apply_move(optimal_action)

        for _ in range(4):
            states.append(self._get_obs())
            actions.append(4)

        return states, actions

    def render(self, fps: int = 8):
        cell_size = max(64, min(96, 420 // self.size))
        margin = 6
        hud_height = 105
        width = self.size * cell_size
        height = width + hud_height

        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((width, height))
            pygame.display.set_caption(f"Racha-Cuca AI ({self.size}x{self.size})")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Consolas", int(cell_size * 0.38), bold=True)
            self.hud_font = pygame.font.SysFont("Consolas", 16, bold=True)
            self.small_font = pygame.font.SysFont("Consolas", 14)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        self.window.fill((20, 22, 28))

        for r in range(self.size):
            for c in range(self.size):
                val = self.board[r, c]
                rect = pygame.Rect(
                    c * cell_size + margin,
                    r * cell_size + margin,
                    cell_size - 2 * margin,
                    cell_size - 2 * margin,
                )
                if val == 0:
                    pygame.draw.rect(self.window, (34, 38, 46), rect, border_radius=10)
                    self._draw_action_overlay(rect)
                else:
                    tr, tc = divmod(val - 1, self.size)
                    in_place = (r == tr and c == tc)
                    color = (39, 174, 96) if in_place else (41, 128, 185)
                    pygame.draw.rect(self.window, color, rect, border_radius=10)
                    txt = self.font.render(str(val), True, (245, 246, 250))
                    self.window.blit(txt, txt.get_rect(center=rect.center))

        pygame.draw.line(self.window, (55, 60, 72), (10, width + 4), (width - 10, width + 4), 2)

        status = "RESOLVIDO!" if self.prev_dist == 0 else ("PAROU" if self.stopped_by_agent else "JOGANDO")
        status_color = (46, 204, 113) if self.prev_dist == 0 else (241, 196, 15)

        line1 = self.hud_font.render(f"{self.model_label} | {self.size}x{self.size}", True, (236, 240, 241))
        line2 = self.small_font.render(
            f"Lances: {self.steps}/{self.max_steps} | Manhattan: {self.prev_dist}", True, (189, 195, 199)
        )
        line3 = self.hud_font.render(f"Status: {status}", True, status_color)

        self.window.blit(line1, (14, width + 14))
        self.window.blit(line2, (14, width + 42))
        self.window.blit(line3, (14, width + 70))

        pygame.display.flip()
        self.clock.tick(fps)

    def _draw_action_overlay(self, empty_rect: pygame.Rect):
        if self.action_probs is None:
            return
        cx, cy = empty_rect.center
        offset = empty_rect.width // 3
        dirs = [(0, -offset), (0, offset), (-offset, 0), (offset, 0)]
        for i, (dx, dy) in enumerate(dirs):
            if i < len(self.action_probs):
                prob = float(self.action_probs[i])
                radius = max(3, int(12 * prob))
                color = (241, 196, 15) if prob == max(self.action_probs[:4]) else (127, 140, 141)
                pygame.draw.circle(self.window, color, (cx + dx, cy + dy), radius)

    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None