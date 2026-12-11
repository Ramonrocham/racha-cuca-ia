from collections import deque
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import SizeAgnosticBackbone


class PuzzleValueNet(nn.Module):
    """
    Rede de Valor V(s) para RL Não Supervisionado (estilo DeepCubeA).
    Estima o retorno esperado a partir de qualquer tabuleiro N x N.
    """
    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, num_blocks: int = 4):
        super().__init__()
        self.backbone = SizeAgnosticBackbone(
            in_channels=in_channels, hidden_dim=hidden_dim, num_blocks=num_blocks
        )
        self.value_head = nn.Sequential(
            nn.Linear(self.backbone.out_features, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.value_head(feats).squeeze(-1)


class SelfTaughtRLAgent:
    """
    Agente RL com 1-Step Lookahead e Memória Tabu Anti-Loop.
    Simula os movimentos válidos, avalia V(s') via rede neural e escolhe a melhor transição.
    """
    def __init__(self, model_path: str | None = None, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = PuzzleValueNet(in_channels=3, hidden_dim=64, num_blocks=4).to(self.device)
        if model_path:
            self.net.load_state_dict(torch.load(model_path, map_location=self.device))
            self.net.eval()

    @staticmethod
    def _board_to_obs(board: np.ndarray) -> np.ndarray:
        size = board.shape[0]
        obs = np.zeros((3, size, size), dtype=np.float32)
        max_val = max(1, size * size - 1)
        for r in range(size):
            for c in range(size):
                val = board[r, c]
                obs[0, r, c] = val / max_val
                if val != 0:
                    tr, tc = divmod(val - 1, size)
                    obs[1, r, c] = (r - tr) / size
                    obs[2, r, c] = (c - tc) / size
        return obs

    @staticmethod
    def _simulate_children(board: np.ndarray):
        """Gera todos os (ação, próximo_tabuleiro, resolvido) válidos a partir de board."""
        size = board.shape[0]
        zeros = np.argwhere(board == 0)
        r, c = int(zeros[0][0]), int(zeros[0][1])

        goal = np.arange(1, size * size + 1, dtype=np.int32).reshape(size, size)
        goal[-1, -1] = 0

        children = []
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for action, (dr, dc) in enumerate(dirs):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                nxt = board.copy()
                nxt[r, c], nxt[nr, nc] = nxt[nr, nc], nxt[r, c]
                is_solved = bool(np.array_equal(nxt, goal))
                children.append((action, nxt, is_solved))
        return children

    @torch.no_grad()
    def select_action(
        self,
        board: np.ndarray,
        visit_counts: dict[bytes, int] | None = None,
        epsilon: float = 0.0,
    ):
        """
        Avalia os movimentos válidos olhando 1 passo à frente.
        Retorna (ação_escolhida, probs_para_visualizacao_pygame).
        """
        self.net.eval()
        children = self._simulate_children(board)

        # Se algum movimento resolve o tabuleiro imediatamente, vence na hora!
        for action, _, is_solved in children:
            if is_solved:
                probs = np.zeros(4, dtype=np.float32)
                probs[action] = 1.0
                return action, probs

        # Exploração aleatória durante o treino (evitando desfazer último estado se possível)
        if epsilon > 0.0 and random.random() < epsilon:
            chosen = random.choice(children)[0]
            probs = np.ones(4, dtype=np.float32) * 0.25
            return chosen, probs

        # Avalia V(s') de todos os tabuleiros filhos em um único batch
        obs_batch = np.stack([self._board_to_obs(nxt) for _, nxt, _ in children])
        tensor_batch = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        values = self.net(tensor_batch).cpu().numpy()

        # Aplica penalidade tabu se o estado filho já foi visitado neste episódio (mata o vai-e-vem!)
        adjusted_scores = []
        for idx, (action, nxt, _) in enumerate(children):
            score = float(values[idx])
            if visit_counts is not None:
                v_cnt = visit_counts.get(nxt.tobytes(), 0)
                if v_cnt > 0:
                    score -= 0.35 * v_cnt
            adjusted_scores.append((action, score))

        # Escolhe a ação de maior valor ajustado
        best_action = max(adjusted_scores, key=lambda item: item[1])[0]

        # Calcula softmax dos scores para desenhar as bolinhas no Pygame
        raw_scores = np.full(4, -1e9, dtype=np.float32)
        for a, sc in adjusted_scores:
            raw_scores[a] = sc
        exp_s = np.exp(raw_scores - np.max(raw_scores))
        probs = exp_s / np.sum(exp_s)

        return best_action, probs