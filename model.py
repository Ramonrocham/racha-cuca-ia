import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym


class ResBlock(nn.Module):
    """Bloco residual 3x3 com padding=1 que preserva qualquer dimensão H x W."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.silu(out + residual)


class SizeAgnosticBackbone(nn.Module):
    """
    Espinha dorsal neural agnóstica ao tamanho do tabuleiro (3x3, 4x4, 5x5...).
    Combina:
      1. Visão global via AdaptiveAvgPool + AdaptiveMaxPool
      2. Atenção espacial focada na vizinhança imediata do espaço vazio (0)
    """
    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, num_blocks: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden_dim) for _ in range(num_blocks)])

        # Saída concatenada:
        # AvgPool (hidden_dim) + MaxPool (hidden_dim) + Centro Vazio (hidden_dim)
        self.out_features = hidden_dim * 3

    def _extract_empty_cell_features(self, x_raw: torch.Tensor, feat_map: torch.Tensor) -> torch.Tensor:
        """
        Extrai o vetor de características exatamente na posição do espaço vazio (0)
        para cada item do batch, funcionando em qualquer altura/largura.
        """
        batch_size, _, h, w = feat_map.shape
        # No canal 0 de x_raw, o espaço vazio tem valor 0.0 (menor valor da matriz)
        flat_board = x_raw[:, 0].view(batch_size, -1)
        empty_idx = torch.argmin(flat_board, dim=1)  # (B,)

        flat_feats = feat_map.view(batch_size, self.hidden_dim, -1)  # (B, C, H*W)
        idx_expanded = empty_idx.view(batch_size, 1, 1).expand(-1, self.hidden_dim, 1)
        empty_feat = torch.gather(flat_feats, dim=2, index=idx_expanded).squeeze(-1)  # (B, C)
        return empty_feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.blocks(self.stem(x))  # (B, C, H, W)

        global_avg = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)  # (B, C)
        global_max = F.adaptive_max_pool2d(feat_map, 1).flatten(1)  # (B, C)
        empty_local = self._extract_empty_cell_features(x, feat_map)  # (B, C)

        return torch.cat([global_avg, global_max, empty_local], dim=1)  # (B, 3*C)


class BehaviorCloningNet(nn.Module):
    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, num_blocks: int = 4):
        super().__init__()
        self.backbone = SizeAgnosticBackbone(in_channels=in_channels, hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.out_features, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

    @torch.no_grad()
    def predict_action(
        self,
        obs_np,
        deterministic: bool = True,
        valid_mask=None,
        stop_threshold: float = 0.45,
    ):
        """Helper v2 para inferência com máscara de bordas e limiar de confiança para Parar."""
        self.eval()
        device = next(self.parameters()).device
        tensor_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        logits = self.forward(tensor_obs).squeeze(0)

        if valid_mask is not None:
            mask_t = torch.as_tensor(valid_mask, dtype=torch.bool, device=device)
            logits = logits.masked_fill(~mask_t, -1e9)

        probs = torch.softmax(logits, dim=-1).cpu().numpy()

        if deterministic:
            # Se a ação 'Parar' (índice 4) for a maior, exige atingir o limiar mínimo
            best_action = int(probs.argmax())
            if best_action == 4 and probs[4] < stop_threshold:
                best_action = int(probs[:4].argmax())
            action = best_action
        else:
            action = int(torch.multinomial(torch.tensor(probs), 1).item())

        return action, probs


class SB3PuzzleExtractor(BaseFeaturesExtractor):
    """
    Modelo 2 (PPO / RL):
    Injeta exatamente o mesmo SizeAgnosticBackbone dentro da política Actor-Critic
    do Stable-Baselines3.
    """
    def __init__(self, observation_space: gym.Space, hidden_dim: int = 64, num_blocks: int = 4):
        super().__init__(observation_space, features_dim=hidden_dim * 3)
        self.backbone = SizeAgnosticBackbone(
            in_channels=observation_space.shape[0],
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.backbone(observations)