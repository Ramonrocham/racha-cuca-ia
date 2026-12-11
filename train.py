import argparse
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from env import SlidePuzzleEnv
from model import BehaviorCloningNet, SB3PuzzleExtractor


# =====================================================================
# 1. TREINAMENTO SUPERVISIONADO (BEHAVIOR CLONING)
# =====================================================================
def generate_dataset_for_size(size: int, num_episodes: int, max_scramble: int):
    env = SlidePuzzleEnv(size=size, allow_stop=True)
    all_states = []
    all_actions = []

    for _ in tqdm(range(num_episodes), desc=f"Gerando dados {size}x{size}"):
        k = int(np.random.randint(1, max_scramble + 1))
        states, actions = env.generate_bc_episode(scramble_steps=k)
        all_states.extend(states)
        all_actions.extend(actions)

    X = torch.tensor(np.array(all_states), dtype=torch.float32)
    y = torch.tensor(np.array(all_actions), dtype=torch.long)
    return TensorDataset(X, y)


def train_bc(epochs: int = 12, batch_size: int = 256, lr: float = 1e-3, save_path: str = "bc_model.pth"):
    print("\n" + "=" * 60)
    print("INICIANDO TREINAMENTO 1: BEHAVIOR CLONING (SUPERVISIONADO)")
    print("=" * 60)
    start_time = time.time()

    # Gera datasets mistos (3x3 e 4x4) para garantir generalização espacial
    ds_3x3 = generate_dataset_for_size(size=3, num_episodes=12000, max_scramble=30)
    ds_4x4 = generate_dataset_for_size(size=4, num_episodes=18000, max_scramble=50)

    loader_3x3 = DataLoader(ds_3x3, batch_size=batch_size, shuffle=True)
    loader_4x4 = DataLoader(ds_4x4, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BehaviorCloningNet(hidden_dim=64, num_blocks=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Peso extra leve na classe 4 ('Parar') pois ela aparece apenas 1x por episódio
    class_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        # Intercala batches de 3x3 e 4x4 na mesma época
        iter_3 = iter(loader_3x3)
        iter_4 = iter(loader_4x4)
        max_batches = max(len(loader_3x3), len(loader_4x4))

        for _ in range(max_batches):
            for it in (iter_3, iter_4):
                batch = next(it, None)
                if batch is None:
                    continue
                bx, by = batch[0].to(device), batch[1].to(device)

                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * bx.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == by).sum().item()
                total += bx.size(0)

        scheduler.step()
        acc = (correct / total) * 100.0
        avg_loss = total_loss / total
        print(f"Época {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Acurácia por lance: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), save_path)

    elapsed = time.time() - start_time
    print(f"\n[BC Concluído] Melhor acurácia: {best_acc:.2f}% | Tempo: {elapsed:.1f}s | Salvo em: {save_path}")


# =====================================================================
# 2. TREINAMENTO NÃO SUPERVISIONADO / RL (PPO COM CURRICULUM LEARNING)
# =====================================================================
class SaveCheckpointCallback(BaseCallback):
    """Salva o modelo periodicamente para você assistir no watch.py durante o treino."""
    def __init__(self, save_freq: int, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            self.model.save(self.save_path)
        return True


def make_env(size: int, min_scramble: int, max_scramble: int):
    def _init():
        class CurriculumPuzzleEnv(SlidePuzzleEnv):
            def reset(self, seed=None, options=None):
                k = int(np.random.randint(min_scramble, max_scramble + 1))
                return super().reset(seed=seed, options={"scramble_steps": k})

        return CurriculumPuzzleEnv(size=size, allow_stop=False)
    return _init


def train_ppo(total_steps_per_stage: int = 120_000, save_path: str = "ppo_model"):
    print("\n" + "=" * 60)
    print("INICIANDO TREINAMENTO 2: PPO (APRENDIZADO POR REFORÇO)")
    print("=" * 60)
    start_time = time.time()

    policy_kwargs = dict(
        features_extractor_class=SB3PuzzleExtractor,
        features_extractor_kwargs=dict(hidden_dim=64, num_blocks=4),
        net_arch=dict(pi=[128], vf=[128]),
    )

    # Estágios do Curriculum Learning:
    # (tamanho, min_embaralhamento, max_embaralhamento, passos_treino)
    curriculum = [
        (3, 1, 6, int(total_steps_per_stage * 0.6)),    # Fase 1: 3x3 básico (aprende a mecânica)
        (3, 4, 22, total_steps_per_stage),              # Fase 2: 3x3 completo
        (4, 2, 12, total_steps_per_stage),              # Fase 3: Transferência espacial para 4x4
        (4, 8, 35, int(total_steps_per_stage * 1.4)),   # Fase 4: 4x4 intermediário/avançado
    ]

    model = None
    callback = SaveCheckpointCallback(save_freq=5000, save_path=save_path)

    for idx, (size, min_k, max_k, steps) in enumerate(curriculum, start=1):
        print(f"\n--- Estágio {idx}/{len(curriculum)}: Tabuleiro {size}x{size} (Embaralhamento {min_k}..{max_k}) ---")
        vec_env = DummyVecEnv([make_env(size, min_k, max_k) for _ in range(8)])

        if model is None:
            model = PPO(
                "CnnPolicy",
                vec_env,
                policy_kwargs=policy_kwargs,
                learning_rate=3e-4,
                n_steps=512,
                batch_size=256,
                n_epochs=6,
                gamma=0.99,
                gae_lambda=0.95,
                ent_coef=0.02,
                verbose=1,
                device="cpu",
            )
        elif model.observation_space.shape == vec_env.observation_space.shape:
            # Mesmo tamanho (ex: Estágio 1 -> 2 no 3x3): troca direta
            model.set_env(vec_env)
        else:
            # Mudou de 3x3 para 4x4: cria novo wrapper PPO e copia os pesos agnósticos!
            old_weights = model.policy.state_dict()
            model = PPO(
                "CnnPolicy",
                vec_env,
                policy_kwargs=policy_kwargs,
                learning_rate=3e-4,
                n_steps=512,
                batch_size=256,
                n_epochs=6,
                gamma=0.99,
                gae_lambda=0.95,
                ent_coef=0.02,
                verbose=1,
                device="cpu",
            )
            model.policy.load_state_dict(old_weights)

    elapsed = time.time() - start_time
    print(f"\n[PPO Concluído] Tempo total: {elapsed:.1f}s | Modelo salvo em: {save_path}.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina Behavior Cloning e PPO no Racha-Cuca")
    parser.add_argument("--mode", choices=["bc", "ppo", "all"], default="all", help="Qual modelo treinar")
    parser.add_argument("--epochs", type=int, default=12, help="Épocas do Behavior Cloning")
    parser.add_argument("--ppo-steps", type=int, default=120000, help="Passos base por estágio do PPO")
    args = parser.parse_args()

    if args.mode in ("bc", "all"):
        train_bc(epochs=args.epochs)

    if args.mode in ("ppo", "all"):
        train_ppo(total_steps_per_stage=args.ppo_steps)