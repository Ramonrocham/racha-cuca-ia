import argparse
import random
import time
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from env import SlidePuzzleEnv
from model import BehaviorCloningNet
from rl_agent import SelfTaughtRLAgent, PuzzleValueNet


# =====================================================================
# 1. TREINAMENTO SUPERVISIONADO V2 (BEHAVIOR CLONING + DAGGER-LITE)
# =====================================================================
def generate_dataset_for_size(size: int, num_episodes: int, max_scramble: int):
    env = SlidePuzzleEnv(size=size, allow_stop=True)
    all_states = []
    all_actions = []

    for _ in tqdm(range(num_episodes), desc=f"Gerando dados v2 ({size}x{size})"):
        k = int(np.random.randint(1, max_scramble + 1))
        states, actions = env.generate_bc_episode(scramble_steps=k, inject_recovery_noise=True)
        all_states.extend(states)
        all_actions.extend(actions)

    X = torch.tensor(np.array(all_states), dtype=torch.float32)
    y = torch.tensor(np.array(all_actions), dtype=torch.long)
    return TensorDataset(X, y)


def train_bc(epochs: int = 14, batch_size: int = 256, lr: float = 1e-3, save_path: str = "bc_model_v2.pth"):
    print("\n" + "=" * 65)
    print("INICIANDO TREINAMENTO V2: BEHAVIOR CLONING (DAGGER-LITE + STOP 4X)")
    print("=" * 65)
    start_time = time.time()

    ds_3x3 = generate_dataset_for_size(size=3, num_episodes=14000, max_scramble=30)
    ds_4x4 = generate_dataset_for_size(size=4, num_episodes=20000, max_scramble=50)

    loader_3x3 = DataLoader(ds_3x3, batch_size=batch_size, shuffle=True)
    loader_4x4 = DataLoader(ds_4x4, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BehaviorCloningNet(hidden_dim=64, num_blocks=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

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
    print(f"\n[BC v2 Concluído] Melhor acurácia: {best_acc:.2f}% | Tempo: {elapsed:.1f}s | Salvo em: {save_path}")


# =====================================================================
# 2. TREINAMENTO NÃO SUPERVISIONADO V2 (BELLMAN VALUE-NET + LOOKAHEAD)
# =====================================================================
def train_rl(num_episodes: int = 4000, save_path: str = "rl_value_v2.pth"):
    print("\n" + "=" * 65)
    print("INICIANDO TREINAMENTO RL V2: BELLMAN VALUE-NET + 1-STEP LOOKAHEAD")
    print("=" * 65)
    start_time = time.time()

    agent = SelfTaughtRLAgent()
    target_net = PuzzleValueNet(in_channels=3, hidden_dim=64, num_blocks=4).to(agent.device)
    target_net.load_state_dict(agent.net.state_dict())
    target_net.eval()

    optimizer = torch.optim.AdamW(agent.net.parameters(), lr=5e-4, weight_decay=1e-4)

    # Buffers separados para treinar 3x3 e 4x4 simultaneamente sem esquecer
    replay_3x3 = deque(maxlen=60_000)
    replay_4x4 = deque(maxlen=60_000)

    gamma = 0.96
    batch_size = 128
    solved_recent_3 = deque(maxlen=100)
    solved_recent_4 = deque(maxlen=100)

    # Curriculum automático baseado na taxa de vitória recente
    max_k_3 = 4
    max_k_4 = 4

    for ep in range(1, num_episodes + 1):
        size = 3 if ep % 2 == 1 else 4
        max_k = max_k_3 if size == 3 else max_k_4
        k = random.randint(1, max_k)

        env = SlidePuzzleEnv(size=size, max_steps=max_k * 3 + 6, scramble_steps=k, allow_stop=False)
        obs, _ = env.reset()

        epsilon = max(0.05, 0.35 * (1.0 - ep / (num_episodes * 0.8)))

        done = False
        while not done:
            action, _ = agent.select_action(env.board, visit_counts=env.visit_counts, epsilon=epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            children = agent._simulate_children(env.board)
            next_children_obs = np.stack([agent._board_to_obs(nxt) for _, nxt, _ in children])

            transition = (obs, reward, next_children_obs, float(terminated))
            if size == 3:
                replay_3x3.append(transition)
            else:
                replay_4x4.append(transition)

            obs = next_obs

        if size == 3:
            solved_recent_3.append(1 if info["solved"] else 0)
            if len(solved_recent_3) == 100 and np.mean(solved_recent_3) > 0.80 and max_k_3 < 22:
                max_k_3 += 2
                solved_recent_3.clear()
        else:
            solved_recent_4.append(1 if info["solved"] else 0)
            if len(solved_recent_4) == 100 and np.mean(solved_recent_4) > 0.75 and max_k_4 < 28:
                max_k_4 += 2
                solved_recent_4.clear()

        # Atualização Bellman em ambos os tamanhos (3x3 e 4x4)
        agent.net.train()
        for buf in (replay_3x3, replay_4x4):
            if len(buf) < batch_size:
                continue
            batch = random.sample(buf, batch_size)
            obs_b = torch.as_tensor(np.stack([t[0] for t in batch]), dtype=torch.float32, device=agent.device)
            rew_b = torch.as_tensor([t[1] for t in batch], dtype=torch.float32, device=agent.device)
            done_b = torch.as_tensor([t[3] for t in batch], dtype=torch.float32, device=agent.device)

            max_next_vals = []
            with torch.no_grad():
                for _, _, ch_obs, term in batch:
                    if term > 0.5:
                        max_next_vals.append(0.0)
                    else:
                        ch_t = torch.as_tensor(ch_obs, dtype=torch.float32, device=agent.device)
                        max_next_vals.append(float(target_net(ch_t).max().item()))
            max_next_t = torch.tensor(max_next_vals, dtype=torch.float32, device=agent.device)

            targets = rew_b + gamma * max_next_t * (1.0 - done_b)
            preds = agent.net(obs_b)

            loss = F.smooth_l1_loss(preds, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if ep % 50 == 0:
            target_net.load_state_dict(agent.net.state_dict())
            torch.save(agent.net.state_dict(), save_path)

        if ep % 250 == 0:
            s3 = np.mean(solved_recent_3) * 100 if solved_recent_3 else 0.0
            s4 = np.mean(solved_recent_4) * 100 if solved_recent_4 else 0.0
            print(
                f"Ep {ep:04d}/{num_episodes} | Sucesso 3x3 (k<={max_k_3}): {s3:5.1f}% | "
                f"Sucesso 4x4 (k<={max_k_4}): {s4:5.1f}% | eps: {epsilon:.2f}"
            )

    torch.save(agent.net.state_dict(), save_path)
    elapsed = time.time() - start_time
    print(f"\n[RL v2 Concluído] Tempo: {elapsed:.1f}s | Salvo em: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina Behavior Cloning v2 e RL Value-Net v2")
    parser.add_argument("--mode", choices=["bc", "rl", "ppo", "all"], default="rl")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--episodes", type=int, default=4000, help="Episódios de treino para o RL")
    args = parser.parse_args()

    if args.mode in ("bc", "all"):
        train_bc(epochs=args.epochs)

    if args.mode in ("rl", "ppo", "all"):
        train_rl(num_episodes=args.episodes)