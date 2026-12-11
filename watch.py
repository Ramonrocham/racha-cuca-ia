import argparse
import os
import time
import numpy as np
import torch
from stable_baselines3 import PPO

from env import SlidePuzzleEnv
from model import BehaviorCloningNet
from rl_agent import SelfTaughtRLAgent


def load_models(version: str = "v2"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if version == "v1":
        bc_path = "bc_model_v1.pth" if os.path.exists("bc_model_v1.pth") else "bc_model.pth"
        rl_path = "ppo_model_v1.zip" if os.path.exists("ppo_model_v1.zip") else "ppo_model.zip"
    else:
        bc_path = "bc_model_v2.pth"
        rl_path = "rl_value_v2.pth"

    bc_model = None
    if os.path.exists(bc_path):
        bc_model = BehaviorCloningNet(hidden_dim=64, num_blocks=4).to(device)
        bc_model.load_state_dict(torch.load(bc_path, map_location=device))
        bc_model.eval()
        print(f"[OK] BC carregado: {bc_path}")
    else:
        print(f"[Aviso] Arquivo '{bc_path}' não encontrado.")

    rl_model = None
    if os.path.exists(rl_path):
        if version == "v1":
            rl_model = PPO.load(rl_path, device="cpu")
        else:
            rl_model = SelfTaughtRLAgent(model_path=rl_path)
        print(f"[OK] RL carregado: {rl_path}")
    else:
        print(f"[Aviso] Arquivo '{rl_path}' não encontrado.")

    return bc_model, rl_model


def run_visual_duel(size: int = 3, scramble: int = 18, episodes: int = 3, fps: int = 6, version: str = "v2"):
    bc_model, rl_model = load_models(version=version)
    if bc_model is None and rl_model is None:
        print("Nenhum modelo treinado encontrado!")
        return

    use_v2 = (version == "v2")
    base_env = SlidePuzzleEnv(size=size, scramble_steps=scramble)

    for ep in range(1, episodes + 1):
        base_env.reset()
        initial_board = base_env.board.copy()
        initial_manhattan = base_env._manhattan(initial_board)

        print(f"\n=== PARTIDA {ep}/{episodes} ({version.upper()}) | {size}x{size} | Manhattan Inicial: {initial_manhattan} ===")

        # 1. Turno do Behavior Cloning (Supervisionado)
        if bc_model is not None:
            env_bc = SlidePuzzleEnv(
                size=size,
                allow_stop=True,
                render_mode="human",
                model_label=f"1. BC {version.upper()} (Supervisionado)",
            )
            obs = env_bc.set_board(initial_board)
            env_bc.render(fps=fps)
            time.sleep(0.8)

            done = False
            while not done and env_bc.window is not None:
                mask = env_bc.get_valid_action_mask() if use_v2 else None
                thresh = 0.45 if use_v2 else 0.0
                action, probs = bc_model.predict_action(
                    obs, deterministic=True, valid_mask=mask, stop_threshold=thresh
                )
                env_bc.action_probs = probs[:4]
                obs, _, terminated, truncated, info = env_bc.step(action)
                env_bc.render(fps=fps)
                done = terminated or truncated

            print(
                f"  [BC {version}] Resolvido: {info['solved']} | Lances: {env_bc.steps}/{env_bc.max_steps} "
                f"| Manhattan Final: {info['manhattan']} | Apertou Parar: {info['stopped']}"
            )
            time.sleep(1.5)
            env_bc.close()

        # 2. Turno do RL (PPO na v1 | Value-Net + Lookahead na v2)
        if rl_model is not None:
            label_rl = "2. Value-RL V2 (Lookahead)" if use_v2 else "2. PPO V1 (Model-Free)"
            env_rl = SlidePuzzleEnv(
                size=size,
                allow_stop=False,
                render_mode="human",
                model_label=label_rl,
            )
            obs = env_rl.set_board(initial_board)
            env_rl.render(fps=fps)
            time.sleep(0.8)

            done = False
            while not done and env_rl.window is not None:
                if use_v2:
                    action, probs = rl_model.select_action(
                        env_rl.board, visit_counts=env_rl.visit_counts, epsilon=0.0
                    )
                else:
                    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        dist = rl_model.policy.get_distribution(obs_t)
                        probs = dist.distribution.probs.squeeze(0).cpu().numpy()
                        action = int(np.argmax(probs))

                env_rl.action_probs = probs
                obs, _, terminated, truncated, info = env_rl.step(action)
                env_rl.render(fps=fps)
                done = terminated or truncated

            print(
                f"  [RL {version}] Resolvido: {info['solved']} | Lances: {env_rl.steps}/{env_rl.max_steps} "
                f"| Manhattan Final: {info['manhattan']}"
            )
            time.sleep(1.5)
            env_rl.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualização ao vivo do Racha-Cuca AI")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--size", type=int, default=3)
    parser.add_argument("--scramble", type=int, default=18)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--fps", type=int, default=6)
    args = parser.parse_args()

    run_visual_duel(
        size=args.size,
        scramble=args.scramble,
        episodes=args.episodes,
        fps=args.fps,
        version=args.version,
    )