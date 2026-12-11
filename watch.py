import argparse
import os
import time
import numpy as np
import torch
from stable_baselines3 import PPO

from env import SlidePuzzleEnv
from model import BehaviorCloningNet


def load_models(bc_path="bc_model.pth", ppo_path="ppo_model.zip"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bc_model = None
    if os.path.exists(bc_path):
        bc_model = BehaviorCloningNet(hidden_dim=64, num_blocks=4).to(device)
        bc_model.load_state_dict(torch.load(bc_path, map_location=device))
        bc_model.eval()
    else:
        print(f"[Aviso] Arquivo '{bc_path}' não encontrado. Pulando modelo Supervisionado.")

    ppo_model = None
    if os.path.exists(ppo_path):
        ppo_model = PPO.load(ppo_path, device="cpu")
    else:
        print(f"[Aviso] Arquivo '{ppo_path}' não encontrado. Pulando modelo PPO.")

    return bc_model, ppo_model


def get_ppo_action_and_probs(ppo_model: PPO, obs: np.ndarray):
    """Extrai a ação determinística e as probabilidades do Actor do PPO para o visual."""
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        dist = ppo_model.policy.get_distribution(obs_tensor)
        probs = dist.distribution.probs.squeeze(0).cpu().numpy()
        action = int(np.argmax(probs))
    return action, probs


def run_visual_duel(size: int = 3, scramble: int = 18, episodes: int = 3, fps: int = 6):
    """
    Roda os dois modelos no MESMO tabuleiro embaralhado com visualização estilo Universo Programado.
    """
    bc_model, ppo_model = load_models()
    if bc_model is None and ppo_model is None:
        print("Nenhum modelo treinado encontrado! Rode 'python train.py' primeiro.")
        return

    # Ambiente gerador de tabuleiros base
    base_env = SlidePuzzleEnv(size=size, scramble_steps=scramble)

    for ep in range(1, episodes + 1):
        base_env.reset()
        initial_board = base_env.board.copy()
        initial_manhattan = base_env._manhattan(initial_board)

        print(f"\n=== PARTIDA {ep}/{episodes} | Tabuleiro {size}x{size} | Manhattan Inicial: {initial_manhattan} ===")

        # 1. Turno do Modelo Supervisionado (Behavior Cloning)
        if bc_model is not None:
            env_bc = SlidePuzzleEnv(
                size=size,
                allow_stop=True,
                render_mode="human",
                model_label="1. Supervisionado (BC)",
            )
            obs = env_bc.set_board(initial_board)
            env_bc.render(fps=fps)
            time.sleep(0.8)

            done = False
            while not done and env_bc.window is not None:
                action, probs = bc_model.predict_action(obs, deterministic=True)
                env_bc.action_probs = probs[:4]  # Mostra confiança nas 4 direções
                obs, _, terminated, truncated, info = env_bc.step(action)
                env_bc.render(fps=fps)
                done = terminated or truncated

            print(
                f"  [BC]  Resolvido: {info['solved']} | Lances: {env_bc.steps}/{env_bc.max_steps} "
                f"| Manhattan Final: {info['manhattan']} | Apertou Parar: {info['stopped']}"
            )
            time.sleep(1.5)
            env_bc.close()

        # 2. Turno do Modelo Não Supervisionado / RL (PPO)
        if ppo_model is not None:
            env_ppo = SlidePuzzleEnv(
                size=size,
                allow_stop=False,
                render_mode="human",
                model_label="2. PPO (Reinforcement Learning)",
            )
            obs = env_ppo.set_board(initial_board)
            env_ppo.render(fps=fps)
            time.sleep(0.8)

            done = False
            while not done and env_ppo.window is not None:
                action, probs = get_ppo_action_and_probs(ppo_model, obs)
                env_ppo.action_probs = probs
                obs, _, terminated, truncated, info = env_ppo.step(action)
                env_ppo.render(fps=fps)
                done = terminated or truncated

            print(
                f"  [PPO] Resolvido: {info['solved']} | Lances: {env_ppo.steps}/{env_ppo.max_steps} "
                f"| Manhattan Final: {info['manhattan']}"
            )
            time.sleep(1.5)
            env_ppo.close()


def run_benchmark(num_episodes: int = 200):
    """
    Avalia ambos os modelos em 3x3, 4x4 e 5x5 (Zero-Shot) e imprime tabela para LinkedIn/Currículo.
    """
    bc_model, ppo_model = load_models()
    if bc_model is None and ppo_model is None:
        print("Nenhum modelo treinado encontrado! Rode 'python train.py' primeiro.")
        return

    configs = [
        (3, 20, "3x3 (Treino)"),
        (4, 35, "4x4 (Treino)"),
        (5, 45, "5x5 (Zero-Shot)"),
    ]

    print("\n" + "=" * 88)
    print(f"BENCHMARK COMPARATIVO ({num_episodes} tabuleiros inéditos por tamanho)")
    print("=" * 88)
    header = f"{'Tabuleiro':<16} | {'Modelo':<15} | {'Sucesso %':<10} | {'Manh. Final':<12} | {'Lances Méd.':<12} | {'Parada Premat.'}"
    print(header)
    print("-" * 88)

    for size, scramble, label in configs:
        base_env = SlidePuzzleEnv(size=size, scramble_steps=scramble)
        boards = []
        for _ in range(num_episodes):
            base_env.reset()
            boards.append(base_env.board.copy())

        # Avalia Behavior Cloning
        if bc_model is not None:
            solved_cnt = 0
            final_manhattans = []
            steps_list = []
            premature_stops = 0

            for b in boards:
                env = SlidePuzzleEnv(size=size, allow_stop=True)
                obs = env.set_board(b)
                done = False
                while not done:
                    action, _ = bc_model.predict_action(obs, deterministic=True)
                    obs, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated

                if info["solved"]:
                    solved_cnt += 1
                elif info["stopped"]:
                    premature_stops += 1
                final_manhattans.append(info["manhattan"])
                steps_list.append(env.steps)

            print(
                f"{label:<16} | {'Supervisionado':<15} | {solved_cnt/num_episodes*100:8.1f}% | "
                f"{np.mean(final_manhattans):12.2f} | {np.mean(steps_list):12.1f} | "
                f"{premature_stops/num_episodes*100:8.1f}%"
            )

        # Avalia PPO
        if ppo_model is not None:
            solved_cnt = 0
            final_manhattans = []
            steps_list = []

            for b in boards:
                env = SlidePuzzleEnv(size=size, allow_stop=False)
                obs = env.set_board(b)
                done = False
                while not done:
                    action, _ = get_ppo_action_and_probs(ppo_model, obs)
                    obs, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated

                if info["solved"]:
                    solved_cnt += 1
                final_manhattans.append(info["manhattan"])
                steps_list.append(env.steps)

            print(
                f"{label:<16} | {'PPO (RL)':<15} | {solved_cnt/num_episodes*100:8.1f}% | "
                f"{np.mean(final_manhattans):12.2f} | {np.mean(steps_list):12.1f} | {'N/A':>9}"
            )
        print("-" * 88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualização e Benchmark do Racha-Cuca AI")
    parser.add_argument("--mode", choices=["watch", "eval"], default="watch", help="'watch' para Pygame, 'eval' para tabela")
    parser.add_argument("--size", type=int, default=3, help="Tamanho do tabuleiro no modo watch (3, 4, 5...)")
    parser.add_argument("--scramble", type=int, default=18, help="Passos de embaralhamento no modo watch")
    parser.add_argument("--episodes", type=int, default=3, help="Quantidade de partidas no modo watch")
    parser.add_argument("--fps", type=int, default=6, help="Velocidade dos lances na janela (FPS)")
    args = parser.parse_args()

    if args.mode == "watch":
        run_visual_duel(size=args.size, scramble=args.scramble, episodes=args.episodes, fps=args.fps)
    else:
        run_benchmark(num_episodes=200)