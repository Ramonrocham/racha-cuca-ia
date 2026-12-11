import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from env import SlidePuzzleEnv
from model import BehaviorCloningNet


def get_ppo_action(ppo_model: PPO, obs: np.ndarray) -> int:
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        dist = ppo_model.policy.get_distribution(obs_tensor)
        probs = dist.distribution.probs.squeeze(0).cpu().numpy()
        return int(np.argmax(probs))


def evaluate_models(num_episodes: int = 200, bc_path: str = "bc_model.pth", ppo_path: str = "ppo_model.zip"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bc_model = BehaviorCloningNet(hidden_dim=64, num_blocks=4).to(device)
    bc_model.load_state_dict(torch.load(bc_path, map_location=device))
    bc_model.eval()

    ppo_model = PPO.load(ppo_path, device="cpu")

    configs = [
        (3, 20, "3x3 (Treino)"),
        (4, 35, "4x4 (Treino)"),
        (5, 45, "5x5 (Zero-Shot)"),
    ]

    results = {}

    print("\n" + "=" * 96)
    print(f"RELATÓRIO DE VALIDAÇÃO V1 ({num_episodes} tabuleiros inéditos por tamanho)")
    print("=" * 96)
    print(
        f"{'Tabuleiro':<16} | {'Modelo':<15} | {'Sucesso %':<9} | {'Manh. Init->Fim':<16} | "
        f"{'Lances Méd.':<11} | {'Timeout %':<9} | {'Parada Err.'}"
    )
    print("-" * 96)

    for size, scramble, label in configs:
        base_env = SlidePuzzleEnv(size=size, scramble_steps=scramble)
        boards = []
        init_manhattans = []
        for _ in range(num_episodes):
            base_env.reset()
            boards.append(base_env.board.copy())
            init_manhattans.append(base_env._manhattan(base_env.board))

        mean_init_m = float(np.mean(init_manhattans))
        results[label] = {"init_manhattan": mean_init_m}

        # --- 1. Avaliação Behavior Cloning (Supervisionado) ---
        bc_solved, bc_timeouts, bc_premature = 0, 0, 0
        bc_final_m, bc_steps, bc_touched_goal = [], [], 0

        for b in boards:
            env = SlidePuzzleEnv(size=size, allow_stop=True)
            obs = env.set_board(b)
            done = False
            reached_zero = False
            while not done:
                action, _ = bc_model.predict_action(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                if info["manhattan"] == 0:
                    reached_zero = True
                done = terminated or truncated

            if reached_zero:
                bc_touched_goal += 1
            if info["solved"]:
                bc_solved += 1
            elif truncated:
                bc_timeouts += 1
            elif info["stopped"]:
                bc_premature += 1

            bc_final_m.append(info["manhattan"])
            bc_steps.append(env.steps)

        results[label]["BC"] = {
            "success_rate": bc_solved / num_episodes * 100,
            "touched_goal_rate": bc_touched_goal / num_episodes * 100,
            "mean_final_manhattan": float(np.mean(bc_final_m)),
            "mean_steps": float(np.mean(bc_steps)),
            "max_steps": env.max_steps,
            "timeout_rate": bc_timeouts / num_episodes * 100,
            "premature_stop_rate": bc_premature / num_episodes * 100,
        }

        print(
            f"{label:<16} | {'BC (Superv.)':<15} | {results[label]['BC']['success_rate']:8.1f}% | "
            f"{mean_init_m:6.1f} -> {results[label]['BC']['mean_final_manhattan']:5.1f} | "
            f"{results[label]['BC']['mean_steps']:6.1f}/{env.max_steps:<4} | "
            f"{results[label]['BC']['timeout_rate']:8.1f}% | "
            f"{results[label]['BC']['premature_stop_rate']:8.1f}%"
        )

        # --- 2. Avaliação PPO (Reinforcement Learning) ---
        ppo_solved, ppo_timeouts = 0, 0
        ppo_final_m, ppo_steps = [], []

        for b in boards:
            env = SlidePuzzleEnv(size=size, allow_stop=False)
            obs = env.set_board(b)
            done = False
            while not done:
                action = get_ppo_action(ppo_model, obs)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            if info["solved"]:
                ppo_solved += 1
            elif truncated:
                ppo_timeouts += 1

            ppo_final_m.append(info["manhattan"])
            ppo_steps.append(env.steps)

        results[label]["PPO"] = {
            "success_rate": ppo_solved / num_episodes * 100,
            "mean_final_manhattan": float(np.mean(ppo_final_m)),
            "mean_steps": float(np.mean(ppo_steps)),
            "max_steps": env.max_steps,
            "timeout_rate": ppo_timeouts / num_episodes * 100,
        }

        print(
            f"{label:<16} | {'PPO (RL)':<15} | {results[label]['PPO']['success_rate']:8.1f}% | "
            f"{mean_init_m:6.1f} -> {results[label]['PPO']['mean_final_manhattan']:5.1f} | "
            f"{results[label]['PPO']['mean_steps']:6.1f}/{env.max_steps:<4} | "
            f"{results[label]['PPO']['timeout_rate']:8.1f}% | {'N/A':>9}"
        )
        print("-" * 96)

    # Salva os dados brutos em JSON para comparar com a v2 depois!
    with open("metrics_v1.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return results


def plot_benchmark(results: dict, output_img: str = "benchmark_v1.png"):
    labels = list(results.keys())
    x = np.arange(len(labels))
    width = 0.35

    bc_succ = [results[k]["BC"]["success_rate"] for k in labels]
    bc_touched = [results[k]["BC"]["touched_goal_rate"] for k in labels]
    ppo_succ = [results[k]["PPO"]["success_rate"] for k in labels]

    init_m = [results[k]["init_manhattan"] for k in labels]
    bc_m = [results[k]["BC"]["mean_final_manhattan"] for k in labels]
    ppo_m = [results[k]["PPO"]["mean_final_manhattan"] for k in labels]

    bc_steps = [results[k]["BC"]["mean_steps"] for k in labels]
    ppo_steps = [results[k]["PPO"]["mean_steps"] for k in labels]

    bc_timeout = [results[k]["BC"]["timeout_rate"] for k in labels]
    ppo_timeout = [results[k]["PPO"]["timeout_rate"] for k in labels]

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=150)
    fig.patch.set_facecolor("#14161C")

    c_bc = "#3498DB"      # Azul
    c_bc_alt = "#2ECC71"  # Verde (passou pelo gabarito mas não parou)
    c_ppo = "#E67E22"     # Laranja
    c_init = "#95A5A6"    # Cinza

    for ax in axes.flat:
        ax.set_facecolor("#1E222B")
        ax.tick_params(colors="#ECF0F1")
        ax.xaxis.label.set_color("#ECF0F1")
        ax.yaxis.label.set_color("#ECF0F1")
        ax.title.set_color("#FFFFFF")
        for spine in ax.spines.values():
            spine.set_color("#373C48")

    # Gráfico 1: Taxa de Sucesso vs Passou pelo Gabarito
    ax1 = axes[0, 0]
    b1 = ax1.bar(x - width/2, bc_touched, width, label="BC: Passou pelo Gabarito", color=c_bc_alt, alpha=0.45)
    b2 = ax1.bar(x - width/2, bc_succ, width, label="BC: Parou no Gabarito (Sucesso)", color=c_bc)
    b3 = ax1.bar(x + width/2, ppo_succ, width, label="PPO: Resolvido (Sucesso)", color=c_ppo)
    ax1.set_title("1. Taxa de Resolução (%) vs. Falha de Parada", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Porcentagem (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 110)
    ax1.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=9)
    for bar in list(b2) + list(b3):
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h + 2), ha="center", color="white", fontsize=9, fontweight="bold")

    # Gráfico 2: Distância de Manhattan (Inicial vs Final)
    ax2 = axes[0, 1]
    ax2.plot(labels, init_m, marker="o", linestyle="--", color=c_init, linewidth=2, label="Manhattan Inicial (Embaralhado)")
    ax2.plot(labels, bc_m, marker="s", color=c_bc, linewidth=2.5, label="BC: Manhattan Final")
    ax2.plot(labels, ppo_m, marker="^", color=c_ppo, linewidth=2.5, label="PPO: Manhattan Final")
    ax2.set_title("2. Proximidade do Objetivo (Menor = Melhor)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Distância de Manhattan Média")
    ax2.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=9)

    # Gráfico 3: Média de Lances Executados
    ax3 = axes[1, 0]
    ax3.bar(x - width/2, bc_steps, width, label="BC (Supervisionado)", color=c_bc)
    ax3.bar(x + width/2, ppo_steps, width, label="PPO (RL)", color=c_ppo)
    ax3.set_title("3. Lances Médios por Partida (Loops Estouram o Limite N)", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Número de Lances")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=9)

    # Gráfico 4: Taxa de Estouro de Lances (Timeout / Loops)
    ax4 = axes[1, 1]
    ax4.bar(x - width/2, bc_timeout, width, label="BC: Loop pós-solução / Timeout", color=c_bc)
    ax4.bar(x + width/2, ppo_timeout, width, label="PPO: Reward Hacking / Timeout", color=c_ppo)
    ax4.set_title("4. Taxa de Estouro de Lances (Loops Infinitos %)", fontsize=12, fontweight="bold")
    ax4.set_ylabel("Episódios Truncados (%)")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels)
    ax4.set_ylim(0, 110)
    ax4.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=9)

    fig.suptitle("Racha-Cuca AI (Baseline v1): Behavior Cloning vs. PPO", fontsize=15, fontweight="bold", color="#FFFFFF", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_img, facecolor=fig.get_facecolor())
    print(f"\n[Gráfico Salvo] Imagem gerada em alta resolução: {output_img}")
    plt.show()


if __name__ == "__main__":
    res = evaluate_models(num_episodes=200)
    plot_benchmark(res)