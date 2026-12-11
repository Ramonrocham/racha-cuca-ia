import csv
import json
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from env import SlidePuzzleEnv
from model import BehaviorCloningNet
from rl_agent import SelfTaughtRLAgent


def evaluate_v2(
    num_episodes: int = 200,
    bc_path: str = "bc_model_v2.pth",
    rl_path: str = "rl_value_v2.pth",
) -> tuple[list[dict], dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bc_model = BehaviorCloningNet(hidden_dim=64, num_blocks=4).to(device)
    bc_model.load_state_dict(torch.load(bc_path, map_location=device))
    bc_model.eval()

    rl_agent = SelfTaughtRLAgent(model_path=rl_path)

    configs = [
        (3, 20, "3x3 (Treino)"),
        (4, 35, "4x4 (Treino)"),
        (5, 45, "5x5 (Zero-Shot)"),
    ]

    rows = []
    metrics_json = {}

    print("\n" + "=" * 104)
    print(f"RELATÓRIO DE VALIDAÇÃO V2 ({num_episodes} tabuleiros inéditos por tamanho)")
    print("=" * 104)
    print(
        f"{'Tabuleiro':<16} | {'Modelo':<22} | {'Sucesso %':<9} | {'Gabarito %':<10} | "
        f"{'Manh. Init->Fim':<16} | {'Lances Méd.':<11} | {'Timeout %'}"
    )
    print("-" * 104)

    for size, scramble, label in configs:
        base_env = SlidePuzzleEnv(size=size, scramble_steps=scramble)
        boards = []
        init_manhattans = []

        for _ in range(num_episodes):
            base_env.reset()
            boards.append(base_env.board.copy())
            init_manhattans.append(base_env._manhattan(base_env.board))

        mean_init_m = float(np.mean(init_manhattans))
        metrics_json[label] = {"init_manhattan": mean_init_m}

        # --- 1. Avaliação Behavior Cloning v2 ---
        bc_solved, bc_timeouts, bc_premature, bc_touched_goal = 0, 0, 0, 0
        bc_final_m, bc_steps = [], []

        for b in boards:
            env = SlidePuzzleEnv(size=size, allow_stop=True)
            obs = env.set_board(b)
            done = False
            reached_zero = False

            while not done:
                mask = env.get_valid_action_mask()
                action, _ = bc_model.predict_action(
                    obs, deterministic=True, valid_mask=mask, stop_threshold=0.45
                )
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

        bc_row = {
            "Tabuleiro": label,
            "Modelo": "BC v2 (Superv.)",
            "Sucesso (%)": round(bc_solved / num_episodes * 100, 1),
            "Passou Gabarito (%)": round(bc_touched_goal / num_episodes * 100, 1),
            "Manhattan Inicial": round(mean_init_m, 1),
            "Manhattan Final": round(float(np.mean(bc_final_m)), 1),
            "Lances Médios": round(float(np.mean(bc_steps)), 1),
            "Limite N": env.max_steps,
            "Timeout / Loop (%)": round(bc_timeouts / num_episodes * 100, 1),
            "Parada Prematura (%)": round(bc_premature / num_episodes * 100, 1),
        }
        rows.append(bc_row)
        metrics_json[label]["BC"] = {
            "success_rate": bc_row["Sucesso (%)"],
            "touched_goal_rate": bc_row["Passou Gabarito (%)"],
            "mean_final_manhattan": bc_row["Manhattan Final"],
            "mean_steps": bc_row["Lances Médios"],
            "timeout_rate": bc_row["Timeout / Loop (%)"],
            "premature_stop_rate": bc_row["Parada Prematura (%)"],
        }

        print(
            f"{label:<16} | {bc_row['Modelo']:<22} | {bc_row['Sucesso (%)']:8.1f}% | "
            f"{bc_row['Passou Gabarito (%)']:9.1f}% | "
            f"{bc_row['Manhattan Inicial']:6.1f} -> {bc_row['Manhattan Final']:5.1f} | "
            f"{bc_row['Lances Médios']:6.1f}/{env.max_steps:<4} | "
            f"{bc_row['Timeout / Loop (%)']:8.1f}%"
        )

        # --- 2. Avaliação Value-RL v2 (Bellman + Lookahead) ---
        rl_solved, rl_timeouts = 0, 0
        rl_final_m, rl_steps = [], []

        for b in boards:
            env = SlidePuzzleEnv(size=size, allow_stop=False)
            env.set_board(b)
            done = False

            while not done:
                action, _ = rl_agent.select_action(
                    env.board, visit_counts=env.visit_counts, epsilon=0.0
                )
                _, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            if info["solved"]:
                rl_solved += 1
            elif truncated:
                rl_timeouts += 1

            rl_final_m.append(info["manhattan"])
            rl_steps.append(env.steps)

        rl_row = {
            "Tabuleiro": label,
            "Modelo": "Value-RL v2 (Lookahead)",
            "Sucesso (%)": round(rl_solved / num_episodes * 100, 1),
            "Passou Gabarito (%)": round(rl_solved / num_episodes * 100, 1),
            "Manhattan Inicial": round(mean_init_m, 1),
            "Manhattan Final": round(float(np.mean(rl_final_m)), 1),
            "Lances Médios": round(float(np.mean(rl_steps)), 1),
            "Limite N": env.max_steps,
            "Timeout / Loop (%)": round(rl_timeouts / num_episodes * 100, 1),
            "Parada Prematura (%)": 0.0,
        }
        rows.append(rl_row)
        metrics_json[label]["RL"] = {
            "success_rate": rl_row["Sucesso (%)"],
            "mean_final_manhattan": rl_row["Manhattan Final"],
            "mean_steps": rl_row["Lances Médios"],
            "timeout_rate": rl_row["Timeout / Loop (%)"],
        }

        print(
            f"{label:<16} | {rl_row['Modelo']:<22} | {rl_row['Sucesso (%)']:8.1f}% | "
            f"{rl_row['Passou Gabarito (%)']:9.1f}% | "
            f"{rl_row['Manhattan Inicial']:6.1f} -> {rl_row['Manhattan Final']:5.1f} | "
            f"{rl_row['Lances Médios']:6.1f}/{env.max_steps:<4} | "
            f"{rl_row['Timeout / Loop (%)']:8.1f}%"
        )
        print("-" * 104)

    # Salva CSV usando apenas biblioteca padrão do Python
    fieldnames = list(rows[0].keys())
    with open("benchmark_v2.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open("metrics_v2.json", "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2, ensure_ascii=False)

    print("[Dados Salvos] benchmark_v2.csv e metrics_v2.json")
    return rows, metrics_json


def save_table_image(rows: list[dict], output_path: str = "benchmark_v2_tabela.png"):
    columns = list(rows[0].keys())
    cell_text = [[str(r[col]) for col in columns] for r in rows]

    fig, ax = plt.subplots(figsize=(16, 3.6), dpi=180)
    fig.patch.set_facecolor("#14161C")
    ax.axis("off")

    table = ax.table(cellText=cell_text, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.8)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#373C48")
        if row == 0:
            cell.set_facecolor("#27AE60")
            cell.get_text().set_color("#FFFFFF")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#1E222B" if row % 2 == 1 else "#252A34")
            cell.get_text().set_color("#ECF0F1")

    plt.title(
        "Tabela de Resultados Reais (Versão v2 — BC vs. Value-RL Lookahead) — Racha-Cuca AI",
        color="#FFFFFF",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"[Imagem Salva] {output_path}")


def save_v2_charts(metrics: dict, output_path: str = "benchmark_v2_graficos.png"):
    labels = list(metrics.keys())
    x = np.arange(len(labels))
    width = 0.35

    bc_succ = [metrics[k]["BC"]["success_rate"] for k in labels]
    bc_touched = [metrics[k]["BC"]["touched_goal_rate"] for k in labels]
    rl_succ = [metrics[k]["RL"]["success_rate"] for k in labels]

    init_m = [metrics[k]["init_manhattan"] for k in labels]
    bc_m = [metrics[k]["BC"]["mean_final_manhattan"] for k in labels]
    rl_m = [metrics[k]["RL"]["mean_final_manhattan"] for k in labels]

    bc_steps = [metrics[k]["BC"]["mean_steps"] for k in labels]
    rl_steps = [metrics[k]["RL"]["mean_steps"] for k in labels]

    bc_timeout = [metrics[k]["BC"]["timeout_rate"] for k in labels]
    rl_timeout = [metrics[k]["RL"]["timeout_rate"] for k in labels]

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    fig.patch.set_facecolor("#14161C")

    c_bc = "#3498DB"
    c_bc_alt = "#2ECC71"
    c_rl = "#E67E22"
    c_init = "#95A5A6"

    for ax in axes.flat:
        ax.set_facecolor("#1E222B")
        ax.tick_params(colors="#ECF0F1")
        ax.xaxis.label.set_color("#ECF0F1")
        ax.yaxis.label.set_color("#ECF0F1")
        ax.title.set_color("#FFFFFF")
        for spine in ax.spines.values():
            spine.set_color("#373C48")

    # 1. Taxa de Resolução (%)
    ax1 = axes[0, 0]
    ax1.bar(x - width/2, bc_touched, width, label="BC v2: Passou pelo Gabarito", color=c_bc_alt, alpha=0.45)
    b1 = ax1.bar(x - width/2, bc_succ, width, label="BC v2: Parou no Gabarito (Sucesso)", color=c_bc)
    b2 = ax1.bar(x + width/2, rl_succ, width, label="Value-RL v2: Resolvido (Sucesso)", color=c_rl)
    ax1.set_title("1. Taxa de Resolução (%) — Versão v2", fontweight="bold")
    ax1.set_ylabel("Sucesso (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 112)
    ax1.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h + 2), ha="center", color="white", fontsize=8.5, fontweight="bold")

    # 2. Manhattan Final
    ax2 = axes[0, 1]
    ax2.plot(labels, init_m, marker="o", linestyle="--", color=c_init, linewidth=2, label="Manhattan Inicial")
    ax2.plot(labels, bc_m, marker="s", color=c_bc, linewidth=2.5, label="BC v2: Manhattan Final")
    ax2.plot(labels, rl_m, marker="^", color=c_rl, linewidth=2.5, label="Value-RL v2: Manhattan Final")
    ax2.set_title("2. Distância de Manhattan Média (Menor = Melhor)", fontweight="bold")
    ax2.set_ylabel("Manhattan")
    ax2.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=8.5)

    # 3. Lances Médios
    ax3 = axes[1, 0]
    b3 = ax3.bar(x - width/2, bc_steps, width, label="BC v2 (Supervisionado)", color=c_bc)
    b4 = ax3.bar(x + width/2, rl_steps, width, label="Value-RL v2 (Lookahead)", color=c_rl)
    ax3.set_title("3. Lances Médios por Partida (v2)", fontweight="bold")
    ax3.set_ylabel("Lances")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=8.5)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax3.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width()/2, h + 2), ha="center", color="white", fontsize=8.5)

    # 4. Timeout / Loops
    ax4 = axes[1, 1]
    b5 = ax4.bar(x - width/2, bc_timeout, width, label="BC v2: Timeout / Loop", color=c_bc)
    b6 = ax4.bar(x + width/2, rl_timeout, width, label="Value-RL v2: Timeout / Loop", color=c_rl)
    ax4.set_title("4. Taxa de Estouro de Lances / Loops (%)", fontweight="bold")
    ax4.set_ylabel("Episódios Truncados (%)")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels)
    ax4.set_ylim(0, 112)
    ax4.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=8.5)
    for bar in list(b5) + list(b6):
        h = bar.get_height()
        ax4.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h + 2), ha="center", color="white", fontsize=8.5)

    fig.suptitle(
        "Racha-Cuca AI (Versão v2): Behavior Cloning vs. Value-RL (Bellman + Lookahead)",
        fontsize=14,
        fontweight="bold",
        color="#FFFFFF",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Imagem Salva] {output_path}")


def save_v1_vs_v2_comparison(m_v2: dict, v1_json_path: str = "metrics_v1.json", output_path: str = "comparativo_v1_vs_v2.png"):
    if not os.path.exists(v1_json_path):
        print(f"[Aviso] '{v1_json_path}' não encontrado. Pulando comparativo v1 vs v2.")
        return

    with open(v1_json_path, "r", encoding="utf-8") as f:
        m_v1 = json.load(f)

    labels = list(m_v2.keys())
    x = np.arange(len(labels))
    w = 0.2

    bc_v1 = [m_v1[k]["BC"]["success_rate"] for k in labels]
    bc_v2 = [m_v2[k]["BC"]["success_rate"] for k in labels]
    rl_v1 = [m_v1[k]["PPO"]["success_rate"] for k in labels]
    rl_v2 = [m_v2[k]["RL"]["success_rate"] for k in labels]

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(12, 6), dpi=160)
    fig.patch.set_facecolor("#14161C")
    ax.set_facecolor("#1E222B")
    ax.tick_params(colors="#ECF0F1")
    ax.yaxis.label.set_color("#ECF0F1")
    ax.title.set_color("#FFFFFF")
    for spine in ax.spines.values():
        spine.set_color("#373C48")

    b1 = ax.bar(x - 1.5*w, bc_v1, w, label="BC v1 (Baseline)", color="#5DADE2", alpha=0.55)
    b2 = ax.bar(x - 0.5*w, bc_v2, w, label="BC v2 (DAgger + Stop 4x)", color="#2E86C1")
    b3 = ax.bar(x + 0.5*w, rl_v1, w, label="PPO v1 (Model-Free)", color="#F5B041", alpha=0.55)
    b4 = ax.bar(x + 1.5*w, rl_v2, w, label="Value-RL v2 (Bellman + Lookahead)", color="#D35400")

    for bars in (b1, b2, b3, b4):
        ax.bar_label(bars, fmt="%.1f%%", color="white", fontsize=8.5, padding=3)

    ax.set_title("Evolução Experimental (v1 vs. v2): Taxa de Resolução (%)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Tabuleiros Resolvidos (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.legend(facecolor="#14161C", labelcolor="#ECF0F1", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Imagem Salva] {output_path}")


if __name__ == "__main__":
    rows_v2, json_v2 = evaluate_v2(num_episodes=200)
    save_table_image(rows_v2)
    save_v2_charts(json_v2)
    save_v1_vs_v2_comparison(json_v2)