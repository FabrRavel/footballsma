"""Visualisation du match en direct (bonus au-dessus des TP).

Fait tourner le modèle pas à pas et dessine le terrain dans une fenêtre
matplotlib : joueurs (bleu = équipe A, rouge = équipe B), ballon, score.
Fonctionne aussi sans écran : on peut enregistrer l'animation en GIF.

Utilisation (depuis main.py) :
    python main.py --live                     # fenêtre live, mode hybride
    python main.py --live --mode bdi_plan     # regarder une autre configuration
    python main.py --live --gif outputs/match.gif   # enregistre un GIF

Le code reste volontairement simple : une fonction qui dessine le terrain,
des pastilles que l'on déplace à chaque image, rien de plus.
"""

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle

from model import FootballModel

TEAM_COLORS = {"A": "#4C72B0", "B": "#C44E52"}
TICKS_PER_FRAME = 2        # ticks simulés entre deux images (vitesse de lecture)
INTERVAL_MS = 30           # durée d'une image (vitesse de lecture aussi)


def _use_window_backend():
    """Réactive un backend graphique si un autre module a imposé Agg.

    experiments.py impose 'Agg' (pour écrire des PNG sans écran) ; ici on veut
    une fenêtre. Si aucun backend interactif n'est disponible, on continue
    quand même : l'appelant peut alors enregistrer un GIF.
    """
    if matplotlib.get_backend().lower() != "agg":
        return True
    for backend in ("TkAgg", "QtAgg", "MacOSX"):
        try:
            plt.switch_backend(backend)
            return True
        except Exception:
            continue
    print("  (pas de fenêtre disponible dans cet environnement : "
          "utilise --gif pour enregistrer l'animation)")
    return False


def _draw_pitch(ax):
    """Décor statique : terrain, ligne médiane, rond central, buts."""
    ax.add_patch(Rectangle((0, 0), 105, 68, facecolor="#DDDDDD",
                           edgecolor="black", linewidth=1.5))
    ax.plot([52.5, 52.5], [0, 68], color="black", linewidth=1)   # ligne médiane
    ax.add_patch(Circle((52.5, 34), 9.15, fill=False,
                        edgecolor="black", linewidth=1))         # rond central
    for x in (0, 105):                                           # les deux buts
        sign = -1 if x == 0 else 1
        ax.plot([x, x + sign * 2], [34 - 7, 34 - 7], color="black", linewidth=2)
        ax.plot([x, x + sign * 2], [34 + 7, 34 + 7], color="black", linewidth=2)
        ax.plot([x + sign * 2, x + sign * 2], [34 - 7, 34 + 7],
                color="black", linewidth=2)
    ax.set_xlim(-3, 108)
    ax.set_ylim(-3, 71)
    ax.set_aspect("equal")
    ax.axis("off")


def watch_match(mode="hybride", seed=42, ticks=600, save_gif=None):
    """Anime un match en direct.

    ticks : durée simulée (1 tick ~ 1 action) ; save_gif : chemin du GIF
    optionnel. Retourne le modèle (pour inspecter le bilan final).
    """
    interactive = save_gif is None and _use_window_backend()

    model = FootballModel(mode=mode, seed=seed, capture_traces=False)
    model.kickoff("A")

    fig, ax = plt.subplots(figsize=(10.5, 7))
    _draw_pitch(ax)

    # Une pastille + une étiquette par joueur (créées une fois, déplacées ensuite).
    players, labels = {}, {}
    for agent in model.agents:
        players[agent.unique_id] = Circle(
            agent.pos, 1.8, facecolor=TEAM_COLORS[agent.team],
            edgecolor="black", zorder=3)
        ax.add_patch(players[agent.unique_id])
        labels[agent.unique_id] = ax.text(
            *agent.pos, agent.role, fontsize=7, ha="center", va="center",
            color="white", zorder=4)
    ball = Circle(model.ball_pos, 1.1, facecolor="white",
                  edgecolor="black", zorder=5)
    ax.add_patch(ball)
    title = ax.set_title("")

    def update(_frame):
        for _ in range(TICKS_PER_FRAME):
            model.step()
        for agent in model.agents:
            players[agent.unique_id].center = agent.pos
            labels[agent.unique_id].set_position(agent.pos)
        # Ballon collé au porteur, ou libre à sa position.
        ball.center = model.ball_owner.pos if model.ball_owner is not None \
            else model.ball_pos
        m = model.metrics
        title.set_text(f"Mode {mode} — Équipe A {m.goals_a} – {m.goals_b} "
                       f"Équipe B — tick {model.tick}/{ticks}")
        return []

    frames = max(1, ticks // TICKS_PER_FRAME)
    anim = animation.FuncAnimation(fig, update, frames=frames,
                                   interval=INTERVAL_MS, blit=False)
    if save_gif:
        anim.save(save_gif, writer=animation.PillowWriter(fps=25))
        print(f"  -> animation enregistrée : {save_gif}")
    if interactive:
        plt.show()                       # bloc jusqu'à la fermeture de la fenêtre
    elif save_gif is None:
        plt.close(fig)
    return model
