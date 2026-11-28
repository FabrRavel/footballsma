"""Expériences guidées et génération automatique des graphiques (PNG dans outputs/).

1. run_comparison   : RÉACTIF vs BDI vs BDI+PLAN vs HYBRIDE sur plusieurs épisodes ;
2. run_exploration  : Q-learning avec epsilon = 0 / 0.2 / décroissant (0.5 -> 0.05) ;
3. run_scenarios    : révision de croyance contradictoire, replanification,
                      récompense biaisée (passes latérales) ;
4. print_traces     : extrait de traces structurées (explain_decision) dans la console.
"""

import os

import matplotlib
matplotlib.use("Agg")                     # graphiques sauvegardés en PNG, sans fenêtre
import matplotlib.pyplot as plt
import numpy as np

from beliefs import BeliefBase
from model import FootballModel

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

CONFIGS = [("reactive", "RÉACTIF"), ("bdi", "BDI"),
           ("bdi_plan", "BDI+PLAN"), ("hybride", "HYBRIDE")]

COLORS = {"RÉACTIF": "#999999", "BDI": "#4C72B0", "BDI+PLAN": "#55A868", "HYBRIDE": "#C44E52"}


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def decaying_epsilon(episode, eps_start=0.5, eps_end=0.05, decay=0.97):
    """Programme d'exploration décroissant, appliqué au début de chaque épisode."""
    return max(eps_end, eps_start * (decay ** episode))


def make_model(mode, seed, biased=False, capture_traces=False):
    """Crée un modèle ; les learners créés avec lui persistent entre épisodes."""
    return FootballModel(mode=mode, seed=seed, biased_pass_reward=biased,
                         capture_traces=capture_traces)


def run_episodes(model, n_episodes, ticks, epsilon_fn=None, learn_enabled=True):
    """Fait jouer n_episodes épisodes sur le MÊME modèle (les Q-tables persistent).

    Retourne la liste des bilans d'épisode.
    """
    results = []
    for episode in range(n_episodes):
        if epsilon_fn is not None:               # epsilon imposé aux learners (TP5)
            eps = epsilon_fn(episode)
            for agent in model.agents:
                agent.learner.epsilon = eps
        model.learn_enabled = learn_enabled
        model.kickoff(team="A" if episode % 2 == 0 else "B")
        for _ in range(ticks):
            model.step()
        results.append(model.episode_metrics())
    return results


def run_session(mode, n_episodes, ticks, seed, epsilon_fn=None, learn_enabled=True,
                biased=False, capture_traces=False):
    """Modèle neuf + n_episodes épisodes (cas général, sans continuité d'apprentissage)."""
    model = make_model(mode, seed, biased=biased, capture_traces=capture_traces)
    return model, run_episodes(model, n_episodes, ticks,
                               epsilon_fn=epsilon_fn, learn_enabled=learn_enabled)


def mean_std(data, key):
    values = [episode[key] for episode in data]
    return float(np.mean(values)), float(np.std(values))


def mean_action_distribution(data):
    """Répartition moyenne des actions ballon sur une liste d'épisodes."""
    return {action: float(np.mean([episode["action_distribution"][action]
                                   for episode in data]))
            for action in ("PASS", "DRIBBLE", "SHOOT")}


def moving_average(values, window=10):
    values = np.asarray(values, dtype=float)
    window = min(window, max(1, len(values)))
    return np.convolve(values, np.ones(window) / window, mode="valid")


# ======================================================================
# Expérience 1 : comparaison des quatre configurations
# ======================================================================
def run_comparison(episodes=30, ticks=300, seed=42):
    print(f"\n=== Expérience 1 : comparaison des configurations "
          f"({episodes} épisodes de {ticks} ticks) ===")
    data = {}
    for offset, (mode, label) in enumerate(CONFIGS):
        _, results = run_session(mode, episodes, ticks, seed + offset)
        data[label] = results
        goals, _ = mean_std(results, "goals")
        print(f"  {label:<10} buts/épisode = {goals:.2f}, "
              f"passes réussies = {mean_std(results, 'successful_passes')[0]:.1f}, "
              f"replans = {mean_std(results, 'replans')[0]:.1f}")
    plot_comparison(data)
    return data


def bar_with_error(ax, labels, means, stds, colors, title, ylabel):
    bars = ax.bar(labels, means, yerr=stds, capsize=4,
                  color=colors, edgecolor="black", linewidth=0.5)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{mean:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", alpha=0.3)


def plot_comparison(data):
    ensure_output_dir()
    labels = list(data.keys())
    colors = [COLORS[label] for label in labels]
    panels = [("goals", "Buts par épisode"), ("shots", "Tirs par épisode"),
              ("successful_passes", "Passes réussies"), ("lost_balls", "Pertes de balle"),
              ("replans", "Replans par épisode"), ("total_reward", "Récompense cumulée")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (key, title) in zip(axes.flat, panels):
        means, stds = zip(*[mean_std(data[label], key) for label in labels])
        bar_with_error(ax, labels, means, stds, colors, title, "moyenne / épisode")
    fig.suptitle("Comparaison des 4 configurations (moyennes ± écart-type par épisode)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(OUTPUT_DIR, "comparaison_configurations.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  -> graphique : {path}")


# ======================================================================
# Expérience 2 : exploration / exploitation en Q-learning
# ======================================================================
def run_exploration(train_episodes=80, eval_episodes=10, ticks=250, seed=7):
    print(f"\n=== Expérience 2 : exploration/exploitation "
          f"({train_episodes} épisodes d'entraînement + {eval_episodes} d'évaluation) ===")
    settings = {
        "ε = 0": lambda ep: 0.0,
        "ε = 0.2": lambda ep: 0.2,
        "ε : 0.5 → 0.05": decaying_epsilon,
    }
    curves, evals = {}, {}
    for label, epsilon_fn in settings.items():
        # Un seul modèle par réglage : les Q-tables apprises pendant
        # l'entraînement sont celles qui servent ensuite à l'évaluation.
        model = make_model("hybride", seed)
        train_results = run_episodes(model, train_episodes, ticks,
                                     epsilon_fn=epsilon_fn, learn_enabled=True)
        # Évaluation : politique gloutonne (epsilon = 0), apprentissage désactivé.
        eval_results = run_episodes(model, eval_episodes, ticks,
                                    epsilon_fn=lambda ep: 0.0, learn_enabled=False)
        curves[label] = [episode["total_reward"] for episode in train_results]
        evals[label] = eval_results
        print(f"  {label:<14} récompense moyenne (éval) = "
              f"{mean_std(eval_results, 'total_reward')[0]:.1f}")
    plot_exploration(curves, evals)
    return curves, evals


def plot_exploration(curves, evals):
    ensure_output_dir()
    labels = list(curves.keys())
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    # 1. Courbes d'apprentissage (récompense moyenne mobile pendant l'entraînement).
    ax = axes[0]
    for color, label in zip(colors, labels):
        smoothed = moving_average(curves[label], window=10)
        ax.plot(range(len(smoothed)), smoothed, label=label, color=color)
    ax.set_title("Récompense moyenne (entraînement, fenêtre 10)")
    ax.set_xlabel("Épisode")
    ax.set_ylabel("Récompense par épisode")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 2. Évaluation : récompense moyenne et taux de perte de balle.
    ax = axes[1]
    x = np.arange(len(labels))
    width = 0.38
    rewards = [mean_std(evals[label], "total_reward")[0] for label in labels]
    losses = [mean_std(evals[label], "lost_balls")[0] /
              max(mean_std(evals[label], "lost_balls")[0] +
                  mean_std(evals[label], "successful_passes")[0], 1e-9)
              for label in labels]
    ax.bar(x - width / 2, rewards, width, label="récompense moyenne", color="#55A868")
    ax.bar(x + width / 2, [100 * l for l in losses], width,
           label="taux de perte de balle (%)", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Évaluation (ε = 0, sans apprentissage)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # 3. Évaluation : répartition des actions avec le ballon.
    ax = axes[2]
    width = 0.25
    for i, (color, action) in enumerate(zip(["#4C72B0", "#DD8452", "#8172B3"],
                                            ["PASS", "DRIBBLE", "SHOOT"])):
        shares = [100 * mean_action_distribution(evals[label])[action]
                  for label in labels]
        ax.bar(x + (i - 1) * width, shares, width, label=action, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% des actions ballon")
    ax.set_title("Répartition des actions (évaluation)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Q-learning : compromis exploration / exploitation", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(OUTPUT_DIR, "exploration_exploitation.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  -> graphique : {path}")


# ======================================================================
# Expérience 3 : scénarios clés
# ======================================================================
def scenario_belief_revision():
    """Scénario B : information contradictoire (perception vs message ancien)."""
    cases = []
    # Cas 1 : la perception est plus fiable que le message ancien.
    base = BeliefBase()
    base.revise("a3_libre", False, "message:agent:12", tick=5, confidence=0.7)
    base.revise("a3_libre", True, "perception", tick=10, confidence=0.9)
    winner = base.beliefs["a3_libre"]
    cases.append(("Cas 1 : message ancien (0.7)\nvs perception (0.9)",
                  "perception" if winner.source == "perception" else "message",
                  "A3 LIBRE" if winner.value else "A3 MARQUÉ", winner.confidence))
    # Cas 2 : confiances inversées -> le message, même ancien, gagne.
    base = BeliefBase()
    base.revise("a3_libre", False, "message:agent:12", tick=5, confidence=0.9)
    base.revise("a3_libre", True, "perception", tick=10, confidence=0.7)
    winner = base.beliefs["a3_libre"]
    cases.append(("Cas 2 : confiances inversées\nmessage (0.9) vs perception (0.7)",
                  "perception" if winner.source == "perception" else "message",
                  "A3 LIBRE" if winner.value else "A3 MARQUÉ", winner.confidence))
    return cases


def scenario_replanning(seed=3):
    """Scénario C : le coéquipier visé est marqué -> précondition fausse -> replan."""
    model = FootballModel(mode="bdi_plan", seed=seed, capture_traces=True)
    model.kickoff("A")
    for _ in range(30):
        model.step()
    carrier = next(a for a in model.agents if a.team == "A" and a.role == "MID")
    model.ball_owner = carrier                     # on donne le ballon au milieu
    model.ball_pos = carrier.pos
    carrier.current_plan = []
    carrier.replan()
    before = carrier.plan_label()

    # Un adversaire vient marquer le coéquipier visé par la passe.
    targets = [a.target_id for a in carrier.current_plan if a.target_id is not None]
    victim = model.agent_by_id(targets[0]) if targets else carrier.find_best_mate()
    blocked = False
    if victim is not None:
        opponent = min(model.opponents_of(victim), key=lambda o: o.dist(victim.pos))
        opponent.pos = (victim.pos[0] + 1.0, victim.pos[1])
        # On neutralise la tolérance post-CONFIRM (réservée au déroulement normal)
        # pour que le scénario montre bien l'invalidation immédiate.
        carrier.run_confirmed_tick = -99
        blocked = carrier.plan_invalid_or_missing()   # cible de passe marquée
    replans_before = model.metrics.replans
    carrier.replan()
    after = carrier.plan_label()
    return {"before": before, "after": after, "blocked": blocked,
            "victim": f"{victim.team}{victim.unique_id}" if victim else None,
            "replans": model.metrics.replans - replans_before}


def scenario_biased_reward(train_episodes=60, eval_episodes=10, ticks=250,
                           seeds=(7, 11, 23)):
    """Scénario D : récompenser toute passe réussie produit des passes latérales.

    Le Q-learning étant sensible à la graine, on moyenne sur plusieurs graines
    (entraînement + évaluation gloutonne par graine) pour un résultat robuste.
    """
    results = {}
    for label, biased in [("Récompense normale", False),
                          ("Biaisée : toute passe +3", True)]:
        per_seed = {"distribution": [], "lateral_share": [],
                    "successful_passes": [], "lateral_passes": []}
        for seed in seeds:
            model = make_model("hybride", seed, biased=biased)
            run_episodes(model, train_episodes, ticks,
                         epsilon_fn=decaying_epsilon, learn_enabled=True)
            eval_results = run_episodes(model, eval_episodes, ticks,
                                        epsilon_fn=lambda ep: 0.0, learn_enabled=False)
            per_seed["distribution"].append(mean_action_distribution(eval_results))
            for key in ("lateral_share", "successful_passes", "lateral_passes"):
                per_seed[key].append(float(np.mean([e[key] for e in eval_results])))
        results[label] = {
            "distribution": {action: float(np.mean([d[action] for d in per_seed["distribution"]]))
                             for action in ("PASS", "DRIBBLE", "SHOOT")},
            "lateral_share": float(np.mean(per_seed["lateral_share"])),
            "successful_passes": float(np.mean(per_seed["successful_passes"])),
            "lateral_passes": float(np.mean(per_seed["lateral_passes"])),
        }
        r = results[label]
        print(f"  {label}: passes/épisode={r['successful_passes']:.1f} "
              f"dont latérales={r['lateral_passes']:.1f} "
              f"(part latérale={r['lateral_share']:.0%})")
    return results


def run_scenarios():
    print("\n=== Expérience 3 : scénarios clés ===")
    print("  Scénario B (révision de croyance contradictoire)...")
    belief_cases = scenario_belief_revision()
    for title, winner, value, confidence in belief_cases:
        print(f"    {title.replace(chr(10), ' ')} -> croyance retenue : "
              f"{value} (source {winner}, confiance {confidence:.1f})")
    print("  Scénario C (plan devenu impossible -> replanification)...")
    replan = scenario_replanning()
    print(f"    plan avant : {replan['before']}")
    print(f"    coéquipier {replan['victim']} marqué, préconditions invalides : {replan['blocked']}")
    print(f"    plan après : {replan['after']} (replans : {replan['replans']})")
    print("  Scénario D (récompense biaisée -> passes latérales)...")
    biased = scenario_biased_reward()
    plot_scenarios(belief_cases, replan, biased)
    return belief_cases, replan, biased


def plot_scenarios(belief_cases, replan, biased):
    ensure_output_dir()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))

    # (a) Scénario B : croyance retenue selon la confiance des sources.
    ax = axes[0, 0]
    names = [case[0] for case in belief_cases]
    values = [1.0 if case[2] == "A3 LIBRE" else 0.0 for case in belief_cases]
    kept_by_perception = [case[1] == "perception" for case in belief_cases]
    bars = ax.barh(names, values, height=0.55,
                   color=["#55A868" if kept else "#C44E52" for kept in kept_by_perception])
    for bar, case in zip(bars, belief_cases):
        ax.text(0.02, bar.get_y() + bar.get_height() / 2,
                f"{case[2]}  (source retenue : {case[1]}, confiance {case[3]:.1f})",
                fontsize=9, color="white", fontweight="bold", va="center")
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_title("Scénario B : révision d'une information contradictoire\n"
                 "(vert = perception retenue, rouge = message ancien retenu)", fontsize=10)

    # (b) Scénario C : plan avant / après replanification.
    ax = axes[0, 1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    rows = [("avant", replan["before"], "#4C72B0"),
            ("après", replan["after"], "#C44E52")]
    for row, (label, plan, color) in enumerate(rows):
        y = 2.0 - row
        ax.text(0.1, y + 0.4, f"Plan {label} :", fontsize=10, fontweight="bold")
        steps = plan.split(" -> ") if plan else []
        # libellés courts pour tenir dans les boîtes (PASS_FROM_ADV -> FROM_ADV)
        steps = [s.replace("PASS_", "").replace("RUN_INTO_SPACE", "RUN")
                 for s in steps]
        for i, step in enumerate(steps[:4]):   # au plus 4 étapes affichées
            ax.add_patch(plt.Rectangle((0.1 + i * 2.3, y - 0.35), 2.1, 0.6,
                                       facecolor=color, edgecolor="black", alpha=0.85))
            ax.text(0.1 + i * 2.3 + 1.05, y - 0.05, step, ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")
    ax.text(0.1, 0.3, f"Déclencheur : {replan['victim']} marqué -> précondition "
                      f"MATE_FREE fausse -> replan (x{replan['replans']})",
            fontsize=9, style="italic")
    ax.axis("off")
    ax.set_title("Scénario C : replanification (boucle fermée)", fontsize=10)

    # (c) Scénario D : répartition des actions selon la récompense.
    ax = axes[1, 0]
    labels = list(biased.keys())
    x = np.arange(len(labels))
    width = 0.25
    for i, (action, color) in enumerate(zip(["PASS", "DRIBBLE", "SHOOT"],
                                            ["#4C72B0", "#DD8452", "#8172B3"])):
        shares = [100 * biased[label]["distribution"][action] for label in labels]
        ax.bar(x + (i - 1) * width, shares, width, label=action, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% des actions ballon")
    ax.set_title("Scénario D : répartition des actions apprises", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # (d) Scénario D : part de passes latérales.
    ax = axes[1, 1]
    shares = [100 * biased[label]["lateral_share"] for label in labels]
    bars = ax.bar(labels, shares, color=["#55A868", "#C44E52"],
                  edgecolor="black", linewidth=0.5)
    for bar, share in zip(bars, shares):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{share:.0f}%", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("part de passes latérales (%)")
    ax.set_title("Scénario D : effet d'une récompense mal spécifiée\n"
                 "(récompenser toute passe -> jeu latéral)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Résumé des scénarios expérimentaux clés", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(OUTPUT_DIR, "scenarios_cles.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  -> graphique : {path}")


# ======================================================================
# Traces d'explicabilité (console)
# ======================================================================
def print_traces(ticks=200, seed=5):
    """Fait jouer un épisode HYBRIDE et affiche des traces structurées."""
    print(f"\n=== Traces d'explicabilité (épisode HYBRIDE, {ticks} ticks) ===")
    model = FootballModel(mode="hybride", seed=seed, capture_traces=True)
    model.kickoff("A")
    for _ in range(ticks):
        model.step()

    for kind, limit in [("revision", 2), ("intention", 2), ("replan", 2), ("q_update", 2)]:
        for entry in [e for e in model.events if e["event"] == kind][:limit]:
            print(f"\n[tick {entry['tick']}] {entry['agent']} - événement : {entry['event']}")
            for key, value in entry.items():
                if key not in ("tick", "agent", "event"):
                    print(f"    {key}: {value}")

    decisions = [e for e in model.events if e["event"] == "decision"][-4:]
    print("\n--- explain_decision (extrait JSON) ---")
    for entry in decisions:
        agent = model.agent_by_id(int(entry["agent"][1:]))
        print(explanation_to_sentence(agent.explain_decision()))


def explanation_to_sentence(explanation):
    """Lecture naturelle d'une trace (style de l'exemple du sujet)."""
    beliefs = explanation["beliefs"]
    plan = " -> ".join(explanation["plan"]) or "(aucun)"
    return (f"Tick {explanation['tick']} : {explanation['agent']} ({explanation['role']}) "
            f"croit pression={beliefs.get('pressure')}, goal_dist={beliefs.get('goal_dist')}, "
            f"best_mate={beliefs.get('best_mate')}. Désirs={explanation['desires']}, "
            f"intention={explanation['intention']}, plan=[{plan}], "
            f"action={explanation['chosen_action']} (Q={explanation['q_value']}). "
            f"Raison : {explanation['reason']}")
