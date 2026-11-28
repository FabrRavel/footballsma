"""Point d'entrée unique du projet de football multi-agent.

Utilisation :
    python main.py                          # toutes les expériences + graphiques
    python main.py --only comparaison       # une seule expérience
    python main.py --only exploration,scenarios
    python main.py --episodes 10 --ticks 200   (exécution rapide pour tester)

Les graphiques PNG sont écrits dans le dossier outputs/.
"""

import argparse

from experiments import (print_traces, run_comparison, run_exploration,
                         run_scenarios)


def main():
    parser = argparse.ArgumentParser(description="Football multi-agent (SMA / Mesa)")
    parser.add_argument("--live", action="store_true",
                        help="regarder un match en direct (fenêtre matplotlib)")
    parser.add_argument("--mode", default="hybride",
                        choices=("reactive", "bdi", "bdi_plan", "hybride"),
                        help="configuration des agents (pour --live)")
    parser.add_argument("--gif", metavar="FICHIER", default=None,
                        help="avec --live : enregistrer l'animation en GIF")
    parser.add_argument("--live-ticks", type=int, default=600,
                        help="durée du match en direct (ticks)")
    parser.add_argument("--only", default="all",
                        help="comparaison, exploration, scenarios, traces, all "
                             "(séparer par des virgules)")
    parser.add_argument("--episodes", type=int, default=30,
                        help="épisodes par configuration (expérience 1)")
    parser.add_argument("--ticks", type=int, default=300,
                        help="ticks par épisode")
    parser.add_argument("--train-episodes", type=int, default=80,
                        help="épisodes d'entraînement Q-learning (expérience 2)")
    parser.add_argument("--seed", type=int, default=42, help="graine aléatoire")
    args = parser.parse_args()

    if args.live:
        from visualize import watch_match
        watch_match(mode=args.mode, seed=args.seed, ticks=args.live_ticks,
                    save_gif=args.gif)
        return

    chosen = ["comparaison", "exploration", "scenarios", "traces"] \
        if args.only == "all" else [part.strip() for part in args.only.split(",")]

    if "comparaison" in chosen:
        run_comparison(episodes=args.episodes, ticks=args.ticks, seed=args.seed)
    if "exploration" in chosen:
        run_exploration(train_episodes=args.train_episodes, ticks=args.ticks,
                        seed=args.seed)
    if "scenarios" in chosen:
        run_scenarios()
    if "traces" in chosen:
        print_traces(ticks=args.ticks, seed=args.seed)

    print("\nTerminé. Graphiques disponibles dans le dossier outputs/.")


if __name__ == "__main__":
    main()
