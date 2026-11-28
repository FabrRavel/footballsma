# Football multi-agent (SMA, Python + Mesa)

Projet de Master 2 SMA : simulation de football 5 contre 5 sur un terrain 105 x 68,
implémentant la progression pédagogique des TP0 à TP6 du sujet :

| TP | Notion | Où dans le code |
|----|--------|-----------------|
| TP0 | Environnement + agent **réactif** (règles simples, subsumption) | `model.py`, `agents.py` (`rule_action`) |
| TP1 | **Perception locale** (rayon limité) et croyances `source / confiance / tick` | `agents.py` (`perceive`, `revise_beliefs_from`), `beliefs.py` |
| TP2 | **Révision de croyances** : confiance d'abord, récence à confiance égale | `beliefs.py` (`BeliefBase.revise`) |
| TP3 | **BDI** : désirs, intentions (engagement simple), utilité | `agents.py` (`generate_desires`, `deliberate_bdi`) |
| TP3+ | **Planification symbolique** (propositions + BFS) et **replanification** en boucle fermée | `planning.py`, `agents.py` (`plan_invalid_or_missing`, `replan`) |
| TP4 | **Messages** INFORM / REQUEST / PROPOSE / CONFIRM (délai d'un tick) | `messages.py`, `model.py` (`send`, `deliver_mail`) |
| TP5 | **Q-learning tabulaire** (α=0.5, γ=0.9, ε-greedy) et orchestrateur **hybride** | `learning.py`, `agents.py` (`rl_state`, `choose_action`) |
| TP6 | **Explicabilité** : journal structuré + phrases en langage naturel | `agents.py` (`explain_decision`), `experiments.py` (`print_traces`) |

Un seul type d'agent (`PlayerAgent`) avec 4 **modes cumulatifs** :
`reactive` -> `bdi` -> `bdi_plan` -> `hybride`. C'est le même socle, on ajoute
une couche à chaque TP, comme demandé dans le sujet.

## Organisation des fichiers

```
football_sma/
├── main.py          # point d'entrée unique : lance les expériences + graphiques
├── model.py         # terrain, physique du ballon (passe/dribble/tir), métriques
├── agents.py        # PlayerAgent : orchestrateur perception -> action (4 modes)
├── beliefs.py       # croyances (valeur, source, tick, confiance) + révision
├── planning.py      # propositions symboliques, catalogue d'actions, BFS, plans
├── messages.py      # messages asynchrones (performative INFORM/REQUEST/...)
├── learning.py      # Q-learning tabulaire (ε-greedy, tie-break aléatoire)
├── experiments.py   # expériences + génération des PNG dans outputs/
├── visualize.py     # match en direct : animation matplotlib (fenêtre ou GIF)
├── README.md
└── outputs/         # graphiques générés (créé automatiquement)
```

## Installation et exécution

Sur Ubuntu/Debian récents (Python « externally-managed », PEP 668), créez d'abord
un environnement virtuel :

```bash
python3 -m venv .venv             # au besoin : sudo apt install python3-full
source .venv/bin/activate         # à refaire à chaque nouvelle session
pip install mesa matplotlib numpy
```

Sinon, l'installation directe suffit :

```bash
pip install mesa matplotlib numpy

python main.py                    # tout : 3 graphiques + traces console (~2-4 min)
python main.py --only comparaison # une seule expérience
python main.py --only exploration,scenarios
python main.py --episodes 10 --ticks 200   # exécution rapide pour tester

## Voir un match en direct

```bash
python main.py --live                        # fenêtre matplotlib (mode hybride)
python main.py --live --mode bdi_plan        # regarder une autre configuration
python main.py --live --gif outputs/match.gif   # enregistre l'animation en GIF
```

La fenêtre montre le terrain, les joueurs (bleu = équipe A, rouge = équipe B,
étiquette = rôle), le ballon collé au porteur et le score en titre. Sur un serveur
sans écran (ou pour un rapport), utilise `--gif` : le fichier est écrit dans
`outputs/`.
```

Graphiques produits dans `outputs/` :

1. **`comparaison_configurations.png`** — les 4 configurations sur ≥ 30 épisodes
   (mêmes graines) : buts/tirs, passes réussies/pertes de balle, replans/récompense.
   NB : les 30 épisodes HYBRIDE incluent sa phase d'apprentissage : il part donc
   "derrière" puis rattrape BDI+PLAN ; l'évaluation pure du Q-learning est
   illustrée par l'expérience 2.
2. **`exploration_exploitation.png`** — Q-learning avec ε = 0, ε = 0.2 et
   ε décroissant 0.5 -> 0.05 : courbes d'apprentissage, récompense/taux de perte
   en évaluation gloutonne, répartition PASS/DRIBBLE/SHOOT.
   Attendu : ε = 0 n'apprend rien, ε = 0.2 apprend mal, ε décroissant apprend
   le mieux (compromis exploration/exploitation).
3. **`scenarios_cles.png`** — 4 panneaux : révision de croyance contradictoire
   (confiance vs récence), replanification après obstacle (plan avec cibles de
   passe avant/après), et effet d'une récompense biaisée (toute passe +3) qui
   produit du jeu latéral.

## Design (volontairement simple)

- **Perception locale** : chaque agent ne voit qu'un rayon limité autour de lui ;
  le reste passe par les croyances et les messages.
- **Croyances** : `revise()` accepte une info si elle est plus fiable, ou à
  confiance égale si plus récente (comparaison des ticks). Une passe non
  progressive ne vaut rien, une progressive vaut +3 : la récompense guide le jeu.
- **BDI** : désirs = liste ordonnée (marquer, avancer, conserver...) ; l'intention
  est conservée tant qu'elle reste possible et non atteinte (engagement simple).
- **Planification** : propositions (`HAS_BALL`, `BALL_MID`, `MATE_FREE`,
  `SHOT_RANGE`, `SHOT_CREATED`), actions avec préconditions/effets, plan par BFS
  (plus court plan). Boucle fermée : si la cible d'une passe planifiée devient
  marquée (INFORM d'un coéquipier ou observation), le plan est invalidé et
  l'agent replanifie. `RUN_INTO_SPACE` est exécutée par un coéquipier via
  REQUEST -> CONFIRM (protocole TP4), avec timeout de 10 ticks.
- **Q-learning** : état `(zone, pression, possession, coéquipier_libre, portée_tir)`,
  récompenses du sujet (but +20, passe progressive +3, zone de tir +2, perte −6,
  tir lointain manqué −3). Récompense normale : seule la passe progressive est
  récompensée ; variante biaisée : toute passe réussie vaut +3.
- **Explicabilité** : chaque décision notable est journalisée puis rendue en
  phrases naturelles par `explain_decision` / `explanation_to_sentence`.

## Reproductibilité

Toutes les expériences passent par des graines explicites (`--seed`, graines
fixes pour les scénarios). Le Q-learning étant sensible à la graine, le scénario D
moyenne sur 3 graines ; les barres d'erreur des graphiques montrent l'écart-type.
