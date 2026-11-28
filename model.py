"""FootballModel : environnement Mesa et orchestration (socle commun + TP0).

- Terrain continu 105 x 68 (deux buts sur les petits côtés).
- Le ballon est attaché à son porteur (version minimale du sujet) ; il devient
  libre après une interception, un tackle ou un ballon perdu.
- Chaque tick : distribution du courrier -> les agents agissent -> capture
  éventuelle du ballon libre par le joueur le plus proche.
- Toutes les métriques (micro / macro) sont comptées ici, par épisode.
"""

from dataclasses import dataclass

from mesa import Model

from agents import PlayerAgent
from beliefs import BeliefBase


@dataclass
class Metrics:
    """Compteurs réinitialisés à chaque kickoff (un épisode = un kickoff -> fin)."""

    goals_a: int = 0
    goals_b: int = 0
    shots: int = 0
    successful_passes: int = 0
    lost_balls: int = 0
    lateral_passes: int = 0
    forward_passes: int = 0
    replans: int = 0
    messages: int = 0
    belief_revisions: int = 0
    q_updates: int = 0
    total_reward: float = 0.0
    action_PASS: int = 0
    action_DRIBBLE: int = 0
    action_SHOOT: int = 0


class FootballModel(Model):
    """Le match : terrain, ballon, boîte aux lettres, métriques."""

    # Constantes du monde (lues par les agents via self.model.XXX)
    LENGTH = 105          # longueur du terrain (x)
    WIDTH = 68            # largeur du terrain (y)
    GOAL_HALF_Y = 7.0     # demi-largeur du but
    SHOT_DIST = 25.0      # distance max pour envisager un tir
    SURE_SHOT_DIST = 14.0 # distance à partir de laquelle la règle "shoot_if_close" tire
    PRESSURE_DIST = 3.0   # un adversaire plus proche = pression HIGH
    TACKLE_DIST = 2.5     # à cette distance, le porteur peut perdre le ballon
    PROTECT_DIST = 1.5    # contact très proche : la couche réactive protège le ballon
    CAPTURE_DIST = 2.0    # distance pour récupérer un ballon libre

    FORMATION_A = {"GK": (4, 34), "DEF": (25, 34), "MID": (45, 34),
                   "ATT": (65, 22), "ATT2": (65, 46)}
    ROLES = ["GK", "DEF", "MID", "ATT", "ATT2"]

    def __init__(self, mode="reactive", seed=0, biased_pass_reward=False,
                 capture_traces=False, learn_enabled=True, epsilon=0.2):
        super().__init__(rng=seed)   # reproductibilité : un seul générateur pour tout le monde
        self.mode = mode
        self.biased_pass_reward = biased_pass_reward   # scénario D (récompense biaisée)
        self.capture_traces = capture_traces           # journal d'explicabilité
        self.learn_enabled = learn_enabled             # phases entraînement / évaluation
        self.epsilon = epsilon                         # epsilon imposé aux learners

        self.tick = 0
        self.ball_pos = (self.LENGTH / 2, self.WIDTH / 2)
        self.ball_owner = None
        self.mailbox = []                              # messages en attente de livraison
        self.events = []                               # journal d'explicabilité
        self.last_pass_progressed = False
        self.metrics = Metrics()

        self._create_teams()

    # ------------------------------------------------------------------
    # Mise en place des équipes et des engagements (kickoffs)
    # ------------------------------------------------------------------
    def _create_teams(self):
        for team in ("A", "B"):
            for role in self.ROLES:
                fx, fy = self.FORMATION_A[role]
                if team == "B":
                    fx = self.LENGTH - fx              # formation en miroir
                PlayerAgent(self, team, "ATT" if role == "ATT2" else role,
                            self.mode, (float(fx), float(fy)))

    def kickoff(self, team=None, reset_metrics=True):
        """(Re)placement avant un épisode ou après un but.

        `team` = équipe qui donne le coup d'envoi (elle a le ballon au centre).
        reset_metrics=False après un but, pour ne pas perdre les stats de l'épisode.
        """
        # NB : le tick n'est PAS remis à zéro. Il doit rester croissant sur toute
        # la simulation, sinon la révision des croyances (qui compare les ticks)
        # rejetterait toutes les mises à jour après un coup d'envoi.
        if reset_metrics:
            self.metrics = Metrics()
        self.mailbox = []
        self.ball_pos = (self.LENGTH / 2, self.WIDTH / 2)
        for agent in self.agents:
            fx, fy = agent.formation_pos
            agent.pos = (fx + self.random.uniform(-4, 4), fy + self.random.uniform(-4, 4))
            agent.inbox = []
            agent.proposals = []
            agent.current_plan = []
            agent.intention = None
            agent.last_intention = None
            agent.support_run_until = 0
            agent.request_pending = False
            agent.last_requester = None
            agent.marked_informed = False
            agent.last_action = None
            agent.last_reward = 0.0
            agent.beliefs = BeliefBase()   # nouveau contexte : croyances à zéro
        team = team or "A"
        self.ball_owner = next(a for a in self.agents if a.team == team and a.role == "MID")

    # ------------------------------------------------------------------
    # Boucle de simulation
    # ------------------------------------------------------------------
    def step(self):
        self.tick += 1
        self.deliver_mail()
        self.agents.shuffle_do("step")
        self.check_free_ball_capture()

    def deliver_mail(self):
        """Distribue les messages envoyés au tick précédent (délai d'un tick)."""
        for msg in self.mailbox:
            if msg.receiver_id is None:                     # diffusion à l'équipe
                receivers = [a for a in self.agents
                             if a.team == self.agent_by_id(msg.sender_id).team
                             and a.unique_id != msg.sender_id]
            else:
                receivers = [self.agent_by_id(msg.receiver_id)]
            for agent in receivers:
                agent.inbox.append(msg)
        self.mailbox = []

    def check_free_ball_capture(self):
        """Ballon libre : le joueur le plus proche dans un petit rayon le récupère."""
        if self.ball_owner is not None:
            return
        close = [a for a in self.agents if a.dist(self.ball_pos) < self.CAPTURE_DIST]
        if close:
            self.ball_owner = min(close, key=lambda a: a.dist(self.ball_pos))
            self.ball_pos = self.ball_owner.pos

    # ------------------------------------------------------------------
    # Actions physiques sur le ballon (appelées par les agents)
    # ------------------------------------------------------------------
    def try_pass(self, carrier, target):
        """Passe : réussite selon la distance et la ligne de passe, sinon perte."""
        if target is None:
            return self.try_dribble(carrier)
        dist = carrier.dist(target.pos)
        blocked = any(self.dist_point_segment(o.pos, carrier.pos, target.pos) < 3.0
                      for o in self.opponents_of(carrier))
        p_success = max(0.1, 0.95 - 0.006 * dist - (0.35 if blocked else 0.0))
        progressed = target.norm_x() > carrier.norm_x() + 3.0
        if progressed:
            self.count("forward_passes")
        else:
            self.count("lateral_passes")                    # passe latérale ou reculée
        if self.random.random() < p_success:
            self.ball_owner = target
            self.ball_pos = target.pos
            self.last_pass_progressed = progressed
            self.count("successful_passes")
            return "pass_success"
        # Interception : le ballon tombe libre sur la trajectoire.
        self.ball_pos = (carrier.pos[0] + (target.pos[0] - carrier.pos[0]) * 0.8,
                         carrier.pos[1] + (target.pos[1] - carrier.pos[1]) * 0.8)
        self.ball_owner = None
        self.last_pass_progressed = False
        self.count("lost_balls")
        return "lost_pass"

    def try_dribble(self, carrier):
        """Dribble : avance vers le but, risque de perte si un adversaire colle."""
        before_in_shot_zone = carrier.dist_to_goal() < self.SHOT_DIST
        carrier.move_toward(carrier.opponent_goal_pos(), speed=1.2)
        self.ball_pos = carrier.pos
        nearest = min(self.opponents_of(carrier), key=lambda o: carrier.dist(o.pos), default=None)
        if nearest is not None and carrier.dist(nearest.pos) < self.TACKLE_DIST \
                and self.random.random() < 0.08:
            self.ball_owner = None
            self.count("lost_balls")
            return "lost_dribble"
        if not before_in_shot_zone and carrier.dist_to_goal() < self.SHOT_DIST:
            return "entered_shot_zone"
        return "dribble"

    def try_shot(self, shooter):
        """Tir : probabilité de but selon la distance, la pression et le gardien."""
        self.count("shots")
        dist = shooter.dist_to_goal()
        gk = next((a for a in self.opponents_of(shooter) if a.role == "GK"), None)
        gk_block = 0.15 if gk is not None and abs(gk.pos[1] - shooter.pos[1]) < 9 and dist > 8 else 0.0
        p_goal = max(0.05, 0.9 - 0.035 * dist
                     - (0.15 if shooter.is_under_strong_pressure() else 0.0) - gk_block)
        if self.random.random() < p_goal:
            self.score_goal(shooter)
            return "goal"
        # Tir raté / arrêté : dégagement, le ballon devient libre près du but
        # (cela évite les boucles tir -> arrêt -> tir à répétition).
        self.ball_owner = None
        gx = shooter.opponent_goal_pos()[0]
        clear_x = gx - 15 if shooter.team == "A" else gx + 15
        self.ball_pos = (clear_x, self.random.uniform(15, self.WIDTH - 15))
        return "shot_missed_far" if dist > 20 else "shot_saved"

    def score_goal(self, scorer):
        """But marqué : comptage puis coup d'envoi pour l'équipe qui a encaissé."""
        if scorer.team == "A":
            self.metrics.goals_a += 1
        else:
            self.metrics.goals_b += 1
        self.kickoff(team="B" if scorer.team == "A" else "A", reset_metrics=False)

    # ------------------------------------------------------------------
    # Communication, métriques, journal
    # ------------------------------------------------------------------
    def send(self, msg):
        """Dépose un message dans la boîte aux lettres (livré au tick suivant)."""
        self.mailbox.append(msg)

    def count(self, key):
        setattr(self.metrics, key, getattr(self.metrics, key) + 1)

    def count_action(self, action):
        if action in ("PASS", "DRIBBLE", "SHOOT"):
            self.count("action_" + action)

    def add_reward(self, reward):
        self.metrics.total_reward += reward

    def log_event(self, agent, kind, **kwargs):
        """Journal d'explicabilité (activé seulement pour les démos)."""
        if self.capture_traces:
            entry = {"tick": self.tick, "agent": f"{agent.team}{agent.unique_id}",
                     "event": kind}
            entry.update(kwargs)
            self.events.append(entry)

    def episode_metrics(self):
        """Bilan de l'épisode courant (dict plat pour les graphiques)."""
        m = self.metrics
        actions = m.action_PASS + m.action_DRIBBLE + m.action_SHOOT
        return {
            "goals": m.goals_a + m.goals_b,
            "shots": m.shots,
            "successful_passes": m.successful_passes,
            "lost_balls": m.lost_balls,
            "forward_passes": m.forward_passes,
            "lateral_passes": m.lateral_passes,
            "lateral_share": m.lateral_passes / max(m.lateral_passes + m.forward_passes, 1),
            "replans": m.replans,
            "messages": m.messages,
            "total_reward": m.total_reward,
            "belief_revisions": sum(a.beliefs.revisions for a in self.agents),
            "q_updates": m.q_updates,
            "action_distribution": {
                "PASS": m.action_PASS / max(actions, 1),
                "DRIBBLE": m.action_DRIBBLE / max(actions, 1),
                "SHOOT": m.action_SHOOT / max(actions, 1),
            },
        }

    def reset_revisions_counter(self):
        """Remet à zéro le compteur de révisions (pour les scénarios ciblés)."""
        for agent in self.agents:
            agent.beliefs.revisions = 0

    # ------------------------------------------------------------------
    # Petits utilitaires d'accès
    # ------------------------------------------------------------------
    def has_ball(self, agent):
        return self.ball_owner is agent

    def team_has_ball(self, team):
        return self.ball_owner is not None and self.ball_owner.team == team

    def mates_of(self, agent):
        return [a for a in self.agents if a.team == agent.team and a is not agent]

    def opponents_of(self, agent):
        return [a for a in self.agents if a.team != agent.team]

    def agent_by_id(self, unique_id):
        return next(a for a in self.agents if a.unique_id == unique_id)

    def on_pitch(self, pos):
        x, y = pos
        return 0 <= x <= self.LENGTH and 0 <= y <= self.WIDTH

    @staticmethod
    def dist_point_segment(p, a, b):
        """Distance du point p au segment [a, b] (pour tester une ligne de passe)."""
        ax, ay = a; bx, by = b; px, py = p
        abx, aby = bx - ax, by - ay
        norm = abx * abx + aby * aby
        t = 0.0 if norm == 0 else max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / norm))
        return ((px - (ax + t * abx)) ** 2 + (py - (ay + t * aby)) ** 2) ** 0.5
