"""PlayerAgent : un seul agent, quatre modes cumulatifs (TP0 -> TP6).

mode = "reactive" : automate CHASE/ATTACK/SUPPORT/DEFEND + règles simples (TP0/TP1)
mode = "bdi"      : + croyances révisables, désirs, intentions (engagement simple) (TP2)
mode = "bdi_plan" : + planification symbolique (BFS) et replanification (TP3)
mode = "hybride"  : + communication (INFORM/REQUEST/PROPOSE/CONFIRM) et Q-learning (TP4/TP5/TP6)

La méthode step() orchestre toujours les mêmes modules, dans l'ordre du
squelette d'intégration (Annexe A du sujet) ; les modes simples court-circuitent
simplement les couches qu'ils n'ont pas encore.
"""

from mesa import Agent

from beliefs import BeliefBase
from learning import QLearner
from messages import Message
from planning import ACTIONS, applicable, plan_for, symbolic_state


class PlayerAgent(Agent):
    """Un joueur de football avec une architecture d'agent paramétrable."""

    def __init__(self, model, team, role, mode, formation_pos):
        super().__init__(model)
        self.team = team                 # "A" (attaque à droite) ou "B" (attaque à gauche)
        self.role = role                 # "GK", "DEF", "MID", "ATT"
        self.mode = mode                 # "reactive", "bdi", "bdi_plan", "hybride"
        self.formation_pos = formation_pos
        self.pos = formation_pos         # position (x, y) continue sur le terrain

        # --- BDI ---
        self.beliefs = BeliefBase()
        self.desires = []
        self.intention = None
        self.last_intention = None       # pour détecter un changement d'intention

        # --- Planification ---
        self.current_plan = []           # liste de PlannedAction

        # --- Communication ---
        self.inbox = []                  # messages reçus, vidés à chaque tick
        self.request_pending = False     # REQUEST déjà envoyé, CONFIRM pas encore reçu
        self.request_tick = 0            # tick d'envoi du REQUEST (gestion du timeout)
        self.last_requester = None       # coéquipier qui m'a demandé une course
        self.marked_informed = False     # ai-je déjà annoncé mon état (marqué/libre) ?
        self.proposals = []              # PROPOSE reçus ("je peux recevoir")

        self.run_confirmed_tick = -99    # tick du dernier CONFIRM reçu

        # --- Explicabilité / apprentissage ---
        self.last_action = None
        self.last_reward = 0.0
        self.last_decision_reason = ""
        self.learner = QLearner(actions=["PASS", "DRIBBLE", "SHOOT"],
                                seed=self.model.random.randrange(10 ** 6))

    # ==================================================================
    # 1. PERCEPTION (locale uniquement)
    # ==================================================================
    def perceive(self):
        """Observe localement l'environnement : ballon, porteur, adversaires."""
        return {
            "ball_pos": self.model.ball_pos,
            "ball_owner": self.model.ball_owner,
            "nearest_opponent_dist": self.dist_to_nearest_opponent(),
        }

    # ==================================================================
    # 2. RÉVISION DES CROYANCES
    # ==================================================================
    def revise_beliefs_from(self, percept):
        """Met à jour les croyances : perception directe puis déductions."""
        tick = self.model.tick
        owner = percept["ball_owner"]
        self.beliefs.revise("ball_pos", percept["ball_pos"], "perception", tick, 1.0)
        self.beliefs.revise("ball_owner_id", owner.unique_id if owner else None,
                            "perception", tick, 1.0)
        # Déductions locales (confiance un peu moindre que la perception directe).
        self.beliefs.revise("goal_dist", round(self.dist_to_goal(), 1), "deduction", tick, 0.9)
        pressure = "HIGH" if percept["nearest_opponent_dist"] < self.model.PRESSURE_DIST else "LOW"
        self.beliefs.revise("pressure", pressure, "deduction", tick, 0.8)
        best_mate = self.find_best_mate()
        self.beliefs.revise("best_mate", best_mate.unique_id if best_mate else None,
                            "deduction", tick, 0.7)

    def process_messages(self):
        """Intègre les messages reçus dans les croyances / intentions / plans (TP4)."""
        for msg in self.inbox:
            self.model.count("messages")
            if msg.performative == "INFORM":
                # Un coéquipier partage une information : révision avec sa confiance.
                self.beliefs.revise(msg.content, msg.payload.get("value"),
                                    f"message:agent:{msg.sender_id}", msg.tick,
                                    msg.payload.get("confidence", 0.7))
                self.model.log_event(self, "revision", key=msg.content,
                                     value=msg.payload.get("value"),
                                     source=f"message:agent:{msg.sender_id}")
            elif msg.performative == "REQUEST":
                # Demande d'une course en profondeur : refusée seulement au contact
                # d'un adversaire (précondition réellement impossible), sinon acceptée.
                self.last_requester = msg.sender_id
                if self.dist_to_nearest_opponent() >= self.model.PROTECT_DIST:
                    self.support_run_until = self.model.tick + 6
                    self.model.send(Message(self.unique_id, msg.sender_id, "CONFIRM",
                                            "RUN_INTO_SPACE",
                                            {"run_until": self.support_run_until},
                                            self.model.tick))
            elif msg.performative == "CONFIRM":
                # Engagement coordonné : je peux prévoir la passe vers ce coéquipier.
                self.beliefs.revise("run_confirmed", msg.sender_id, "message:agent",
                                    self.model.tick, 0.8)
                self.run_confirmed_tick = self.model.tick
            elif msg.performative == "PROPOSE":
                # Un coéquipier se propose comme option de passe (contenu social).
                self.proposals.append((msg.sender_id, self.model.tick))
        self.inbox = []

    def inform_marking(self):
        """TP4 : prévenir le coéquipier qui compte sur moi quand je suis marqué
        (au contact d'un adversaire), et quand je redeviens libre -> ses
        croyances et son plan seront révisés."""
        if self.mode != "hybride":
            return
        pressed = self.dist_to_nearest_opponent() < self.model.PROTECT_DIST
        if pressed != self.marked_informed:
            self.marked_informed = pressed
            if self.last_requester is not None:
                self.model.send(Message(self.unique_id, self.last_requester, "INFORM",
                                        "mate_marked", {"value": pressed,
                                                        "confidence": 0.9},
                                        self.model.tick))

    # ==================================================================
    # 3. COUCHE RÉACTIVE (subsomption : elle peut inhiber la délibération)
    # ==================================================================
    def reactive_layer(self):
        """Urgences qui dominent tout le reste, sinon None."""
        if self.model.ball_owner is None and self.dist(self.model.ball_pos) < 6.0:
            return ("INTERCEPT", None, "ballon libre tout proche : j'y vais")
        if self.model.has_ball(self) and self.dist_to_nearest_opponent() < self.model.PROTECT_DIST:
            return ("PROTECT_BALL", None, "adversaire au contact : je protège le ballon")
        return None

    # ==================================================================
    # 4. DÉLIBÉRATION BDI : désirs puis intention (engagement simple)
    # ==================================================================
    def generate_desires(self):
        """Désirs candidats selon les croyances (Listing 9 du sujet)."""
        if self.model.has_ball(self):
            return ["SCORE", "KEEP_POSSESSION", "PROGRESS"]
        owner = self.model.ball_owner
        if owner is None:
            return ["RECOVER_BALL"]
        if owner.team == self.team:
            return ["OFFER_SUPPORT", "CREATE_SPACE"]
        return ["RECOVER_BALL", "PROTECT_GOAL"]

    def intention_possible(self, intention):
        """Engagement SIMPLE : on garde l'intention tant qu'elle reste possible."""
        has_ball = self.model.has_ball(self)
        owner = self.model.ball_owner
        checks = {
            "SCORE": has_ball,
            "PROGRESS": has_ball,
            "KEEP_POSSESSION": has_ball,
            "RECOVER_BALL": owner is None or owner.team != self.team,
            "OFFER_SUPPORT": owner is not None and owner.team == self.team and not has_ball,
            "CREATE_SPACE": owner is not None and owner.team == self.team and not has_ball,
            "PROTECT_GOAL": owner is not None and owner.team != self.team,
        }
        return checks.get(intention, False)

    def intention_achieved(self, intention):
        """L'intention est atteinte : on la lâche pour en choisir une autre."""
        if intention == "SCORE" and self.beliefs.value("goal_dist", 999) < self.model.SHOT_DIST:
            return True   # en zone de tir : l'intention devient exécution du tir
        if intention == "PROTECT_GOAL" and self.dist(self.own_goal_pos()) < 12:
            return True
        return False

    def utility(self, desire):
        """Utilité simple d'un désir dans le contexte courant (délibération)."""
        if desire == "SCORE":
            return 5 if self.beliefs.value("goal_dist", 999) < 30 else 2
        if desire in ("RECOVER_BALL", "PROTECT_GOAL"):
            return 4
        if desire == "PROGRESS":
            return 3
        if desire == "KEEP_POSSESSION":
            return 2 + (2 if self.beliefs.value("pressure") == "HIGH" else 0)
        return 2  # OFFER_SUPPORT / CREATE_SPACE

    def deliberate_bdi(self):
        """Choisit / maintient l'intention (Listing 10 du sujet)."""
        if self.intention is not None and self.intention_possible(self.intention) \
                and not self.intention_achieved(self.intention):
            return self.intention                      # engagement : on maintient
        options = self.generate_desires()
        self.intention = max(options, key=self.utility) if options else "HOLD_POSITION"
        return self.intention

    # ==================================================================
    # 5. PLANIFICATION (boucle fermée + replanification)
    # ==================================================================
    def plan_invalid_or_missing(self):
        """Plan invalide si vide, si la prochaine action n'est plus applicable
        selon les croyances courantes, ou si un coéquipier vient d'annoncer
        (INFORM) qu'il est marqué : la précondition MATE_FREE est devenue fausse."""
        if self.beliefs.value("mate_marked") is True:
            return True
        if not self.current_plan:
            return True
        nxt = self.current_plan[0]
        if nxt.name == "RUN_INTO_SPACE":
            return False               # en attente d'un CONFIRM : plan valide, en pause
        # La cible *précise* de la passe planifiée est-elle devenue marquée ?
        # (l'applicabilité ensembliste MATE_FREE ne suffit pas : un AUTRE
        # coéquipier libre masquerait le problème)
        if nxt.name.startswith("PASS") and nxt.target_id is not None:
            if self.is_mate_marked(self.model.agent_by_id(nxt.target_id)):
                return True
        schema = next(a for a in ACTIONS if a.name == nxt.name)
        if not applicable(schema, symbolic_state(self)):
            # Tolérance : juste après un CONFIRM, on laisse le coéquipier arriver
            # en position (sa course est en cours) avant de déclarer le plan invalide.
            if nxt.name.startswith("PASS") and self.model.tick - self.run_confirmed_tick < 8:
                return False
            return True
        return False

    def plan_label(self):
        """Plan lisible pour les traces : 'PASS_FORWARD->A5 -> SHOOT' par exemple."""
        parts = []
        for step in self.current_plan:
            label = step.name
            if step.target_id is not None:
                target = self.model.agent_by_id(step.target_id)
                label += f"->{target.team}{target.unique_id}"
            parts.append(label)
        return " -> ".join(parts) or "(vide)"

    def replan(self):
        """Replanifie depuis l'état symbolique courant."""
        had_plan = bool(self.current_plan)
        self.current_plan = plan_for(self)
        self.request_pending = False
        if had_plan:                   # on ne compte pas la planification initiale
            self.model.count("replans")
        self.model.log_event(self, "replan", plan=self.plan_label())

    def pop_completed_plan_steps(self):
        """Avance dans le plan : une étape est consommée quand ses EFFETS sont
        observés dans les croyances (ex. BALL_ADV vrai après le dribble),
        et non simplement parce que l'action a été tentée."""
        while self.current_plan:
            step = self.current_plan[0]
            if step.name == "RUN_INTO_SPACE":
                break                       # consommée séparément (après CONFIRM)
            schema = next(a for a in ACTIONS if a.name == step.name)
            if schema.add_effects <= symbolic_state(self):
                self.current_plan.pop(0)
            else:
                break

    # ==================================================================
    # 6. CHOIX DE L'ACTION (règles ou Q-learning parmi les candidates)
    # ==================================================================
    def available_actions_from_plan(self):
        """Actions concrètes candidates pour le porteur (mode HYBRIDE).

        Le plan indique l'action privilégiée, mais le Q-learning peut choisir
        parmi toutes les actions faisables dans la situation courante.
        """
        candidates = []
        if self.find_best_mate() is not None:         # quelqu'un à qui passer
            candidates.append("PASS")
        candidates.append("DRIBBLE")
        if self.beliefs.value("goal_dist", 999) < self.model.SHOT_DIST:
            candidates.append("SHOOT")          # explorables jusqu'à 25 m ; le -3 du
        return candidates or ["DRIBBLE"]         # tir lointain apprend à s'approcher

    def choose_action(self):
        """Choisit l'action concrète selon le mode (règles ou politique apprise)."""
        if self.mode == "bdi":
            return self.rule_action()
        if self.mode == "bdi_plan":
            # Boucle fermée : on suit la prochaine action du plan encore applicable.
            names = [a.name for a in self.current_plan]
            label = "plan : " + self.plan_label()
            if names and names[0].startswith("PASS") and \
                    (self.find_advanced_mate() is not None or self.find_best_mate() is not None):
                return "PASS", label
            if names and names[0] == "SHOOT":
                return "SHOOT", label
            return "DRIBBLE", label
        # HYBRIDE : le plan propose des candidates, le Q-learning arbitre.
        candidates = self.available_actions_from_plan()
        state = self.rl_state()
        action = self.learner.choose(state, candidates)
        q = self.learner.q[(state, action)]
        return action, f"Q-learning Q={q:.2f} parmi {candidates}"

    def rule_action(self):
        """Action à règles de production pour le porteur (TP1 : priorité aux règles).
        On ne tire que de près (comme la règle shoot_if_close du sujet, < 10 m
        ici élargie à 14 m), sinon la conversion des tirs est trop faible."""
        if self.beliefs.value("goal_dist", 999) < self.model.SURE_SHOT_DIST:
            return "SHOOT", "règle shoot_if_close"
        if self.beliefs.value("pressure") == "HIGH" and self.find_best_mate() is not None:
            return "PASS", "règle pass_if_pressed"
        return "DRIBBLE", "règle dribble_forward"

    # ==================================================================
    # 7. EXÉCUTION
    # ==================================================================
    def execute(self, action, target=None, reason=""):
        """Exécute l'action retenue (action sur le ballon ou déplacement)."""
        if action == "PASS":
            result = self.model.try_pass(self, target)
        elif action == "DRIBBLE":
            result = self.model.try_dribble(self)
        elif action == "SHOOT":
            result = self.model.try_shot(self)
        elif action == "INTERCEPT":
            self.move_toward(self.model.ball_pos)
            result = "moved"
        elif action == "PROTECT_BALL":
            self.move_away_from_pressure()
            result = "moved"
        else:
            self.execute_off_ball_behavior()
            result = "moved"
        self.last_action = action
        self.last_decision_reason = reason
        return result

    def execute_off_ball_behavior(self):
        """Comportement sans ballon : automate (TP0) + courses confirmées (TP4)."""
        if self.model.tick < self.support_run_until:
            self.move_toward(self.advance_target())       # engagement pris via CONFIRM
            return
        if self.mode == "reactive":
            state = self.transition_state()               # automate du TP0
            if state == "CHASE":
                self.move_toward(self.model.ball_pos)
            elif state == "SUPPORT":
                self.move_toward(self.support_position())
            elif self.dist(self.model.ball_pos) < 25 and self.role != "GK":
                if self.dist(self.model.ball_pos) > 2.0:  # pressing sans se coller
                    self.move_toward(self.model.ball_pos)
            else:
                self.move_toward(self.defensive_position())
            return
        owner = self.model.ball_owner
        owner = self.model.ball_owner
        if owner is None:
            self.move_toward(self.model.ball_pos)
        elif owner.team == self.team:
            self.move_toward(self.support_position())
        elif self.dist(self.model.ball_pos) < 25 and self.role != "GK":
            if self.dist(self.model.ball_pos) > 2.0:    # pressing : on approche sans se coller
                self.move_toward(self.model.ball_pos)
        else:
            self.move_toward(self.defensive_position())

    def transition_state(self):
        """Automate comportemental du TP0 (utilisé par le mode réactif)."""
        if self.model.has_ball(self):
            return "ATTACK"
        if self.model.ball_owner is None:
            return "CHASE"
        return "SUPPORT" if self.model.ball_owner.team == self.team else "DEFEND"

    # ==================================================================
    # 8. RÉCOMPENSE + APPRENTISSAGE (TP5, mode hybride)
    # ==================================================================
    def rl_state(self):
        """État discret : (zone, pression, possession, coéquipier libre, zone de tir).
        La discrétisation perd la position exacte : c'est voulu (TP5)."""
        return (self.zone_label(), self.beliefs.value("pressure", "LOW"),
                self.model.has_ball(self), self.find_best_mate() is not None,
                self.dist_to_goal() < self.model.SURE_SHOT_DIST)

    def compute_reward(self, result, entered_shot_zone=False):
        """Récompense pédagogique (tableau du TP5)."""
        if result == "goal":
            return 20.0
        if result == "pass_success":
            if self.model.biased_pass_reward:
                return 3.0     # scénario D : toute passe réussie est récompensée
            return 3.0 if self.model.last_pass_progressed else 0.0
        if result in ("lost_pass", "lost_dribble"):
            return -6.0
        if result == "shot_missed_far":
            return -3.0
        return 2.0 if entered_shot_zone else 0.0

    def learn(self, before_state, action_name, reward, after_state):
        """Mise à jour de la table Q (mode hybride uniquement, avec le ballon)."""
        self.learner.update(before_state, action_name, reward, after_state)
        self.model.count("q_updates")
        self.model.log_event(self, "q_update", action=action_name, reward=round(reward, 1),
                             state=before_state)

    # ==================================================================
    # ORCHESTRATEUR (squelette Annexe A du sujet)
    # ==================================================================
    def step(self):
        percept = self.perceive()                       # 1. Observer
        self.revise_beliefs_from(percept)               # 2. Réviser les croyances
        self.process_messages()                         # 3. Intégrer les messages
        self.inform_marking()                           # 3bis. Prévenir si je suis marqué

        if self.mode == "reactive":
            # TP0 : avec le ballon -> règles simples ; sinon -> automate.
            if self.model.has_ball(self):
                action, reason = self.rule_action()
            else:
                action, reason = "MOVE", "automate : " + self.transition_state()
            self.execute(action, self.find_best_mate(), reason)
            self.model.count_action(action)
            self.model.log_event(self, "decision", action=action, reason=reason)
            return

        urgent = self.reactive_layer()                  # 4. Couche réactive
        if urgent is not None:
            name, _, reason = urgent
            self.execute(name, None, "réactif : " + reason)
            self.model.log_event(self, "decision", action=name, reason="réactif inhibe : " + reason)
            return

        self.desires = self.generate_desires()          # 5. BDI : désirs
        self.deliberate_bdi()                           #    + intention (engagement simple)
        if self.intention != self.last_intention:
            self.model.log_event(self, "intention", intention=self.intention,
                                 previous=self.last_intention, desires=list(self.desires))
            self.last_intention = self.intention

        if self.mode in ("bdi_plan", "hybride") and \
                self.intention in ("SCORE", "PROGRESS", "KEEP_POSSESSION"):
            if self.plan_invalid_or_missing():          # 6. Planification / replan
                self.replan()
            # RUN_INTO_SPACE est exécutée par un coéquipier : protocole REQUEST/CONFIRM.
            if self.current_plan and self.current_plan[0].name == "RUN_INTO_SPACE":
                target_id = self.current_plan[0].target_id
                if self.beliefs.value("run_confirmed") != target_id:
                    if self.request_pending and self.model.tick - self.request_tick > 10:
                        self.replan()               # pas de réponse : on replannifie
                    elif not self.request_pending:  # un seul REQUEST, puis on attend
                        self.model.send(Message(self.unique_id, target_id, "REQUEST",
                                                "RUN_INTO_SPACE", {}, self.model.tick))
                        self.request_pending = True
                        self.request_tick = self.model.tick
                    self.execute("MOVE", None, "j'attends la confirmation de la course")
                    return
                self.current_plan.pop(0)            # course confirmée : étape suivante

        has_ball = self.model.has_ball(self)
        before_shot_zone = has_ball and self.dist_to_goal() < self.model.SURE_SHOT_DIST
        if has_ball:
            action, reason = self.choose_action()       # 7-8. candidates + choix
            target = self.pass_target() if action == "PASS" else None
            if action == "PASS" and target is None:
                action, reason = "DRIBBLE", "personne à qui passer : " + reason
        else:
            action, reason = "MOVE", "sans ballon : " + str(self.intention)
            target = None

        before_state = self.rl_state()                  # 9. État avant action
        result = self.execute(action, target, reason)   # 10. Exécution
        self.pop_completed_plan_steps()
        self.model.count_action(action)
        self.model.log_event(self, "decision", action=action, reason=reason,
                             intention=self.intention)

        if self.mode == "hybride" and has_ball:
            entered_shot_zone = (not before_shot_zone
                                 and self.dist_to_goal() < self.model.SURE_SHOT_DIST)
            after_state = self.rl_state()               # 11. État après action
            reward = self.compute_reward(result, entered_shot_zone)  # 12. Récompense
            self.last_reward = reward
            self.model.add_reward(reward)
            if self.model.learn_enabled:                # 13. Apprentissage
                self.learn(before_state, action, reward, after_state)

    # ==================================================================
    # JOURNAL D'EXPLICABILÉ (Annexe B)
    # ==================================================================
    def explain_decision(self):
        """Trace structurée de la dernière décision (Listing 22 du sujet)."""
        action_name = self.last_action
        q_value = None
        if action_name in ("PASS", "DRIBBLE", "SHOOT"):
            q_value = round(self.learner.q[(self.rl_state(), action_name)], 2)
        return {
            "tick": self.model.tick,
            "agent": f"{self.team}{self.unique_id}",
            "role": self.role,
            "beliefs": self.beliefs.compact(),
            "desires": list(self.desires),
            "intention": self.intention,
            "plan": [a.name for a in self.current_plan],
            "chosen_action": action_name,
            "q_value": q_value,
            "reason": self.last_decision_reason,
        }

    # ==================================================================
    # Helpers géométriques / sociaux (petits, regroupés en fin de classe)
    # ==================================================================
    def dist(self, position):
        return ((self.pos[0] - position[0]) ** 2 + (self.pos[1] - position[1]) ** 2) ** 0.5

    def dist_to(self, a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def norm_x(self, x=None):
        """Abscisse "dans le sens de l'attaque" (les deux équipes attaquent +x)."""
        x = self.pos[0] if x is None else x
        return x if self.team == "A" else self.model.LENGTH - x

    def opponent_goal_pos(self):
        return (float(self.model.LENGTH if self.team == "A" else 0.0), self.model.WIDTH / 2)

    def own_goal_pos(self):
        return (0.0 if self.team == "A" else float(self.model.LENGTH), self.model.WIDTH / 2)

    def dist_to_goal(self):
        return self.dist_to(self.pos, self.opponent_goal_pos())

    def zone_label(self):
        """Zone du ballon si je le porte, sinon ma zone : DEF / MID / ADV."""
        nx = self.norm_x(self.model.ball_pos[0]) if self.model.has_ball(self) else self.norm_x()
        if nx < 35:
            return "DEF"
        if nx < 70:
            return "MID"
        return "ADV"

    def dist_to_nearest_opponent(self):
        return min((self.dist(o.pos) for o in self.model.opponents_of(self)), default=999.0)

    def is_under_strong_pressure(self):
        return self.dist_to_nearest_opponent() < self.model.TACKLE_DIST

    def is_mate_marked(self, mate):
        """Un coéquipier est "marqué" si un adversaire est proche de lui."""
        return any(self.dist_to(mate.pos, opp.pos) < self.model.PRESSURE_DIST
                   for opp in self.model.opponents_of(mate))

    def find_best_mate(self):
        """Coéquipier libre le mieux placé (croyance relationnelle).
        Un coéquipier réellement plus avancé est nettement favorisé ; à défaut,
        un coéquipier libre proche reste une option (passe de conservation).
        Hystérésis : on garde la croyance courante si elle reste presque aussi
        bonne, pour éviter qu'elle n'oscille à chaque tick."""
        scores = {}
        for mate in self.model.mates_of(self):
            if mate.role == "GK":
                continue
            gained = self.norm_x(mate.pos[0]) - self.norm_x()
            if self.is_mate_marked(mate) or gained < -15:   # marqué ou trop en retrait
                continue
            scores[mate.unique_id] = gained * 0.5 - self.dist(mate.pos) * 0.05 \
                + (8.0 if gained > 3 else 0.0)
        if not scores:
            return None
        best_id = max(scores, key=scores.get)
        current_id = self.beliefs.value("best_mate")
        if current_id in scores and scores[best_id] - scores[current_id] < 1.0:
            best_id = current_id                      # hystérésis : croyance stable
        return self.model.agent_by_id(best_id)

    def pass_target(self):
        """Cible d'une passe : coéquipier avancé libre, sinon option de conservation."""
        return self.find_advanced_mate() or self.find_best_mate()

    def find_advanced_mate(self):
        """Coéquipier libre nettement plus avancé (option de passe progressive)."""
        best, best_score = None, -1e9
        for mate in self.model.mates_of(self):
            if mate.role == "GK":
                continue
            gained = self.norm_x(mate.pos[0]) - self.norm_x()
            if self.is_mate_marked(mate) or gained <= 5:    # il faut un vrai décalage vers l'avant
                continue
            score = gained - self.dist(mate.pos) * 0.05
            if score > best_score:
                best, best_score = mate, score
        return best

    def find_runner(self):
        """Coéquipier (non gardien) qui peut faire une course en profondeur :
        le plus avancé, hors de ceux qui sont au contact d'un adversaire."""
        mates = [m for m in self.model.mates_of(self) if m.role != "GK"
                 and m.dist_to_nearest_opponent() >= self.model.PROTECT_DIST]
        return max(mates, key=lambda m: self.norm_x(m.pos[0]), default=None)

    def move_toward(self, position, speed=1.2):
        """Déplacement simple, borné au terrain."""
        dx, dy = position[0] - self.pos[0], position[1] - self.pos[1]
        d = max((dx ** 2 + dy ** 2) ** 0.5, 1e-6)
        step = min(speed, d)
        self.pos = (min(max(self.pos[0] + dx / d * step, 0.0), float(self.model.LENGTH)),
                    min(max(self.pos[1] + dy / d * step, 0.0), float(self.model.WIDTH)))

    def move_away_from_pressure(self):
        """Protéger le ballon : s'éloigner de l'adversaire le plus proche."""
        nearest = min(self.model.opponents_of(self), key=lambda o: self.dist(o.pos), default=None)
        if nearest is None:
            return
        dx, dy = self.pos[0] - nearest.pos[0], self.pos[1] - nearest.pos[1]
        self.move_toward((self.pos[0] + dx, self.pos[1] + dy), speed=0.8)

    def support_position(self):
        """Position de soutien : en avant du ballon, écarté latéralement."""
        ball_x = self.model.ball_pos[0]
        goal_x = self.opponent_goal_pos()[0]
        tx = ball_x + (10 if goal_x > ball_x else -10)
        ty = self.formation_pos[1] + (8 if self.unique_id % 2 == 0 else -8)
        return (min(max(tx, 4), self.model.LENGTH - 4), min(max(ty, 4), self.model.WIDTH - 4))

    def advance_target(self):
        """Cible d'une course en profondeur confirmée : proche du but adverse."""
        gx, gy = self.opponent_goal_pos()
        tx = gx - 12 if self.team == "A" else gx + 12
        ty = min(max(self.pos[1], self.model.WIDTH / 2 - 12), self.model.WIDTH / 2 + 12)
        return (tx, ty)

    def defensive_position(self):
        """Position défensive : entre le ballon et mon propre but."""
        gx, gy = self.own_goal_pos()
        bx, by = self.model.ball_pos
        if self.role == "GK":
            gx = 4 if self.team == "A" else self.model.LENGTH - 4
            return (gx, min(max(by, 24), 44))
        return (gx + (bx - gx) * 0.35, by * 0.6 + gy * 0.4)
