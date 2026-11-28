"""Croyances des agents (TP2).

Une croyance est ce que l'agent tient pour vrai à un instant donné.
Elle porte 4 informations : la valeur, la source, le tick de formation
et un niveau de confiance. La révision est volontairement simple
(inspirée des principes TMS : changer le minimum nécessaire,
garder la cohérence) : la source la plus fiable gagne, et à confiance
égale l'information la plus récente gagne.
"""

from dataclasses import dataclass


@dataclass
class Belief:
    """Une croyance typée : valeur + provenance + fraîcheur + confiance."""

    value: object        # contenu de la croyance (booléen, position, id...)
    source: str          # "perception", "deduction", "message:agent:X", "init"
    tick: int            # tick où la croyance a été formée / révisée
    confidence: float    # confiance entre 0.0 et 1.0


class BeliefBase:
    """Base de croyances avec révision simple (confiance, puis récence)."""

    # Croyances dont la révision est significative (indicateur micro du sujet) :
    # on ne compte pas les mises à jour de position, qui changent à chaque tick.
    SIGNIFICANT = {"pressure", "best_mate", "mate_marked", "run_confirmed", "a3_libre"}

    def __init__(self):
        self.beliefs = {}      # clé -> Belief
        self.revisions = 0     # compteur d'explicabilité : révisions significatives

    def revise(self, key, value, source, tick, confidence):
        """Révise une croyance. Retourne True si la VALEUR a changé.

        Politique de révision :
        1. pas de croyance existante OU nouvelle info plus fiable -> on accepte ;
        2. à confiance égale, l'information la plus récente gagne ;
        3. sinon on conserve l'ancienne croyance (information moins fiable).
        """
        old = self.beliefs.get(key)
        changed = old is None or value != old.value
        significant = key in self.SIGNIFICANT and changed

        if old is None or confidence > old.confidence:
            self.beliefs[key] = Belief(value, source, tick, confidence)
            if significant:
                self.revisions += 1
            return changed

        if confidence == old.confidence and tick >= old.tick and changed:
            self.beliefs[key] = Belief(value, source, tick, confidence)
            if significant:
                self.revisions += 1
            return True

        return False  # info moins fiable ou plus ancienne : on garde l'ancienne

    def value(self, key, default=None):
        """Valeur courante d'une croyance (raccourci de lecture)."""
        belief = self.beliefs.get(key)
        return belief.value if belief is not None else default

    def compact(self):
        """Version compacte (clé -> valeur) pour le journal d'explicabilité."""
        return {key: belief.value for key, belief in self.beliefs.items()}
