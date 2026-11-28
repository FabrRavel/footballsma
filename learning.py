"""Apprentissage par renforcement : Q-learning tabulaire (TP5).

Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

Le compromis exploration / exploitation est géré par epsilon-greedy :
- epsilon = 0    : exploitation pure (ne peut pas découvrir, Q reste à 0 au début) ;
- epsilon = 0.2  : exploration constante ;
- epsilon décroissant (0.5 -> 0.05) : on explore beaucoup au début,
  puis on exploite ce qui a été appris.
"""

import random
from collections import defaultdict


class QLearner:
    """Table Q simple : clés (état, action) -> valeur."""

    def __init__(self, actions, alpha=0.5, gamma=0.9, epsilon=0.2, seed=0):
        self.actions = list(actions)      # actions possibles avec le ballon
        self.alpha = alpha                # taux d'apprentissage
        self.gamma = gamma                # facteur d'actualisation
        self.epsilon = epsilon            # probabilité d'explorer
        self.q = defaultdict(float)       # la fonction Q
        self.rng = random.Random(seed)    # générateur dédié (reproductibilité)
        self.updates = 0                  # compteur de mises à jour (explicabilité)

    def choose(self, state, available=None):
        """Choix epsilon-greedy parmi les actions disponibles."""
        available = available or self.actions
        if self.rng.random() < self.epsilon:
            return self.rng.choice(available)              # exploration
        return self.greedy(state, available)               # exploitation

    def greedy(self, state, available=None):
        """Action de plus grande Q-value (utilisée en évaluation).
        À Q-value égale (début d'apprentissage), choix aléatoire : sinon
        l'agent exécuterait toujours la première action de la liste."""
        available = available or self.actions
        shuffled = list(available)
        self.rng.shuffle(shuffled)
        return max(shuffled, key=lambda a: self.q[(state, a)])

    def update(self, state, action, reward, next_state):
        """Mise à jour Q-learning après une transition (s, a, r, s')."""
        best_next = max(self.q[(next_state, a)] for a in self.actions)
        old = self.q[(state, action)]
        self.q[(state, action)] = old + self.alpha * (reward + self.gamma * best_next - old)
        self.updates += 1

    def decay_epsilon(self, eps_start=0.5, eps_end=0.05, decay=0.97, episode=0):
        """Programme d'exploration décroissante (appelé une fois par épisode)."""
        self.epsilon = max(eps_end, eps_start * (decay ** episode))
