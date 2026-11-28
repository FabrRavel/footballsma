"""Messages inter-agents (TP4).

Structure minimale avec actes de langage :
- INFORM  : partager une croyance ("A3 est marqué") ;
- REQUEST : demander une action ("fais une course en profondeur") ;
- PROPOSE : proposer une action ou une allocation ("je peux recevoir en zone 3") ;
- CONFIRM : créer un engagement coordonné ("course confirmée").
"""

from dataclasses import dataclass, field


@dataclass
class Message:
    sender_id: int
    receiver_id: object          # id d'agent, ou None = diffusion à toute l'équipe
    performative: str            # INFORM, REQUEST, PROPOSE, CONFIRM
    content: str                 # clé de croyance ou action demandée
    payload: dict = field(default_factory=dict)
    tick: int = 0                # tick d'émission (sert à la révision des croyances)
