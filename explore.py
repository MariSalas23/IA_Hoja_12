import math
from typing import Dict, Hashable, List, Tuple
import numpy as np

State = Hashable
Action = Hashable

def policy_winprob(Q, s, legal_actions, rng):
    # Selección basada en valores positivos aproximados
    epsilon = 1e-6
    valores = [max(float(Q.get((s, act), 0.0)), 0.0) + epsilon for act in legal_actions]
    pesos = np.array(valores)
    probas = pesos / pesos.sum()
    idx = int(rng.choice(len(legal_actions), p=probas))
    return legal_actions[idx]

def policy_ucb(QN, s, legal_actions, t):
    # Política UCB con bonificación por exploración
    total = sum(QN.get((s, a), (0, 0))[1] for a in legal_actions)
    log_term = math.log(total + 1.0)
    mejor_accion, mejor_valor = None, -float("inf")

    for a in legal_actions:
        q, n = QN.get((s, a), (0.0, 0))
        bonus = math.sqrt(log_term / (n + 1.0))
        score = q + bonus
        if score > mejor_valor:
            mejor_valor = score
            mejor_accion = a

    return mejor_accion