from typing import Dict, Tuple, Hashable, List
import numpy as np
from core import AMG, generate_shared_trial
from explore import policy_winprob, policy_ucb
from envs import teacher_greedy_action_lineworld

State = Hashable
Action = Hashable

def _greedy_pref_plus(legal_actions, qvals):
    # Elección priorizando +1 en empates
    top = max(qvals)
    candidatos = [a for a, v in zip(legal_actions, qvals) if abs(v - top) < 1e-12]
    return +1 if (-1 in candidatos and +1 in candidatos) else candidatos[0]

def qlearn_bipolar_step(Q, s, a, s_next, r_terminal, next_player, alpha, gamma=1.0):
    # Actualización Q considerando el signo del jugador siguiente
    clave = (s, a)
    previo = float(Q.get(clave, 0.0))
    if next_player in (1, 2):
        futuros = [v for (st, ac), v in Q.items() if st == s_next]
        mejor = float(max(futuros)) if futuros else 0.0
        direccion = +1.0 if next_player == 1 else -1.0
    else:
        mejor, direccion = 0.0, 0.0
    objetivo = float(r_terminal) + direccion * gamma * mejor
    Q[clave] = previo + alpha * (objetivo - previo)

def train_two_player(Q, env, pol1, pol2, *, max_trials, T, alpha, policy_kind, rng):
    # Entrenamiento de dos jugadores según tipo de política
    assert policy_kind in {"winprob", "ucb"}
    longitudes, victorias, errores = [], [], []
    QN, win_p1 = {}, 0

    def _policy(pid):
        if policy_kind == "winprob":
            return lambda s, acts, r: policy_winprob(Q, s, acts, r)
        else:
            return lambda s, acts, r: policy_ucb(QN, s, acts, 0)

    policies = {1: _policy(1), 2: _policy(2)}

    for ep in range(1, max_trials + 1):
        tr = generate_shared_trial(env, policies, T, rng)
        if tr["winner"] == 1:
            win_p1 += 1
        victorias.append(win_p1 / ep)
        longitudes.append(tr["length"])

        for i in range(len(tr["actions"])):
            s, a = tr["states"][i], tr["actions"][i]
            s_next = tr["states"][i + 1]
            rT = env.terminal_reward(s_next)
            next_p = env.active_player(s_next)
            if policy_kind == "ucb":
                prom, cont = QN.get((s, a), (Q.get((s, a), 0.0), 0))
                QN[(s, a)] = (prom, cont + 1)
            qlearn_bipolar_step(Q, s, a, s_next, rT, next_p, alpha)
            if policy_kind == "ucb":
                prom, cont = QN[(s, a)]
                QN[(s, a)] = (Q[(s, a)], cont)

        fallos = 0
        for st in (2, 4):
            acciones = [-1, +1]
            vals = [Q.get((st, a), 0.0) for a in acciones]
            eleccion = _greedy_pref_plus(acciones, vals)
            correcta = teacher_greedy_action_lineworld(st)
            if eleccion != correcta:
                fallos += 1
        errores.append(fallos)

    return {
        "trial_lengths": longitudes,
        "wins_p1_cumrate": victorias,
        "suboptimal_states_estimate": errores,
    }