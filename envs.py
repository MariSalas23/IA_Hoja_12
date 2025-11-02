from typing import List, Dict, Hashable
import numpy as np
from core import AMG

State = Hashable
Action = Hashable

def make_lineworld5() -> AMG:
    # Estados numerados del 0 al 5
    S = list(range(6))
    A1, A2 = {}, {}

    for s in S:
        if s in (0, 5):
            A1[s], A2[s] = [], []
        elif s % 2 == 0:
            A1[s], A2[s] = [-1, +1], []
        else:
            A1[s], A2[s] = [], [-1, +1]

    def P(s: int, a: int, rng: np.random.RandomState) -> int:
        # Movimiento con límites
        nuevo = s + a
        if nuevo < 0:
            nuevo = 0
        if nuevo > 5:
            nuevo = 5
        return nuevo

    def r_terminal(s: int) -> int:
        # Recompensa terminal en extremos
        if s == 5:
            return +1
        if s == 0:
            return -1
        return 0

    def eta(s: int) -> int:
        # Jugador activo según paridad
        if s in (0, 5):
            return 1
        return 1 if s % 2 == 0 else 2

    def s0_sampler(rng: np.random.RandomState) -> int:
        # Estado inicial aleatorio entre 2 y 3
        return int(rng.choice([2, 3]))

    return AMG(S=S, A1=A1, A2=A2, P=P, r_terminal=r_terminal, eta=eta, s0_sampler=s0_sampler)

def teacher_greedy_action_lineworld(s: int) -> int:
    # Acción correcta según el maestro
    return +1 if s > 2 else -1

def make_match_pennies_amg() -> AMG:
    # Estados del juego cara o sello
    P1, P2_H, P2_T, END_WIN, END_LOSE = "P1", "P2_H", "P2_T", "END_WIN", "END_LOSE"
    S = [P1, P2_H, P2_T, END_WIN, END_LOSE]

    A1 = {P1: ["H", "T"], P2_H: [], P2_T: [], END_WIN: [], END_LOSE: []}
    A2 = {P1: [], P2_H: ["H", "T"], P2_T: ["H", "T"], END_WIN: [], END_LOSE: []}

    def _is_heads(a):
        return str(a).upper() in ("H", "0")

    def _is_tails(a):
        return str(a).upper() in ("T", "1")

    def P_fn(s, a, rng):
        if s == P1:
            return P2_H if _is_heads(a) else P2_T
        if s == P2_H:
            return END_LOSE if _is_heads(a) else END_WIN
        if s == P2_T:
            return END_LOSE if _is_tails(a) else END_WIN
        return s

    def r_terminal(s):
        if s == END_WIN:
            return +1
        if s == END_LOSE:
            return -1
        return 0

    def eta(s):
        if s == P1:
            return 1
        if s in (P2_H, P2_T):
            return 2
        return 1

    def s0_sampler(rng):
        return P1

    return AMG(S=S, A1=A1, A2=A2, P=P_fn, r_terminal=r_terminal, eta=eta, s0_sampler=s0_sampler)