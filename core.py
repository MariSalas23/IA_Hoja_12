import numpy as np
from typing import Callable, Dict, Hashable, List, Any

State = Hashable
Action = Hashable

class AMG:
    def __init__(
        self,
        *,
        S: List[State],
        A1: Dict[State, List[Action]],
        A2: Dict[State, List[Action]],
        P: Callable[[State, Action, np.random.RandomState], State],
        r_terminal: Callable[[State], int],
        eta: Callable[[State], int],
        s0_sampler: Callable[[np.random.RandomState], State],
    ):
        # Conjunto total de estados
        self.S = S
        # Acciones legales por jugador
        self.A1 = A1
        self.A2 = A2
        # Dinámica de transición
        self.P = P
        # Recompensa terminal en {-1, 0, +1}
        self.r_terminal = r_terminal
        # Función que indica el jugador activo 1 o 2
        self.eta = eta
        # Muestra de estado inicial
        self.s0_sampler = s0_sampler

    def reset(self, rng: np.random.RandomState) -> State:
        # Obtención de estado inicial desde el muestreador
        return self.s0_sampler(rng)

    def active_player(self, s: State) -> int:
        # Identificación del jugador activo
        return int(self.eta(s))

    def actions(self, s: State) -> List[Action]:
        # Listado de acciones legales para el jugador activo
        if self.terminal_reward(s) != 0:
            return []
        jugador = self.active_player(s)
        if jugador == 1:
            return list(self.A1.get(s, []))
        return list(self.A2.get(s, []))

    def step(self, s: State, a: Action, rng: np.random.RandomState) -> State:
        # Avance del estado usando la dinámica P
        return self.P(s, a, rng)

    def terminal_reward(self, s: State) -> int:
        # Validación y retorno de la recompensa terminal
        resultado = int(self.r_terminal(s))
        if resultado not in (-1, 0, +1):
            raise ValueError("Must be in {-1, 0, +1}")
        return resultado

def generate_shared_trial(
    env: AMG,
    policies: Dict[int, Callable[[State, List[Action], np.random.RandomState], Action]],
    T: int,
    rng: np.random.RandomState,
) -> Dict[str, Any]:
    # Registro de trayectoria compartida entre jugadores
    estados, acciones, jugadores = [], [], []

    actual = env.reset(rng)
    estados.append(actual)
    tiempo = 0

    while tiempo < int(T):
        if env.terminal_reward(actual) != 0:
            break
        posibles = env.actions(actual)
        if not posibles:
            break
        quien = env.active_player(actual)
        decision = policies[quien](actual, sorted(posibles), rng)
        acciones.append(decision)
        jugadores.append(quien)
        actual = env.step(actual, decision, rng)
        estados.append(actual)
        tiempo += 1

    r_final = env.terminal_reward(estados[-1])
    terminado = (r_final != 0) or (len(env.actions(estados[-1])) == 0)
    ganador = int(r_final)

    return {
        "states": estados,
        "actions": acciones,
        "players": jugadores,
        "terminal": bool(terminado),
        "winner": ganador,
        "length": len(acciones),
    }

def project_trial_for_player(trial: Dict[str, Any], i: int) -> Dict[str, List[Any]]:
    # Proyección de la trayectoria desde la perspectiva del jugador i
    assert i in (1, 2), "player id must be 1 or 2"

    estados_j, acciones_j = [], []
    posiciones = [k for k, j in enumerate(trial.get("players", [])) if j == i]

    for pos in posiciones:
        estados_j.append(trial["states"][pos])
        acciones_j.append(trial["actions"][pos])

    recompensas = [0] * len(estados_j)
    if len(estados_j) > 0 and trial.get("terminal", False):
        idx = len(estados_j) - 1
        ganador = int(trial.get("winner", 0))
        if (i == 1 and ganador == +1) or (i == 2 and ganador == -1):
            recompensas[idx] = +1
        elif ganador in (-1, +1):
            recompensas[idx] = -1
        else:
            recompensas[idx] = 0

    return {"states_i": estados_j, "actions_i": acciones_j, "rewards_i": recompensas}