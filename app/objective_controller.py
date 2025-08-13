from __future__ import annotations
import math
import random
from typing import Dict, Any, List, Tuple
from . import config


def _softmax(xs: List[float]) -> List[float]:
    m = max(xs) if xs else 0.0
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _init_bandit_state(state: Dict[str, Any]) -> Dict[str, Any]:
    n = len(config.BANDIT_ARMS)
    if n == 0:
        return state
    st = state.copy()
    st.setdefault("mode", "bandit")
    st.setdefault("Q", [0.0] * n)
    st.setdefault("N", [0] * n)
    st.setdefault("last_arm", None)
    return st


def _init_rl_state(state: Dict[str, Any]) -> Dict[str, Any]:
    n = len(config.BANDIT_ARMS)
    st = state.copy()
    st.setdefault("mode", "rl")
    st.setdefault("prefs", [0.0] * max(1, n))
    st.setdefault("baseline", 0.0)
    st.setdefault("last_probs", [1.0 / max(1, n)] * max(1, n))
    st.setdefault("last_arm", None)
    return st


def _select_bandit(st: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    st = _init_bandit_state(st)
    arms = config.BANDIT_ARMS
    n = len(arms)
    if n == 0:
        return {"wB": float(config.W_B), "wS": float(config.W_S), "wF": float(config.W_F), "wA": float(config.W_A)}, st
    eps = float(config.BANDIT_EPSILON)
    if random.random() < eps:
        a = random.randrange(n)
    else:
        q = st.get("Q", [0.0] * n)
        a = max(range(n), key=lambda i: q[i])
    st["last_arm"] = a
    sel = dict(arms[a])
    # Ensure wA present with fallback
    sel.setdefault("wA", float(config.W_A))
    sel.setdefault("wB", float(config.W_B))
    sel.setdefault("wS", float(config.W_S))
    sel.setdefault("wF", float(config.W_F))
    return sel, st


def _select_pareto(history: List[Dict[str, Any]], st: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    # Inverse-average weighting with floor
    if not history:
        return {"wB": float(config.W_B), "wS": float(config.W_S), "wF": float(config.W_F), "wA": float(config.W_A)}, st
    Bs, Ss, Fs, As = [], [], [], []
    for r in history:
        obj = (r or {}).get("objective", {})
        if not obj:
            continue
        Bs.append(float(obj.get("B", 0.0)))
        Ss.append(float(obj.get("S", 0.0)))
        Fs.append(float(obj.get("F", 0.0)))
        As.append(float(obj.get("A", 0.0)))
    avgB = sum(Bs) / max(1, len(Bs))
    avgS = sum(Ss) / max(1, len(Ss))
    avgF = sum(Fs) / max(1, len(Fs))
    avgA = sum(As) / max(1, len(As))
    invB = 1.0 / (avgB + float(config.OBJ_EPS))
    invS = 1.0 / (avgS + float(config.OBJ_EPS))
    invF = 1.0 / (avgF + float(config.OBJ_EPS))
    invA = 1.0 / (avgA + float(config.OBJ_EPS))
    floor = float(config.PARETO_MIN_WEIGHT)
    wB, wS, wF, wA = max(floor, invB), max(floor, invS), max(floor, invF), max(floor, invA)
    s = wB + wS + wF + wA
    return {"wB": wB / s, "wS": wS / s, "wF": wF / s, "wA": wA / s}, st


def _select_rl(st: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    st = _init_rl_state(st)
    n = len(config.BANDIT_ARMS) or 1
    prefs = st.get("prefs", [0.0] * n)
    probs = _softmax(prefs)
    r = random.random()
    cum = 0.0
    a = 0
    for i, p in enumerate(probs):
        cum += p
        if r <= cum:
            a = i
            break
    st["last_arm"] = a
    st["last_probs"] = probs
    arms = config.BANDIT_ARMS or [{"wB": float(config.W_B), "wS": float(config.W_S), "wF": float(config.W_F), "wA": float(config.W_A)}]
    sel = dict(arms[a])
    sel.setdefault("wA", float(config.W_A))
    sel.setdefault("wB", float(config.W_B))
    sel.setdefault("wS", float(config.W_S))
    sel.setdefault("wF", float(config.W_F))
    return sel, st


def select_weights(state: Dict[str, Any], history: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    mode = str(config.WEIGHTS_MODE).lower()
    if mode == "bandit":
        return _select_bandit(state)
    if mode == "pareto":
        return _select_pareto(history, state)
    if mode == "rl":
        return _select_rl(state)
    # fixed / default
    return {"wB": float(config.W_B), "wS": float(config.W_S), "wF": float(config.W_F), "wA": float(config.W_A)}, state


def update_state(state: Dict[str, Any], weights: Dict[str, float], reward: float, components: Dict[str, float]) -> Dict[str, Any]:
    mode = str(config.WEIGHTS_MODE).lower()
    st = state.copy()
    if mode == "bandit":
        st = _init_bandit_state(st)
        a = st.get("last_arm")
        if a is not None and 0 <= a < len(config.BANDIT_ARMS):
            alpha = float(config.BANDIT_ALPHA)
            Q = st.get("Q")
            N = st.get("N")
            Q[a] = (1.0 - alpha) * Q[a] + alpha * float(reward)
            N[a] = int(N[a]) + 1
            st["Q"], st["N"] = Q, N
        return st
    if mode == "rl":
        st = _init_rl_state(st)
        a = st.get("last_arm", 0)
        prefs = st.get("prefs")
        probs = st.get("last_probs")
        baseline = float(st.get("baseline", 0.0))
        alpha = float(config.BANDIT_ALPHA)
        gamma = float(config.RL_GAMMA)
        advantage = float(reward) - baseline
        # policy gradient update
        for i in range(len(prefs)):
            grad = (1.0 - probs[i]) if i == a else (0.0 - probs[i])
            prefs[i] = prefs[i] + alpha * advantage * grad
        st["prefs"] = prefs
        st["baseline"] = (1.0 - gamma) * baseline + gamma * float(reward)
        return st
    # pareto/fixed: stateless
    return st


__all__ = ["select_weights", "update_state"]
