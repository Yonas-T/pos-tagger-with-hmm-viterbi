"""Log-space Viterbi decoder for a first-order HMM, written from scratch.

    T_hat = argmax_T P(W, T)

Time  O(n * |T|^2)   (for every position, every tag looks at every previous tag)
Space O(n * |T|)     (the V trellis and the backpointer matrix)
"""
import numpy as np


def viterbi(obs, log_pi, log_A, log_B, return_trellis=False):
    """obs: list of emission-column indices (words already mapped to the vocabulary / <UNK>).

    log_pi: (T,)   log_A: (T, T) [prev, cur]   log_B: (T, |V|+|U|)
    Returns the best tag-index path; with return_trellis=True also (best_log_score, V, bp).
    """
    n, T = len(obs), log_pi.shape[0]
    if n == 0:
        return ([], float("-inf"), None, None) if return_trellis else []
    V = np.empty((n, T))
    bp = np.zeros((n, T), dtype=np.int64)

    # 1. Initialisation: V_1(t) = log pi(t) + log B(t, w_1)
    V[0] = log_pi + log_B[:, obs[0]]
    bp[0] = -1

    # 2. Recursion: V_i(t) = max_t' [V_{i-1}(t') + log A(t' -> t)] + log B(t, w_i)
    cols = np.arange(T)
    for i in range(1, n):
        scores = V[i - 1][:, None] + log_A          # scores[t', t]
        bp[i] = scores.argmax(axis=0)                # best previous tag for each current tag
        V[i] = scores[bp[i], cols] + log_B[:, obs[i]]

    # 3. Termination: t_n* = argmax_t V_n(t)
    last = int(V[-1].argmax())
    best = float(V[-1, last])

    # 4. Backtracking: t_{i-1}* = bp_i(t_i*)
    path = [last]
    for i in range(n - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    path.reverse()

    return (path, best, V, bp) if return_trellis else path
