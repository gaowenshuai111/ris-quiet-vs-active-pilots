import numpy as np

# Exhaustive independent oracle verifying Dual-Mask Theorem 3:
# Active-state mask A_t = {q : R_t(q) < 255}
# Active-losing mask L_t = {q in A_t : R_t(q) + g_t(q) < 255}
# Inactive states in F are poisoned with arbitrary random bytes [0..255] every stage!

rng = np.random.default_rng(63001)
S = 8
LANES = 8
T = 10
N_TRELLIS = 512

def sat_add(a, b):
    s = int(a) + int(b)
    return 255 if s >= 255 else s

total_checks = 0
active_nodes = 0
losing_nodes = 0
dense_nodes = 0
exact_eq_feasible = 0

copy_invariance_checks = 0
sentinel_checks = 0

for tr_idx in range(N_TRELLIS):
    # Random radix-2 shift-register predecessors: p0 = (2*q)%S or +1
    tr = np.zeros((T, S), dtype=np.int32)
    dt = np.zeros((T, S // 2), dtype=np.int32)
    g = np.zeros((T, S), dtype=np.int32)
    for t in range(T):
        for q in range(S // 2):
            base = (2 * q) % S
            tr[t, q] = base + int(rng.integers(0, 2))
            tr[t, q + S // 2] = base + int(rng.integers(0, 2))
            dt[t, q] = int(rng.integers(0, LANES))
        # Mix of small, medium, large, and 255 gaps to hit ties, saturation, and sparsity
        vals = rng.choice([0, 1, 2, 15, 40, 90, 150, 254, 255], size=S, p=[0.08,0.08,0.08,0.12,0.14,0.15,0.12,0.08,0.15])
        g[t] = vals

    # 1. Dense forward recursion D[t, q, gamma] for t = 0..T-1 (boundary t=-1 is 255)
    D = np.full((T, S, LANES), 255, dtype=np.int32)
    prev_D = np.full((S, LANES), 255, dtype=np.int32)
    for t in range(T):
        nxt_D = np.full((S, LANES), 255, dtype=np.int32)
        for q in range(S):
            p0 = tr[t, q]
            p1 = p0 ^ 1
            d_xor = dt[t, q % (S // 2)]
            gq = g[t, q]
            for gam in range(LANES):
                c_surv = prev_D[p0, gam]
                gp = gam ^ d_xor
                c_los_prev = 0 if gp == 0 else prev_D[p1, gp]
                c_los = sat_add(gq, c_los_prev)
                nxt_D[q, gam] = min(c_surv, c_los)
        D[t] = nxt_D
        prev_D = nxt_D

    # 2. Reverse scalar reachability R[t, q] from root (T-1, 0)
    R = np.full((T, S), 255, dtype=np.int32)
    R[T - 1, 0] = 0
    A = np.zeros((T, S), dtype=bool)
    L = np.zeros((T, S), dtype=bool)
    for t in range(T - 1, -1, -1):
        for q in range(S):
            if R[t, q] < 255:
                A[t, q] = True
                r = R[t, q]
                p0 = tr[t, q]
                p1 = p0 ^ 1
                gq = g[t, q]
                if t > 0 and r < R[t - 1, p0]:
                    R[t - 1, p0] = r
                if r + gq < 255:
                    L[t, q] = True
                    if t > 0 and r + gq < R[t - 1, p1]:
                        R[t - 1, p1] = r + gq

    # 3. Dual-Mask Sparse forward recursion F[t, q, gamma] with POISONED inactive slots!
    prev_F = rng.integers(0, 256, size=(S, LANES), dtype=np.int32)
    # Boundary t=-1 is 255 ONLY for states that could be read? Wait: at t=0, prev is t=-1!
    # At t=0, active states q in A[0] read prev_F[p0] and (if L[0,q]) prev_F[p1];
    # boundary at t=-1 has D[-1]=255 everywhere, so initialize boundary prev_F = 255!
    prev_F[:] = 255
    for t in range(T):
        # Poison ALL entries of nxt_F with random stale bytes before updating ONLY A[t]!
        nxt_F = rng.integers(0, 256, size=(S, LANES), dtype=np.int32)
        for q in range(S):
            dense_nodes += 1
            if not A[t, q]:
                continue
            active_nodes += 1
            p0 = tr[t, q]
            if not L[t, q]:
                # COPY-ONLY! Zero losing-branch work, zero dt/g read!
                nxt_F[q] = prev_F[p0]
            else:
                losing_nodes += 1
                p1 = p0 ^ 1
                d_xor = dt[t, q % (S // 2)]
                gq = g[t, q]
                for gam in range(LANES):
                    c_surv = prev_F[p0, gam]
                    gp = gam ^ d_xor
                    c_los_prev = 0 if gp == 0 else prev_F[p1, gp]
                    c_los = sat_add(gq, c_los_prev)
                    nxt_F[q, gam] = min(c_surv, c_los)
        # Verify Theorem 3 identity (18), exact equality whenever R + D < 255, and copy-only survivor invariance!
        for q in range(S):
            if A[t, q]:
                rq = R[t, q]
                if not L[t, q]:
                    assert np.array_equal(nxt_F[q], prev_F[tr[t, q]]), f"COPY-INV FAIL tr={tr_idx} t={t} q={q}"
                    copy_invariance_checks += LANES
                for gam in range(LANES):
                    lhs = sat_add(rq, D[t, q, gam])
                    rhs = sat_add(rq, nxt_F[q, gam])
                    assert lhs == rhs, f"FAIL tr={tr_idx} t={t} q={q} gam={gam}: R={rq} D={D[t,q,gam]} F={nxt_F[q,gam]}"
                    if rq + D[t, q, gam] < 255:
                        assert nxt_F[q, gam] == D[t, q, gam]
                        exact_eq_feasible += 1
                    total_checks += 1
        # Verify sentinel-encoded pool lookup (slot 0 = all-0 omitted active, slot 1 = all-255 inactive)
        admitted = (t % 2 == 0)
        pool = [np.zeros(LANES, dtype=np.int32), np.full(LANES, 255, dtype=np.int32)]
        idx_row = np.ones(S, dtype=np.int32) # default slot 1 (255 = inactive)
        for q in range(S):
            if A[t, q]:
                if admitted:
                    idx_row[q] = len(pool)
                    pool.append(nxt_F[q].copy())
                else:
                    idx_row[q] = 0
        for q in range(S):
            vec = pool[idx_row[q]]
            if not A[t, q]:
                assert np.all(vec == 255)
            elif admitted:
                assert np.array_equal(vec, nxt_F[q])
            else:
                assert np.all(vec == 0)
            sentinel_checks += 1
        prev_F = nxt_F

print(f"ORACLE PASS! {total_checks:,} saturated lane checks, 0 failures!")
print(f"  Feasible strict-equality checks (R+D<255 => F==D): {exact_eq_feasible:,}")
print(f"  Copy-only survivor-invariance lane checks (q in A\\L): {copy_invariance_checks:,}")
print(f"  Sentinel-indexed pool lookup checks (admitted/omitted/inactive): {sentinel_checks:,}")
print(f"  Dense={dense_nodes:,}, Active A_t={active_nodes:,} ({100*active_nodes/dense_nodes:.1f}%), Full-Update L_t={losing_nodes:,} ({100*losing_nodes/dense_nodes:.1f}%)")
