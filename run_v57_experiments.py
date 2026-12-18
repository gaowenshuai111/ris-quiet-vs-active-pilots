import sys, time, subprocess
from pathlib import Path
import numpy as np
import ctypes as c

def out_data_path(fn):
    return str(Path('data') / fn) if Path('data').is_dir() else fn

LABELS = [
    'A*', 'A*-FP', 'A*-FP-mu1', 'A*-FP-mu2', 'A*-FP-QPT', 'Lazy-SLVD',
    'Jump', 'Idx-50', 'Regen-50', 'Post-50',
    'Idx-255', 'Regen-255', 'Post-255',
    'SB-Jump', 'SB-Idx-50', 'SB-Idx-255', 'SB-Post-255', 'SB-Post-255-mu2',
    'SB-Jump-QPT', 'SB-Idx-50-QPT', 'SB-Idx-255-QPT', 'SB-Post-255-QPT',
    'Post+FP8', 'Post+FP8+BP', 'SB-Post-QPT16'
]

def crc(x, r=16):
    a = np.full(len(x), (1 << r) - 1, dtype=np.int64)
    poly = {8: 7, 12: 0x80f, 16: 4129}[r]
    mask = (1 << r) - 1
    for b in x.T:
        a = ((a >> (r - 1)) ^ b) * poly ^ ((a << 1) & mask)
    return a

def make_H(m, L_stages, r=16):
    k_info = L_stages - r - m
    a = crc(np.zeros((1, k_info), dtype=np.int64), r)[0]
    h = np.r_[
        crc(np.eye(k_info, dtype=np.int64), r) ^ a,
        1 << np.arange(r - 1, -1, -1),
        np.zeros(m, dtype=np.int64),
        a
    ].astype(np.uint16)
    v = np.zeros(1 << r, dtype=np.uint16)
    for i in range(r):
        v[1 << i:2 << i] = v[:1 << i] ^ h[i]
    assert len(np.unique(v)) == len(v)
    return np.argsort(v)[h].astype(np.uint16)

def sim(seed, sigma, m, L_stages, n=2048, r=16):
    k_info = L_stages - r - m
    g = np.random.default_rng(seed)
    x = g.integers(2, size=(n, k_info), dtype=np.int64)
    cvals = crc(x, r)
    cbits = (cvals[:, None] >> np.arange(r - 1, -1, -1)) & 1
    u = np.c_[x, cbits, np.zeros((n, m), dtype=np.int64)].astype(np.uint8)
    v = np.zeros(n, dtype=np.int64)
    z = []
    pols = {2: (7, 5), 3: (0o15, 0o17), 6: (0o133, 0o171)}[m]
    for b in u.T:
        v = (v >> 1) + (b.astype(np.int64) << m)
        for pol in pols:
            z.append(1 - 2 * (np.bitwise_count(v & pol).astype(np.int64) & 1))
    y = np.ascontiguousarray(np.array(z, dtype=np.float64).T + sigma * g.standard_normal((n, 2 * L_stages)))
    return y, u

def load_go(dll_name):
    go = c.CDLL('./' + dll_name).go56
    go.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    go.restype = None
    return go

def load_fxp(dll_name):
    go = c.CDLL('./' + dll_name).go56_fxp
    go.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    go.restype = None
    return go

def call_go(go, H, method, y, rank, L_stages):
    n = len(y)
    out = np.empty((n, L_stages), dtype=np.uint8)
    cost = np.empty(n, dtype=np.float64)
    st = np.empty((n, 4), dtype=np.float64)
    go(y.ctypes.data, H.ctypes.data, method, n, rank, out.ctypes.data, cost.ctypes.data, st.ctypes.data)
    return out, cost, st

def call_fxp(go, H, y, rank, pre_quant, L_stages=126):
    n = len(y)
    out = np.empty((n, L_stages), dtype=np.uint8)
    cost = np.empty(n, dtype=np.float64)
    st = np.empty((n, 4), dtype=np.float64)
    go(y.ctypes.data, H.ctypes.data, n, rank, pre_quant, out.ctypes.data, cost.ctypes.data, st.ctypes.data)
    return out, cost, st

def run_rep_main(rep):
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    rng = np.random.default_rng(4343 + rep)
    t0 = time.time()
    n_m = len(LABELS)
    for m in (6, 3, 2):
        L = 120 + m
        go_w = load_go(f'w57_{m}.dll')
        go_z = load_go(f'z57_{m}.dll')
        seed = 509000 + m
        sigma = np.random.default_rng(seed + 100).choice([0.85, 1.0, 1.15], (2048, 1))
        y, u = sim(seed, sigma, m, L, n=2048, r=16)
        H = make_H(m, L, 16)
        for B in (32, 16):
            ref_o, ref_c, _ = call_go(go_w, H, 0, y, B, L)
            ok = np.isfinite(ref_c)
            assert not ref_o[ok, 120:].any()
            assert np.array_equal(crc(ref_o[ok, :104].astype(np.int64), 16),
                                  ref_o[ok, 104:120].astype(np.int64) @ (1 << np.arange(15, -1, -1)))
            times = np.zeros((4, n_m, len(y)))
            for sw in range(-1, 4):
                for j in rng.permutation(n_m):
                    o, b, st = call_go(go_w, H, int(j), y, B, L)
                    assert np.array_equal(b, ref_c) and np.array_equal(o, ref_o), (rep, m, B, LABELS[j], (b != ref_c).sum(), (o != ref_o).any(1).sum())
                    if sw >= 0:
                        times[sw, j] = st[:, 0]
            meas = np.zeros((n_m, len(y), 3))
            if rep == 1:
                for j in range(n_m):
                    o, b, st = call_go(go_z, H, j, y, B, L)
                    assert np.array_equal(b, ref_c) and np.array_equal(o, ref_o), ('meas', m, B, LABELS[j])
                    meas[j] = st[:, 1:4]
                xx = np.rint(y * 1024.0)
                qout, qcost, _ = call_go(go_w, H, 0, xx, B, L)
                dif = []
                for j in range(n_m):
                    o, b, _ = call_go(go_w, H, j, xx, B, L)
                    assert np.array_equal(qcost, b), ('quant', m, B, LABELS[j])
                    dif.append(int((o != qout).any(1).sum()))
                if m == 6 and B == 32:
                    # Verify strict output scale invariance & degree-1 cost homogeneity across exact powers of two (2^{\pm 830}) and decimal 10^{\pm 250}!
                    for sc, tol in ((2.0**-830, 0.0), (2.0**830, 0.0), (1e-250, 1e-11), (1e250, 1e-11)):
                        ys = np.ascontiguousarray(y[:256] * sc)
                        o0, c0, _ = call_go(go_w, H, 0, ys, B, L)
                        fin = np.isfinite(c0)
                        assert np.array_equal(fin, np.isfinite(ref_c[:256]))
                        assert np.array_equal(o0[fin], ref_o[:256][fin])
                        nz = fin & (ref_c[:256] > 0)
                        rel_err = float(np.max(np.abs(c0[nz] / (ref_c[:256][nz] * sc) - 1.0)))
                        assert rel_err <= tol, ('homogeneity', sc, rel_err)
                        for mj in (2, 3, 4, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24):
                            os_, cs_, _ = call_go(go_w, H, mj, ys, B, L)
                            assert np.array_equal(cs_, c0) and np.array_equal(os_, o0), ('scale', sc, LABELS[mj])
                    print('  [Verified] Output scale invariance & exact degree-1 cost homogeneity at 2^{\pm 830} (0.0 err) and 10^{\pm 250} (<1e-11) across all 13 Order-1/2/Dual-QPT arms!', flush=True)
            else:
                qout = np.empty(0); qcost = np.empty(0); dif = []
            np.savez_compressed(out_data_path(f'v57_m{m}_r{B}_rep{rep}.npz'),
                                times=times, meas=meas, out=ref_o, cost=ref_c, u=u,
                                qout=qout, qcost=qcost, dif=dif, labels=LABELS)
        if m == 6:
            run_fxp_for_y(y, u, H, L, rep)
    print(f'[Rep {rep}] Main 25-method + int16 FXP sweep done in {time.time() - t0:.1f}s', flush=True)

def load_fxp_nib(dll_name):
    fn = c.CDLL('./' + dll_name).go60_fxp_nib
    fn.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    fn.restype = None
    return fn

def run_fxp_for_y(y, u, H, L, rep):
    fxp_w = load_fxp('w57_6.dll'); fxp_z = load_fxp('z57_6.dll')
    nib_w = load_fxp_nib('w57_6.dll'); nib_z = load_fxp_nib('z57_6.dll')
    rng = np.random.default_rng(6000 + rep)
    for B in (32, 16):
        ftimes = np.zeros((4, 3, len(y)))
        ref_fo = ref_fc = None
        for sw in range(-1, 4):
            for mode in rng.permutation(3):
                if mode < 2:
                    fo, fc, fst = call_fxp(fxp_w, H, y, B, 1 - mode, L)
                else:
                    fo, fc, fst = call_fxp(nib_w, H, y, B, 1, L)
                okf = np.isfinite(fc)
                assert not fo[okf, 120:].any()
                assert np.array_equal(crc(fo[okf, :104].astype(np.int64), 16),
                                      fo[okf, 104:120].astype(np.int64) @ (1 << np.arange(15, -1, -1)))
                if ref_fo is None: ref_fo, ref_fc = fo.copy(), fc.copy()
                else: assert np.array_equal(fo, ref_fo) and np.array_equal(fc, ref_fc), ('FXP exactness', B, mode)
                if sw >= 0: ftimes[sw, mode] = fst[:, 0]
        fmeas = np.zeros((3, len(y), 3))
        if rep == 1:
            for mode in range(3):
                fn = fxp_z if mode < 2 else nib_z
                pq = (1 - mode) if mode < 2 else 1
                fo, fc, fst = call_fxp(fn, H, y, B, pq, L)
                assert np.array_equal(fo, ref_fo) and np.array_equal(fc, ref_fc)
                fmeas[mode] = fst[:, 1:4]
        np.savez_compressed(out_data_path(f'v57_fxp_r{B}_rep{rep}.npz'),
                            times=ftimes, meas=fmeas, out=ref_fo, cost=ref_fc, u=u)

def run_rep_fxp(rep):
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    t0 = time.time()
    L = 126; seed = 509006
    sigma = np.random.default_rng(seed + 100).choice([0.85, 1.0, 1.15], (2048, 1))
    y, u = sim(seed, sigma, 6, L, n=2048, r=16)
    H = make_H(6, L, 16)
    run_fxp_for_y(y, u, H, L, rep)
    print(f'[Rep {rep}] 3-mode int16 FXP (Tie-Safe B8 + 4b DualNib) done in {time.time() - t0:.1f}s', flush=True)

def run_rep_256(rep):
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    rng = np.random.default_rng(5600 + rep)
    t0 = time.time()
    L = 256
    go_w = load_go('w57_256.dll')
    go_z = load_go('z57_256.dll')
    seed = 540256
    sigma = np.random.default_rng(seed + 100).choice([0.85, 1.0, 1.15], (2048, 1))
    y, u = sim(seed, sigma, 6, L, n=2048, r=16)
    H = make_H(6, L, 16)
    sub_methods = [0, 1, 2, 3, 4, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    sub_labels = [LABELS[i] for i in sub_methods]
    B = 32
    ref_o, ref_c, _ = call_go(go_w, H, 0, y, B, L)
    ok = np.isfinite(ref_c)
    assert not ref_o[ok, 250:].any()
    assert np.array_equal(crc(ref_o[ok, :234].astype(np.int64), 16),
                          ref_o[ok, 234:250].astype(np.int64) @ (1 << np.arange(15, -1, -1)))
    times = np.zeros((4, len(sub_methods), len(y)))
    for sw in range(-1, 4):
        for idx in rng.permutation(len(sub_methods)):
            mj = sub_methods[idx]
            o, b, st = call_go(go_w, H, mj, y, B, L)
            assert np.array_equal(b, ref_c) and np.array_equal(o, ref_o), ('L256', rep, sub_labels[idx])
            if sw >= 0:
                times[sw, idx] = st[:, 0]
    meas = np.zeros((len(sub_methods), len(y), 3))
    if rep == 1:
        for idx, mj in enumerate(sub_methods):
            o, b, st = call_go(go_z, H, mj, y, B, L)
            assert np.array_equal(b, ref_c) and np.array_equal(o, ref_o), ('L256 meas', sub_labels[idx])
            meas[idx] = st[:, 1:4]
    np.savez_compressed(out_data_path(f'v57_L256_rep{rep}.npz'),
                        times=times, meas=meas, out=ref_o, cost=ref_c, u=u,
                        methods=sub_methods, labels=sub_labels)
    print(f'[Rep {rep}] L=256 Flagless 16-method benchmark done in {time.time() - t0:.1f}s', flush=True)

def compute_logZ_ex(y, sig):
    N = len(y); S = 64
    c0 = np.zeros((S, 2)); c1 = np.zeros((S, 2))
    for q in range(S):
        for b in (0, 1):
            reg = q | (b << 6)
            c0[q, b] = 1 - 2*(bin(reg & 0o133).count('1') & 1)
            c1[q, b] = 1 - 2*(bin(reg & 0o171).count('1') & 1)
    p0 = np.array([2*(q & 31) for q in range(S)]); p1 = p0 + 1; bit = np.array([q >> 5 for q in range(S)])
    s0_p0 = c0[p0, bit]; s1_p0 = c1[p0, bit]; s0_p1 = c0[p1, bit]; s1_p1 = c1[p1, bit]
    inv_s2 = 1.0 / (sig * sig)
    out = np.empty(N, dtype=np.float64)
    BS = 4096
    for s in range(0, N, BS):
        yb = y[s:s+BS]; nb = len(yb)
        lA = np.full((nb, S), -np.inf); lA[:, 0] = 0.0
        mA = np.full((nb, S), -np.inf); mA[:, 0] = 0.0
        for t in range(126):
            y0 = yb[:, 2*t:2*t+1] * inv_s2; y1 = yb[:, 2*t+1:2*t+2] * inv_s2
            a0 = lA[:, p0] + y0*s0_p0 + y1*s1_p0
            a1 = lA[:, p1] + y0*s0_p1 + y1*s1_p1
            mx = np.maximum(a0, a1)
            with np.errstate(invalid='ignore'):
                diff = np.where(np.isfinite(mx), np.abs(a0 - a1), np.inf)
            lA = np.where(np.isfinite(mx), mx + np.log1p(np.exp(-diff)), -np.inf)
            mA = np.maximum(mA[:, p0] + y0*s0_p0 + y1*s1_p0, mA[:, p1] + y0*s0_p1 + y1*s1_p1)
            if t >= 120:
                lA[:, 32:] = -np.inf; mA[:, 32:] = -np.inf
        out[s:s+BS] = lA[:, 0] - mA[:, 0]
    return out

def compute_logZ_quot16(y, H, sig):
    # Exact 4-bit Quotient Log-MAP partition excess: log sum_{x in C_conv : (H x)&15 == 0} exp(-(J(x)-J(x0))/sig^2)
    N = len(y); S = 64
    c0 = np.zeros((S, 2)); c1 = np.zeros((S, 2))
    for q in range(S):
        for b in (0, 1):
            reg = q | (b << 6)
            c0[q, b] = 1 - 2*(bin(reg & 0o133).count('1') & 1)
            c1[q, b] = 1 - 2*(bin(reg & 0o171).count('1') & 1)
    p0 = np.array([2*(q & 31) for q in range(S)]); p1 = p0 + 1; bit = np.array([q >> 5 for q in range(S)])
    s0_p0 = c0[p0, bit]; s1_p0 = c1[p0, bit]; s0_p1 = c0[p1, bit]; s1_p1 = c1[p1, bit]
    inv_s2 = 1.0 / (sig * sig)
    h4 = (H[:126] & 15).astype(np.int32)
    htgt = int(H[126] & 15)
    out = np.empty(N, dtype=np.float64)
    BS = 512
    for s in range(0, N, BS):
        yb = y[s:s+BS]; nb = len(yb)
        lA = np.full((nb, S, 16), -np.inf); lA[:, 0, 0] = 0.0
        mA = np.full((nb, S), -np.inf); mA[:, 0] = 0.0
        for t in range(126):
            y0 = yb[:, 2*t:2*t+1] * inv_s2; y1 = yb[:, 2*t+1:2*t+2] * inv_s2
            a0 = lA[:, p0, :] + (y0*s0_p0 + y1*s1_p0)[:, :, None]
            a1 = lA[:, p1, :] + (y0*s0_p1 + y1*s1_p1)[:, :, None]
            mx = np.maximum(a0, a1)
            with np.errstate(invalid='ignore'):
                diff = np.where(np.isfinite(mx), np.abs(a0 - a1), np.inf)
            lN = np.where(np.isfinite(mx), mx + np.log1p(np.exp(-diff)), -np.inf)
            ht = h4[t]
            if ht != 0:
                perm = np.arange(16) ^ ht
                lN[:, 32:, :] = lN[:, 32:, :][:, :, perm]
            lA = lN
            mA = np.maximum(mA[:, p0] + y0*s0_p0 + y1*s1_p0, mA[:, p1] + y0*s0_p1 + y1*s1_p1)
            if t >= 120:
                lA[:, 32:, :] = -np.inf; mA[:, 32:] = -np.inf
        out[s:s+BS] = lA[:, 0, htgt] - mA[:, 0]
    return out

def run_snr_sweep():
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    t0 = time.time()
    L = 126
    R_eff = 104.0 / 252.0
    go_w = load_go('w57_6.dll')
    fxp_w = load_fxp('w57_6.dll')
    H = make_H(6, L, 16)
    ebn0_db = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
    n_words_list = [16384, 16384, 32768, 65536, 131072, 131072, 131072, 131072]
    ranks = [8, 16, 32]
    # fer_counts: [snr, mode, 3=(N, fer_cnt, uer_cnt)]
    # 0=Vit, 1=r8, 2=r16, 3=r32(f64), 4=r32(i16),
    # 5=Supercode eta_conv<=8.09, 6=Supercode eta_conv<=7.09,
    # 7=Quotient-16 eta_pi1<=5.32, 8=Quotient-16 eta_pi1<=4.32
    fer_counts = np.zeros((len(ebn0_db), 9, 3), dtype=np.int64)
    # paired_mcnemar: [snr, 4=(fer_n01, fer_n10, uer_n01, uer_n10)] where n01 = f64 ok & i16 fail, n10 = f64 fail & i16 ok
    paired_mcnemar = np.zeros((len(ebn0_db), 4), dtype=np.int64)
    lat_methods = [0, 4, 12, 16, 21]
    lat_labels = ['A*', 'A*-FP-QPT', 'Post-255', 'SB-Post-255', 'SB-Post-255-QPT', 'FXP-SB-Post-QPT']
    lat_mean = np.zeros((len(ebn0_db), len(lat_labels)))
    lat_med  = np.zeros((len(ebn0_db), len(lat_labels)))
    lat_p99  = np.zeros((len(ebn0_db), len(lat_labels)))
    crc_fail_rate = np.zeros(len(ebn0_db))

    for si, (eb, nw) in enumerate(zip(ebn0_db, n_words_list)):
        sig = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (eb / 10.0))))
        y, u = sim(650000 + si * 1000, sig, 6, L, n=nw, r=16)
        o32 = None; c32 = None
        for ri, rk in enumerate(ranks):
            o, cost, _ = call_go(go_w, H, 21, y, rk, L)
            if ri == 0:
                vit_ok = (cost == 0.0)
                vit_eq = (o == u).all(axis=1)
                fer_counts[si, 0] = [nw, int((~(vit_ok & vit_eq)).sum()), int((vit_ok & ~vit_eq).sum())]
            ok = np.isfinite(cost)
            eq = (o == u).all(axis=1)
            fer_counts[si, ri + 1] = [nw, int((~(ok & eq)).sum()), int((ok & ~eq).sum())]
            if rk == 32:
                o32, c32 = o, cost
        fo, fc, _ = call_fxp(fxp_w, H, y, 32, 1, L)
        fok = np.isfinite(fc); feq = (fo == u).all(axis=1)
        fer_counts[si, 4] = [nw, int((~(fok & feq)).sum()), int((fok & ~feq).sum())]
        # Exact paired McNemar discordant counts (f64 vs i16)
        ok32 = np.isfinite(c32); eq32 = (o32 == u).all(axis=1)
        f64_fail = ~(ok32 & eq32); i16_fail = ~(fok & feq)
        f64_uer  = (ok32 & ~eq32); i16_uer  = (fok & ~feq)
        paired_mcnemar[si] = [
            int((~f64_fail &  i16_fail).sum()),
            int(( f64_fail & ~i16_fail).sum()),
            int((~f64_uer  &  i16_uer ).sum()),
            int(( f64_uer  & ~i16_uer ).sum()),
        ]
        # Deferred Exact Supercode (eta_conv) AND 4-bit Quotient (eta_pi1) Bayes-Forney certificates
        fb = ok32 & (c32 > 0.0)
        sc_conv = np.full(nw, -1e9); sc_q16 = np.full(nw, -1e9)
        if fb.any():
            lz_conv = compute_logZ_ex(y[fb], sig)
            lz_q16  = compute_logZ_quot16(y[fb], H, sig)
            eta_conv = lz_conv + c32[fb] / (sig * sig)
            eta_q16  = lz_q16  + c32[fb] / (sig * sig)
            assert (eta_q16 <= eta_conv + 1e-10).all() and (eta_q16 >= -1e-10).all()
            sc_conv[fb] = eta_conv
            sc_q16[fb]  = eta_q16
        for ti, tau in enumerate((16.0*np.log(2.0) - 3.0, 16.0*np.log(2.0) - 4.0)):
            acc = ok32 & ((c32 == 0.0) | (sc_conv <= tau))
            fer_counts[si, 5 + ti] = [nw, int((~(acc & eq32)).sum()), int((acc & ~eq32).sum())]
        for ti, tau in enumerate((12.0*np.log(2.0) - 3.0, 12.0*np.log(2.0) - 4.0)):
            acc = ok32 & ((c32 == 0.0) | (sc_q16 <= tau))
            fer_counts[si, 7 + ti] = [nw, int((~(acc & eq32)).sum()), int((acc & ~eq32).sum())]

        y_lat = np.ascontiguousarray(y[:4096])
        _, c_ref, _ = call_go(go_w, H, 21, y_lat, 32, L)
        crc_fail_rate[si] = float((c_ref > 0.0).mean())
        rng = np.random.default_rng(7700 + si)
        ts = np.zeros((3, len(lat_labels), len(y_lat)))
        for sw in range(-1, 3):
            for idx in rng.permutation(len(lat_labels)):
                if idx < len(lat_methods):
                    _, _, st = call_go(go_w, H, lat_methods[idx], y_lat, 32, L)
                else:
                    _, _, st = call_fxp(fxp_w, H, y_lat, 32, 1, L)
                if sw >= 0:
                    ts[sw, idx] = st[:, 0]
        for idx in range(len(lat_labels)):
            flat = ts[:, idx, :].ravel()
            lat_mean[si, idx] = flat.mean()
            lat_med[si, idx]  = np.median(flat)
            lat_p99[si, idx]  = np.percentile(flat, 99)
        print(f'  SNR {eb:.1f} dB (N={nw:6d}): Mean(Post/SB1/QPT/FXP)={lat_mean[si,2]:.2f}/{lat_mean[si,3]:.2f}/{lat_mean[si,4]:.2f}/{lat_mean[si,5]:.2f}us | p99={lat_p99[si,2]:.1f}/{lat_p99[si,3]:.1f}/{lat_p99[si,4]:.1f}/{lat_p99[si,5]:.1f}us | UER(r32/i16/SC1/SC2/Q1/Q2)={fer_counts[si,3,2]}/{fer_counts[si,4,2]}/{fer_counts[si,5,2]}/{fer_counts[si,6,2]}/{fer_counts[si,7,2]}/{fer_counts[si,8,2]} | McN({paired_mcnemar[si,0]},{paired_mcnemar[si,1]})', flush=True)

    np.savez_compressed(out_data_path('v57_snr_sweep.npz'),
                        ebn0_db=ebn0_db, R_eff=R_eff, fer_counts=fer_counts,
                        paired_mcnemar=paired_mcnemar,
                        lat_labels=lat_labels, lat_mean=lat_mean, lat_med=lat_med,
                        lat_p99=lat_p99, crc_fail_rate=crc_fail_rate)
    print(f'[SNR Sweep] Completed in {time.time() - t0:.1f}s', flush=True)

def run_tbcc():
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    tb = c.CDLL('./w57_6.dll').go57_tbcc
    tb.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p]
    tb.restype = None
    # 64-state rate-1/2 zero-tail TBCC: L=120, K_info=104, CRC-16, 0 tail bits (R_eff = 104/240 = 0.4333)
    L_tb = 120; R_tb = 104.0 / 240.0
    a0 = crc(np.zeros((1, 104), dtype=np.int64), 16)[0]
    H_tb = np.r_[crc(np.eye(104, dtype=np.int64), 16) ^ a0, 1 << np.arange(15, -1, -1), a0].astype(np.uint16)
    ebn0_tb = np.array([1.5, 2.0, 2.5, 3.0, 4.0])
    stats_tb = np.zeros((len(ebn0_tb), 4))
    for si, eb in enumerate(ebn0_tb):
        sig = np.sqrt(1.0 / (2.0 * R_tb * (10.0 ** (eb / 10.0))))
        g = np.random.default_rng(88000 + si * 100)
        n = 2048
        x = g.integers(2, size=(n, 104), dtype=np.int64)
        cv = crc(x, 16)
        u = np.c_[x, (cv[:, None] >> np.arange(15, -1, -1)) & 1].astype(np.int64)
        # Tail-biting initial state = last 6 bits of u (bits 114..119)
        v = np.zeros(n, dtype=np.int64)
        for k in range(6):
            v = (v >> 1) + (u[:, L_tb - 6 + k] << 6)
        z = []
        for b in u.T:
            v = (v >> 1) + (b << 6)
            for pol in (0o133, 0o171):
                z.append(1 - 2 * (np.bitwise_count(v & pol).astype(np.int64) & 1))
        y = np.ascontiguousarray(np.array(z, dtype=np.float64).T + sig * g.standard_normal((n, 2 * L_tb)))
        st = np.zeros(4, dtype=np.float64)
        tb(y.ctypes.data, H_tb.ctypes.data, n, 32, st.ctypes.data) # warmup
        tb(y.ctypes.data, H_tb.ctypes.data, n, 32, st.ctypes.data)
        stats_tb[si] = st
        pruned_pct = 100.0 * (1.0 - st[2] / 64.0) if st[2] > 0 else 100.0
        print(f'  TBCC Eb/N0={eb:.1f} dB (N={n}): WAVA_T0={st[0]:.2f}us, WAVA_pass={100*st[3]:.2f}%, 64-wrap_scan={st[1]:.1f}us, surv_wraps={st[2]:.1f}/64 ({pruned_pct:.1f}% pruned)', flush=True)
    np.savez_compressed(out_data_path('v57_tbcc.npz'), ebn0_db=ebn0_tb, R_eff=R_tb, stats=stats_tb)
    print('[TBCC] Saved v57_tbcc.npz!', flush=True)

def run_forney_ext():
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    t0 = time.time()
    L = 126; R_eff = 104.0 / 252.0
    dll = c.CDLL('./w57_6.dll')
    go_w = load_go('w57_6.dll')
    fn_forney = dll.go59_forney
    fn_forney.argtypes = [c.c_void_p, c.c_void_p, c.c_double, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    fn_forney.restype = None
    fn_slvd = dll.go59_slvd_list
    fn_slvd.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]
    fn_slvd.restype = None
    H = make_H(6, L, 16)

    # 1. Exact C/AVX2 timing & verification of Proposition 9 (Supercode & Quotient-16)
    sig15 = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (1.5 / 10.0))))
    y15, u15 = sim(651000, sig15, 6, L, n=16384, r=16)
    o32_15, c32_15, _ = call_go(go_w, H, 21, y15, 32, L)
    ok32_15 = np.isfinite(c32_15); eq32_15 = (o32_15 == u15).all(axis=1)
    fb15 = ok32_15 & (c32_15 > 0.0)
    y_fb = np.ascontiguousarray(y15[fb15][:1024])
    n_fb = len(y_fb)
    out_sc = np.zeros(n_fb, dtype=np.float64)
    out_q16 = np.zeros(n_fb, dtype=np.float64)
    ftimes = np.zeros(2, dtype=np.float64)
    # Cross-check exact C against NumPy on first 128 fallback frames
    fn_forney(y_fb[:128].ctypes.data, H.ctypes.data, sig15, 128, out_sc.ctypes.data, out_q16.ctypes.data, ftimes.ctypes.data)
    ref_sc = compute_logZ_ex(y_fb[:128], sig15)
    ref_q16 = compute_logZ_quot16(y_fb[:128], H, sig15)
    err_sc = float(np.max(np.abs(out_sc[:128] - ref_sc)))
    err_q16 = float(np.max(np.abs(out_q16[:128] - ref_q16)))
    assert err_sc < 1e-11 and err_q16 < 1e-11, (err_sc, err_q16)
    # Warmup + 3 timed passes on 1024 fallback frames
    t_runs = np.zeros((3, 2))
    fn_forney(y_fb.ctypes.data, H.ctypes.data, sig15, n_fb, out_sc.ctypes.data, out_q16.ctypes.data, ftimes.ctypes.data)
    for r in range(3):
        fn_forney(y_fb.ctypes.data, H.ctypes.data, sig15, n_fb, out_sc.ctypes.data, out_q16.ctypes.data, ftimes.ctypes.data)
        t_runs[r] = ftimes
    forney_us = np.median(t_runs, axis=0)
    print(f'[Forney C] Verified vs NumPy (max err SC={err_sc:.2e}, Q16={err_q16:.2e}) | C single-call: SC={forney_us[0]:.1f} us, Q16={forney_us[1]:.1f} us', flush=True)

    # 2. SNR-mismatch sensitivity of Proposition 9 at 1.5 dB (N=16384) and 2.5 dB (N=32768)
    mismatch_db = np.array([-2.0, -1.0, 0.0, +1.0, +2.0])
    # shape: [snr_idx(0=1.5,1=2.5), mismatch_idx, 4=(sc_fer, sc_uer, q16_fer, q16_uer)]
    mismatch_res = np.zeros((2, len(mismatch_db), 4), dtype=np.int64)
    tau_sc = 16.0 * np.log(2.0) - 3.0
    tau_q16 = 12.0 * np.log(2.0) - 3.0
    sig25 = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (2.5 / 10.0))))
    y25, u25 = sim(653000, sig25, 6, L, n=32768, r=16)
    o32_25, c32_25, _ = call_go(go_w, H, 21, y25, 32, L)
    ok32_25 = np.isfinite(c32_25); eq32_25 = (o32_25 == u25).all(axis=1)
    datasets = [(1.5, sig15, y15, ok32_15, eq32_15, c32_15), (2.5, sig25, y25, ok32_25, eq32_25, c32_25)]
    for si, (eb, sig_true, yy, ok, eq, cc) in enumerate(datasets):
        fb = ok & (cc > 0.0)
        yf = np.ascontiguousarray(yy[fb])
        nf = len(yf)
        for mi, ddb in enumerate(mismatch_db):
            # Estimated SNR = true SNR + ddb  =>  hat_sig^2 = sig_true^2 * 10^(-ddb/10)
            sig_hat = sig_true * (10.0 ** (-ddb / 20.0))
            sc_v = np.zeros(nf, dtype=np.float64)
            q16_v = np.zeros(nf, dtype=np.float64)
            tmp_t = np.zeros(2, dtype=np.float64)
            fn_forney(yf.ctypes.data, H.ctypes.data, sig_hat, nf, sc_v.ctypes.data, q16_v.ctypes.data, tmp_t.ctypes.data)
            eta_sc = sc_v + cc[fb] / (sig_hat * sig_hat)
            eta_q16 = q16_v + cc[fb] / (sig_hat * sig_hat)
            s_all = np.full(len(yy), -1e9); q_all = np.full(len(yy), -1e9)
            s_all[fb] = eta_sc; q_all[fb] = eta_q16
            acc_sc = ok & ((cc == 0.0) | (s_all <= tau_sc))
            acc_q16 = ok & ((cc == 0.0) | (q_all <= tau_q16))
            mismatch_res[si, mi] = [
                int((~(acc_sc & eq)).sum()), int((acc_sc & ~eq).sum()),
                int((~(acc_q16 & eq)).sum()), int((acc_q16 & ~eq).sum()),
            ]
        print(f'[Mismatch {eb:.1f} dB (N={len(yy)}, raw FER={(~(ok&eq)).sum()}/UER={(ok&~eq).sum()})]:', flush=True)
        for mi, ddb in enumerate(mismatch_db):
            r_m = mismatch_res[si, mi]
            print(f'  est_err={ddb:+.1f} dB: SC FER={r_m[0]:4d} UER={r_m[1]:2d} | Q16 FER={r_m[2]:4d} UER={r_m[3]:2d}', flush=True)

    # 3. External reference: Exact L_list-capped SLVD vs Rank-32 Closed Ball at 1.5, 2.0, 2.5 dB (N=8192)
    slvd_snrs = np.array([1.5, 2.0, 2.5])
    list_sizes = np.array([16, 32, 64, 128, 256])
    # slvd_counts: [snr, len(list_sizes)+1 (last=rank32 closed ball), 2=(fer, uer)]
    slvd_counts = np.zeros((len(slvd_snrs), len(list_sizes) + 1, 2), dtype=np.int64)
    # slvd_lat: [snr, 4=(SLVD-32, SLVD-64, SLVD-128, SB-Post-255-QPT), 2=(mean_us, p99_us)]
    slvd_lat = np.zeros((len(slvd_snrs), 4, 2), dtype=np.float64)
    N_ext = 8192
    for si, eb in enumerate(slvd_snrs):
        sig = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (eb / 10.0))))
        ye, ue = sim(690000 + si * 1000, sig, 6, L, n=N_ext, r=16)
        o_cb, c_cb, st_cb = call_go(go_w, H, 21, ye, 32, L) # warmup
        o_cb, c_cb, st_cb = call_go(go_w, H, 21, ye, 32, L)
        ok_cb = np.isfinite(c_cb); eq_cb = (o_cb == ue).all(axis=1)
        slvd_counts[si, -1] = [int((~(ok_cb & eq_cb)).sum()), int((ok_cb & ~eq_cb).sum())]
        slvd_lat[si, 3] = [float(st_cb[:, 0].mean()), float(np.percentile(st_cb[:, 0], 99))]

        out_s = np.zeros((N_ext, L), dtype=np.uint8)
        cost_s = np.zeros(N_ext, dtype=np.float64)
        pops_s = np.zeros(N_ext, dtype=np.int32)
        tm_s = np.zeros(N_ext, dtype=np.float64)
        fn_slvd(ye.ctypes.data, H.ctypes.data, N_ext, 256, out_s.ctypes.data, cost_s.ctypes.data, pops_s.ctypes.data, tm_s.ctypes.data)
        eq_s = (out_s == ue).all(axis=1)
        for li, Lcap in enumerate(list_sizes):
            ok_l = (pops_s > 0) & (pops_s <= Lcap)
            slvd_counts[si, li] = [int((~(ok_l & eq_s)).sum()), int((ok_l & ~eq_s).sum())]
        # Direct timing for L_list = 32, 64, 128 on first 2048 words (warmup + timed)
        y2k = np.ascontiguousarray(ye[:2048])
        for ci, Lcap in enumerate((32, 64, 128)):
            fn_slvd(y2k.ctypes.data, H.ctypes.data, 2048, Lcap, out_s.ctypes.data, cost_s.ctypes.data, pops_s.ctypes.data, tm_s.ctypes.data)
            fn_slvd(y2k.ctypes.data, H.ctypes.data, 2048, Lcap, out_s.ctypes.data, cost_s.ctypes.data, pops_s.ctypes.data, tm_s.ctypes.data)
            slvd_lat[si, ci] = [float(tm_s[:2048].mean()), float(np.percentile(tm_s[:2048], 99))]
        print(f'[Ext SLVD {eb:.1f} dB, N={N_ext}] FER(L=16/32/64/128/256 | Rank32-Ball) = '
              f'{slvd_counts[si,0,0]}/{slvd_counts[si,1,0]}/{slvd_counts[si,2,0]}/{slvd_counts[si,3,0]}/{slvd_counts[si,4,0]} | {slvd_counts[si,5,0]} '
              f'|| p99(L32/64/128 | QPT)={slvd_lat[si,0,1]:.1f}/{slvd_lat[si,1,1]:.1f}/{slvd_lat[si,2,1]:.1f} | {slvd_lat[si,3,1]:.1f} us', flush=True)

    np.savez_compressed(out_data_path('v59_forney_ext.npz'),
                        forney_us=forney_us, mismatch_db=mismatch_db, mismatch_res=mismatch_res,
                        slvd_snrs=slvd_snrs, list_sizes=list_sizes, slvd_counts=slvd_counts, slvd_lat=slvd_lat)
    print(f'[Ext Audit] Saved v59_forney_ext.npz in {time.time() - t0:.1f}s!', flush=True)

def run_v60_innovations():
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    t0 = time.time()
    L = 126; R_eff = 104.0 / 252.0
    dll6 = c.CDLL('./w57_6.dll')
    go_w = load_go('w57_6.dll')
    f_exact = dll6.go59_forney
    f_avx2  = dll6.go60_forney_avx2
    f_exact.argtypes = f_avx2.argtypes = [c.c_void_p, c.c_void_p, c.c_double, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    f_exact.restype = f_avx2.restype = None
    H = make_H(6, L, 16)

    # 1. Verify Register-Only Jensen-Convex AVX2 Prop. 9 across ALL fallback frames at 1.5 dB (N=16384)!
    sig15 = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (1.5 / 10.0))))
    y15, u15 = sim(651000, sig15, 6, L, n=16384, r=16)
    o32, c32, _ = call_go(go_w, H, 21, y15, 32, L)
    ok32 = np.isfinite(c32); eq32 = (o32 == u15).all(axis=1)
    fb = ok32 & (c32 > 0.0)
    yf = np.ascontiguousarray(y15[fb]); nf = len(yf)
    sc_ex = np.zeros(nf); q16_ex = np.zeros(nf); t_ex = np.zeros(2)
    sc_av = np.zeros(nf); q16_av = np.zeros(nf); t_av = np.zeros(2)
    # Exact scalar check on all nf fallback frames (takes ~12s) + 3-pass AVX2 timing on first 1024
    f_exact(yf.ctypes.data, H.ctypes.data, sig15, nf, sc_ex.ctypes.data, q16_ex.ctypes.data, t_ex.ctypes.data)
    f_avx2(yf.ctypes.data, H.ctypes.data, sig15, nf, sc_av.ctypes.data, q16_av.ctypes.data, t_av.ctypes.data)
    dsc = sc_av - sc_ex; dq = q16_av - q16_ex
    viol_sc = int((dsc < 0.0).sum()); viol_q16 = int((dq < 0.0).sum())
    assert viol_sc == 0 and viol_q16 == 0, (viol_sc, viol_q16, dsc.min(), dq.min())
    # Check FER/UER on all 16,384 words at 1.5 dB (exact vs Jensen-AVX2)
    tau_sc = 16.0 * np.log(2.0) - 3.0; tau_q16 = 12.0 * np.log(2.0) - 3.0
    def eval_fu(lz, tau):
        s_all = np.full(len(y15), -1e9); s_all[fb] = lz + c32[fb] / (sig15 * sig15)
        acc = ok32 & ((c32 == 0.0) | (s_all <= tau))
        return [int((~(acc & eq32)).sum()), int((acc & ~eq32).sum())]
    fu_sc_ex = eval_fu(sc_ex, tau_sc); fu_sc_av = eval_fu(sc_av, tau_sc)
    fu_q_ex  = eval_fu(q16_ex, tau_q16); fu_q_av  = eval_fu(q16_av, tau_q16)
    # Clean paired timing (warmup + 5 passes on first 1024 fallback frames)
    n_t = min(1024, nf)
    t_ex_runs = np.zeros((3, 2)); t_av_runs = np.zeros((5, 2))
    f_exact(yf[:n_t].ctypes.data, H.ctypes.data, sig15, n_t, sc_ex.ctypes.data, q16_ex.ctypes.data, t_ex.ctypes.data)
    for r in range(3):
        f_exact(yf[:n_t].ctypes.data, H.ctypes.data, sig15, n_t, sc_ex.ctypes.data, q16_ex.ctypes.data, t_ex.ctypes.data)
        t_ex_runs[r] = t_ex
    f_avx2(yf[:n_t].ctypes.data, H.ctypes.data, sig15, n_t, sc_av.ctypes.data, q16_av.ctypes.data, t_av.ctypes.data)
    for r in range(5):
        f_avx2(yf[:n_t].ctypes.data, H.ctypes.data, sig15, n_t, sc_av.ctypes.data, q16_av.ctypes.data, t_av.ctypes.data)
        t_av_runs[r] = t_av
    us_exact = np.median(t_ex_runs, axis=0)
    us_avx2  = np.median(t_av_runs, axis=0)
    print(f'[Jensen-AVX2 Prop.9] Verified {nf} fallbacks (0 violations! SC slack med={np.median(dsc):+.4f}/max={dsc.max():+.4f}; Q16 med={np.median(dq):+.4f}/max={dq.max():+.4f})', flush=True)
    print(f'  Exact C: SC={us_exact[0]:.1f} us, Q16={us_exact[1]:.1f} us | Jensen-AVX2: SC={us_avx2[0]:.2f} us ({us_exact[0]/us_avx2[0]:.1f}x), Q16={us_avx2[1]:.2f} us ({us_exact[1]/us_avx2[1]:.1f}x)', flush=True)
    print(f'  1.5dB FER/UER (N=16384): SC exact={fu_sc_ex} vs AVX2={fu_sc_av} | Q16 exact={fu_q_ex} vs AVX2={fu_q_av}', flush=True)

    # 2. Quotient Bit-Width & Dimension Pareto (L=126 & L=256, 64-state r=32, 4 randomized sweeps + measured!)
    pareto_labels = ['Dual-QPT-16x2 (8b)', 'Dual-QPT-Nib (4b)', 'Quad-QPT-Nib (16b/4b)', 'Quad-QPT-8b (16b/8b)']
    # shape [2 (L=126,L=256), 4 modes, 7=(med, p99, wm_p99, wm_max, KiB, nodes, edges)]
    pareto_stats = np.zeros((2, 4, 7), dtype=np.float64)
    rng = np.random.default_rng(6060)
    for li, (Lx, seed, dt, dm) in enumerate([(126, 509006, 'w57_6.dll', 'z57_6.dll'), (256, 540256, 'w57_256.dll', 'z57_256.dll')]):
        sigma = np.random.default_rng(seed + 100).choice([0.85, 1.0, 1.15], (2048, 1))
        yx, _ = sim(seed, sigma, 6, Lx, n=2048, r=16)
        Hx = make_H(6, Lx, 16)
        ft = c.CDLL('./' + dt).go60_qpt_pareto; fm = c.CDLL('./' + dm).go60_qpt_pareto
        ft.argtypes = fm.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
        ts = np.zeros((4, 4, 2048))
        ref_o = ref_c = None
        for sw in range(-1, 4):
            for mode in rng.permutation(4):
                o = np.zeros((2048, Lx), dtype=np.uint8); co = np.zeros(2048); st = np.zeros((2048, 4))
                ft(yx.ctypes.data, Hx.ctypes.data, int(mode), 2048, 32, o.ctypes.data, co.ctypes.data, st.ctypes.data)
                if ref_o is None: ref_o, ref_c = o.copy(), co.copy()
                else: assert np.array_equal(o, ref_o) and np.array_equal(co, ref_c), ('Pareto exact', Lx, mode)
                if sw >= 0: ts[sw, mode] = st[:, 0]
        for mode in range(4):
            o = np.zeros((2048, Lx), dtype=np.uint8); co = np.zeros(2048); st = np.zeros((2048, 4))
            fm(yx.ctypes.data, Hx.ctypes.data, mode, 2048, 32, o.ctypes.data, co.ctypes.data, st.ctypes.data)
            assert np.array_equal(o, ref_o) and np.array_equal(co, ref_c)
            wm = np.median(ts[:, mode, :], axis=0)
            pareto_stats[li, mode] = [
                np.median(ts[:, mode, :]), np.percentile(ts[:, mode, :], 99),
                np.percentile(wm, 99), wm.max(),
                st[:, 1].max() / 1024.0, st[:, 2].max(), st[:, 3].max()
            ]
            s = pareto_stats[li, mode]
            print(f'  [Pareto L={Lx}] {pareto_labels[mode]:22s}: Med={s[0]:5.1f} WM-p99={s[2]:5.1f} Max={s[3]:5.1f} KiB={s[4]:5.1f} Nodes={int(s[5]):4d} Edges={int(s[6]):5d}', flush=True)

    np.savez_compressed(out_data_path('v60_innovations.npz'),
                        n_fb_checked=nf, us_exact=us_exact, us_avx2=us_avx2,
                        slack_sc=np.array([dsc.min(), np.median(dsc), dsc.max()]),
                        slack_q16=np.array([dq.min(), np.median(dq), dq.max()]),
                        fu_sc_ex=np.array(fu_sc_ex), fu_sc_av=np.array(fu_sc_av),
                        fu_q_ex=np.array(fu_q_ex), fu_q_av=np.array(fu_q_av),
                        pareto_labels=pareto_labels, pareto_stats=pareto_stats)
    print(f'[V60 Innovations] Saved v60_innovations.npz in {time.time() - t0:.1f}s!', flush=True)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'all':
        for rep in (1, 2, 3):
            subprocess.check_call([sys.executable, __file__, 'main', str(rep)])
        for rep in (1, 2, 3):
            subprocess.check_call([sys.executable, __file__, 'l256', str(rep)])
        subprocess.check_call([sys.executable, __file__, 'snr'])
        subprocess.check_call([sys.executable, __file__, 'tbcc'])
        subprocess.check_call([sys.executable, __file__, 'ext'])
        subprocess.check_call([sys.executable, __file__, 'v60'])
    elif cmd == 'main':
        run_rep_main(int(sys.argv[2]))
    elif cmd == 'fxp':
        run_rep_fxp(int(sys.argv[2]))
    elif cmd == 'l256':
        run_rep_256(int(sys.argv[2]))
    elif cmd == 'snr':
        run_snr_sweep()
    elif cmd == 'tbcc':
        run_tbcc()
    elif cmd == 'ext':
        run_forney_ext()
    elif cmd == 'v60':
        run_v60_innovations()
