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

def run_fxp_for_y(y, u, H, L, rep, dll_tag='6', ranks=(32, 16), out_prefix='v57_fxp'):
    fxp_w = load_fxp(f'w57_{dll_tag}.dll'); fxp_z = load_fxp(f'z57_{dll_tag}.dll')
    nib_w = load_fxp_nib(f'w57_{dll_tag}.dll'); nib_z = load_fxp_nib(f'z57_{dll_tag}.dll')
    rng = np.random.default_rng(6000 + rep + L)
    k_info = L - 22
    for B in ranks:
        ftimes = np.zeros((4, 3, len(y)))
        ref_fo = ref_fc = None
        for sw in range(-1, 4):
            for mode in rng.permutation(3):
                if mode < 2:
                    fo, fc, fst = call_fxp(fxp_w, H, y, B, 1 - mode, L)
                else:
                    fo, fc, fst = call_fxp(nib_w, H, y, B, 1, L)
                okf = np.isfinite(fc)
                assert not fo[okf, L - 6:].any()
                assert np.array_equal(crc(fo[okf, :k_info].astype(np.int64), 16),
                                      fo[okf, k_info:k_info+16].astype(np.int64) @ (1 << np.arange(15, -1, -1)))
                if ref_fo is None: ref_fo, ref_fc = fo.copy(), fc.copy()
                else: assert np.array_equal(fo, ref_fo) and np.array_equal(fc, ref_fc), ('FXP exactness', L, B, mode)
                if sw >= 0: ftimes[sw, mode] = fst[:, 0]
        fmeas = np.zeros((3, len(y), 3))
        if rep == 1:
            for mode in range(3):
                fn = fxp_z if mode < 2 else nib_z
                pq = (1 - mode) if mode < 2 else 1
                fo, fc, fst = call_fxp(fn, H, y, B, pq, L)
                assert np.array_equal(fo, ref_fo) and np.array_equal(fc, ref_fc)
                fmeas[mode] = fst[:, 1:4]
            if L == 126 and B == 32:
                # Verify exact dyadic scale invariance & degree-1 cost homogeneity of BFP-i16 at 2^{\pm 830}!
                for sc in (2.0**-830, 2.0**830):
                    ys = np.ascontiguousarray(y[:256] * sc)
                    os_, cs_, _ = call_fxp(fxp_w, H, ys, B, 1, L)
                    fin = np.isfinite(cs_)
                    assert np.array_equal(fin, np.isfinite(ref_fc[:256]))
                    assert np.array_equal(os_[fin], ref_fo[:256][fin])
                    nz = fin & (ref_fc[:256] > 0)
                    assert float(np.max(np.abs(cs_[nz] / (ref_fc[:256][nz] * sc) - 1.0))) == 0.0
                print('  [Verified] BFP-i16 exact dyadic scale invariance & 0.0 cost homogeneity error at 2^{\pm 830}!', flush=True)
        fname = f'{out_prefix}_r{B}_rep{rep}.npz' if L == 126 else f'{out_prefix}256_rep{rep}.npz'
        np.savez_compressed(out_data_path(fname),
                            times=ftimes, meas=fmeas, out=ref_fo, cost=ref_fc, u=u)

def run_rep_fxp(rep):
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    t0 = time.time()
    L = 126; seed = 509006
    sigma = np.random.default_rng(seed + 100).choice([0.85, 1.0, 1.15], (2048, 1))
    y, u = sim(seed, sigma, 6, L, n=2048, r=16)
    H = make_H(6, L, 16)
    run_fxp_for_y(y, u, H, L, rep, dll_tag='6', ranks=(32, 16))
    L2 = 256; seed2 = 540256
    sigma2 = np.random.default_rng(seed2 + 100).choice([0.85, 1.0, 1.15], (2048, 1))
    y2, u2 = sim(seed2, sigma2, 6, L2, n=2048, r=16)
    H2 = make_H(6, L2, 16)
    run_fxp_for_y(y2, u2, H2, L2, rep, dll_tag='256', ranks=(32,))
    print(f'[Rep {rep}] Rev61 BFP-i16 FXP (L=126 r=16/32 + Flagless L=256 r=32, 8b & 15-lvl Nib) done in {time.time() - t0:.1f}s', flush=True)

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
    run_fxp_for_y(y, u, H, L, rep, dll_tag='256', ranks=(32,))
    print(f'[Rep {rep}] L=256 Flagless 16-method + BFP-i16 FXP256 benchmark done in {time.time() - t0:.1f}s', flush=True)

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

def make_H_tb(L_tb=120, r=16):
    k_info = L_tb - r
    a0 = crc(np.zeros((1, k_info), dtype=np.int64), r)[0]
    h = np.r_[crc(np.eye(k_info, dtype=np.int64), r) ^ a0, 1 << np.arange(r - 1, -1, -1), a0].astype(np.uint16)
    v = np.zeros(1 << r, dtype=np.uint16)
    for i in range(r): v[1 << i:2 << i] = v[:1 << i] ^ h[i]
    assert len(np.unique(v)) == len(v)
    return np.argsort(v)[h].astype(np.uint16)

def run_tbcc():
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    t0 = time.time()
    dll = c.CDLL('./w57_6.dll')
    fn_tb = dll.go61_tbcc_e2e
    fn_tb.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]
    fn_tb.restype = None
    fn_zt = load_fxp('w57_6.dll')
    # 64-state rate-1/2 zero-tail TBCC (L=120, K=104, CRC-16, R=0.4333) vs zero-terminated (L=126, K=104, R=0.4127)
    L_tb = 120; R_tb = 104.0 / 240.0; R_zt = 104.0 / 252.0
    H_tb = make_H_tb(L_tb, 16); H_zt = make_H(6, 126, 16)
    ebn0_tb = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ranks = np.array([16, 32])
    N = 4096
    # tb_res: [2 ranks, 6 snrs, 10=(fer, uer, mean_us, p99_us, wava_pass, ml_pass, scan_us, surv_wraps, srch_wraps, qpt_builds)]
    tb_res = np.zeros((2, len(ebn0_tb), 10), dtype=np.float64)
    # zt_res: [2 ranks, 6 snrs, 4=(fer, uer, mean_us, p99_us)]
    zt_res = np.zeros((2, len(ebn0_tb), 4), dtype=np.float64)
    for si, eb in enumerate(ebn0_tb):
        sig_tb = float(np.sqrt(1.0 / (2.0 * R_tb * (10.0 ** (eb / 10.0)))))
        g = np.random.default_rng(880000 + si * 100)
        x = g.integers(2, size=(N, 104), dtype=np.int64)
        cv = crc(x, 16)
        u_tb = np.c_[x, (cv[:, None] >> np.arange(15, -1, -1)) & 1].astype(np.uint8)
        v = np.zeros(N, dtype=np.int64)
        for k in range(6): v = (v >> 1) + (u_tb[:, L_tb - 6 + k].astype(np.int64) << 6)
        z = []
        for b in u_tb.T:
            v = (v >> 1) + (b.astype(np.int64) << 6)
            for pol in (0o133, 0o171): z.append(1 - 2 * (np.bitwise_count(v & pol).astype(np.int64) & 1))
        y_tb = np.ascontiguousarray(np.array(z, dtype=np.float64).T + sig_tb * g.standard_normal((N, 2 * L_tb)))

        sig_zt = float(np.sqrt(1.0 / (2.0 * R_zt * (10.0 ** (eb / 10.0)))))
        y_zt, u_zt = sim(890000 + si * 100, sig_zt, 6, 126, n=N, r=16)

        for ri, rk in enumerate(ranks):
            out_tb = np.zeros((N, L_tb), dtype=np.uint8); ok_tb = np.zeros(N, dtype=np.int32)
            tm_tb = np.zeros(N); diag = np.zeros(6)
            # Warmup + timed pass
            fn_tb(y_tb.ctypes.data, H_tb.ctypes.data, 256, int(rk), 1, out_tb.ctypes.data, ok_tb.ctypes.data, tm_tb.ctypes.data, diag.ctypes.data)
            fn_tb(y_tb.ctypes.data, H_tb.ctypes.data, N, int(rk), 1, out_tb.ctypes.data, ok_tb.ctypes.data, tm_tb.ctypes.data, diag.ctypes.data)
            acc = ok_tb == 1
            assert np.array_equal(crc(out_tb[acc, :104].astype(np.int64), 16),
                                  out_tb[acc, 104:120].astype(np.int64) @ (1 << np.arange(15, -1, -1)))
            if si == 0 and rk == 16:
                # Assert 100% bit-exact equivalence of multi-wrap Dual-QPT vs QPT-free multi-wrap search on 512 words @ 1.5 dB!
                o_ref = np.zeros((512, L_tb), dtype=np.uint8); ok_ref = np.zeros(512, dtype=np.int32)
                t_ref = np.zeros(512); d_ref = np.zeros(6)
                fn_tb(y_tb[:512].ctypes.data, H_tb.ctypes.data, 512, int(rk), 0, o_ref.ctypes.data, ok_ref.ctypes.data, t_ref.ctypes.data, d_ref.ctypes.data)
                assert np.array_equal(ok_ref, ok_tb[:512]) and np.array_equal(o_ref[ok_ref==1], out_tb[:512][ok_ref==1]), "TBCC Dual-QPT mismatch!"
                print('  [Verified] Multi-wrap TBCC Dual-QPT matches QPT-free multi-wrap search 100% bit-for-bit on 512 words @ 1.5 dB!', flush=True)
            eq_tb = (out_tb == u_tb).all(1)
            fer_tb = int((~(acc & eq_tb)).sum()); uer_tb = int((acc & ~eq_tb).sum())
            tb_res[ri, si] = [fer_tb, uer_tb, tm_tb.mean(), np.percentile(tm_tb, 99), diag[0], diag[1], diag[2], diag[3], diag[4], diag[5]]

            out_zt, c_zt, st_zt = call_fxp(fn_zt, H_zt, y_zt, int(rk), 1, 126) # warmup
            out_zt, c_zt, st_zt = call_fxp(fn_zt, H_zt, y_zt, int(rk), 1, 126)
            ok_zt = np.isfinite(c_zt); eq_zt = (out_zt == u_zt).all(1)
            zt_res[ri, si] = [int((~(ok_zt & eq_zt)).sum()), int((ok_zt & ~eq_zt).sum()), st_zt[:, 0].mean(), np.percentile(st_zt[:, 0], 99)]
            print(f'  TBCC r={rk} {eb:.1f}dB: FER={100*fer_tb/N:5.2f}%({fer_tb:3d}) UER={uer_tb} Mean={tm_tb.mean():4.1f}us p99={np.percentile(tm_tb,99):5.1f}us '
                  f'[scan={diag[2]:.1f}us surv={diag[3]:.1f}->srch={diag[4]:.1f} qpt={diag[5]:.1f}] | '
                  f'ZT FER={100*zt_res[ri,si,0]/N:5.2f}%({int(zt_res[ri,si,0]):3d}) Mean={zt_res[ri,si,2]:.1f}us p99={zt_res[ri,si,3]:.1f}us', flush=True)
    np.savez_compressed(out_data_path('v57_tbcc.npz'), ebn0_db=ebn0_tb, ranks=ranks, N=N, R_tb=R_tb, R_zt=R_zt, tb_res=tb_res, zt_res=zt_res)
    print(f'[TBCC E2E] Saved v57_tbcc.npz in {time.time() - t0:.1f}s!', flush=True)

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

def run_v61_innovations():
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    t0 = time.time()
    L = 126; R_eff = 104.0 / 252.0
    dll6 = c.CDLL('./w57_6.dll')
    go_w = load_go('w57_6.dll')
    fxp_w = load_fxp('w57_6.dll')
    f_exact = dll6.go59_forney
    f_exact.argtypes = [c.c_void_p, c.c_void_p, c.c_double, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    f_avx2  = dll6.go61_forney_avx2
    f_avx2.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_double, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    f_exact.restype = f_avx2.restype = None
    H = make_H(6, L, 16)

    # 1. Verify Candidate-Shifted FE_UPWARD Jensen-AVX2 Prop. 9 across ALL fallback frames @ 1.5 dB + high-SNR stress (1..30 dB)!
    sig15 = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (1.5 / 10.0))))
    y15, u15 = sim(651000, sig15, 6, L, n=16384, r=16)
    o32, c32, _ = call_go(go_w, H, 21, y15, 32, L)
    ok32 = np.isfinite(c32); eq32 = (o32 == u15).all(axis=1)
    fb = ok32 & (c32 > 0.0)
    yf = np.ascontiguousarray(y15[fb]); uf = np.ascontiguousarray(o32[fb]); cf = c32[fb]; nf = len(yf)
    sc_ex = np.zeros(nf); q16_ex = np.zeros(nf); t_ex = np.zeros(2)
    f_exact(yf.ctypes.data, H.ctypes.data, sig15, nf, sc_ex.ctypes.data, q16_ex.ctypes.data, t_ex.ctypes.data)
    eta_sc_ex = sc_ex + cf / (sig15 * sig15); eta_q_ex = q16_ex + cf / (sig15 * sig15)

    tau_sc = 16.0 * np.log(2.0) - 3.0; tau_q16 = 12.0 * np.log(2.0) - 3.0
    def eval_fu(eta_fb, tau):
        s_all = np.full(len(y15), -1e9); s_all[fb] = eta_fb
        acc = ok32 & ((c32 == 0.0) | (s_all <= tau))
        return [int((~(acc & eq32)).sum()), int((acc & ~eq32).sum())]
    fu_sc_ex = eval_fu(eta_sc_ex, tau_sc); fu_q_ex = eval_fu(eta_q_ex, tau_q16)

    # Check BOTH 16-knot (use8=0) and fast 8-knot (use8=1)
    us_avx2 = np.zeros((2, 2)); slack_sc = np.zeros((2, 3)); slack_q16 = np.zeros((2, 3))
    fu_sc_av = np.zeros((2, 2), dtype=np.int64); fu_q_av = np.zeros((2, 2), dtype=np.int64)
    n_t = min(1024, nf)
    t_ex_runs = np.zeros((3, 2))
    f_exact(yf[:n_t].ctypes.data, H.ctypes.data, sig15, n_t, sc_ex.ctypes.data, q16_ex.ctypes.data, t_ex.ctypes.data)
    for r in range(3):
        f_exact(yf[:n_t].ctypes.data, H.ctypes.data, sig15, n_t, sc_ex.ctypes.data, q16_ex.ctypes.data, t_ex.ctypes.data)
        t_ex_runs[r] = t_ex
    us_exact = np.median(t_ex_runs, axis=0)
    for use8 in (0, 1):
        sc_av = np.zeros(nf); q16_av = np.zeros(nf); t_av = np.zeros(2)
        f_avx2(yf.ctypes.data, uf.ctypes.data, H.ctypes.data, sig15, nf, use8, sc_av.ctypes.data, q16_av.ctypes.data, t_av.ctypes.data)
        dsc = sc_av - eta_sc_ex; dq = q16_av - eta_q_ex
        assert (dsc >= 0.0).all() and (dq >= 0.0).all(), (use8, dsc.min(), dq.min())
        slack_sc[use8]  = [dsc.min(), np.median(dsc), dsc.max()]
        slack_q16[use8] = [dq.min(),  np.median(dq),  dq.max()]
        fu_sc_av[use8] = eval_fu(sc_av, tau_sc); fu_q_av[use8] = eval_fu(q16_av, tau_q16)
        t_av_runs = np.zeros((5, 2))
        f_avx2(yf[:n_t].ctypes.data, uf[:n_t].ctypes.data, H.ctypes.data, sig15, n_t, use8, sc_av.ctypes.data, q16_av.ctypes.data, t_av.ctypes.data)
        for r in range(5):
            f_avx2(yf[:n_t].ctypes.data, uf[:n_t].ctypes.data, H.ctypes.data, sig15, n_t, use8, sc_av.ctypes.data, q16_av.ctypes.data, t_av.ctypes.data)
            t_av_runs[r] = t_av
        us_avx2[use8] = np.median(t_av_runs, axis=0)
        kn = '16-knot' if use8 == 0 else ' 8-knot'
        print(f'[FE_UPWARD {kn}] {nf} fallbacks (0 viol!): SC={us_avx2[use8,0]:.2f}us ({us_exact[0]/us_avx2[use8,0]:.1f}x, med={slack_sc[use8,1]:+.4f}) FU={fu_sc_av[use8].tolist()} | '
              f'Q16={us_avx2[use8,1]:.2f}us ({us_exact[1]/us_avx2[use8,1]:.1f}x, med={slack_q16[use8,1]:+.4f}) FU={fu_q_av[use8].tolist()}', flush=True)

    # High-SNR & adversarial burst zero-violation stress test (1.0 - 30.0 dB + 20 dB all-zero!)
    stress_snrs = [1.0, 4.5, 10.0, 20.0, 30.0]
    n_stress_checked = 0
    for eb in stress_snrs:
        sig = float(np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (eb / 10.0)))))
        ys, _ = sim(710000 + int(eb * 10), sig, 6, L, n=256, r=16)
        os_, cs_, _ = call_go(go_w, H, 21, ys, 32, L)
        ok = np.isfinite(cs_)
        yo = np.ascontiguousarray(ys[ok]); uo = np.ascontiguousarray(os_[ok]); co = cs_[ok]; no = len(yo)
        s0 = np.zeros(no); q0 = np.zeros(no); tt = np.zeros(2)
        s1 = np.zeros(no); q1 = np.zeros(no)
        f_exact(yo.ctypes.data, H.ctypes.data, sig, no, s0.ctypes.data, q0.ctypes.data, tt.ctypes.data)
        for use8 in (0, 1):
            f_avx2(yo.ctypes.data, uo.ctypes.data, H.ctypes.data, sig, no, use8, s1.ctypes.data, q1.ctypes.data, tt.ctypes.data)
            assert (s1 >= s0 + co / (sig * sig)).all() and (q1 >= q0 + co / (sig * sig)).all(), ('Stress viol', eb, use8)
        n_stress_checked += no
    # Adversarial 20 dB all-zero (where Rev60 violated 112/256!)
    sig20 = float(np.sqrt(1.0 / (2.0 * R_eff * 100.0)))
    y_z = np.ascontiguousarray(1.0 + sig20 * np.random.default_rng(999).standard_normal((256, 2 * L)), dtype=np.float64)
    u_z = np.zeros((256, L), dtype=np.uint8)
    s0 = np.zeros(256); q0 = np.zeros(256); s1 = np.zeros(256); q1 = np.zeros(256); tt = np.zeros(2)
    f_exact(y_z.ctypes.data, H.ctypes.data, sig20, 256, s0.ctypes.data, q0.ctypes.data, tt.ctypes.data)
    for use8 in (0, 1):
        f_avx2(y_z.ctypes.data, u_z.ctypes.data, H.ctypes.data, sig20, 256, use8, s1.ctypes.data, q1.ctypes.data, tt.ctypes.data)
        assert (s1 >= s0).all() and (q1 >= q0).all(), ('Adv20 viol', use8)
    n_stress_checked += 256
    print(f'  [Verified] FE_UPWARD Prop. 9 stress test: 0/{n_stress_checked} violations across 1.0-30.0 dB + 20 dB adversarial!', flush=True)

    # 2. Upgraded Exact-15-Level (r*3856)>>16 Quotient Bit-Width & Dimension Pareto (L=126 & L=256)
    pareto_labels = ['Dual-QPT-16x2 (8b)', 'Dual-QPT-Nib17 (4b)', 'Quad-QPT-Nib17 (16b/4b)', 'Quad-QPT-8b (16b/8b)']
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
            print(f'  [Pareto L={Lx}] {pareto_labels[mode]:24s}: Med={s[0]:5.1f} WM-p99={s[2]:5.1f} Max={s[3]:5.1f} KiB={s[4]:5.1f} Nodes={int(s[5]):4d} Edges={int(s[6]):5d}', flush=True)

    # 3. Real-World Wireless Channel Suite (N=8192/case): f64 vs Static16 vs Dyadic BFP-i16!
    N_ch = 8192
    def make_cw(seed, n):
        g = np.random.default_rng(seed)
        x = g.integers(2, size=(n, 104), dtype=np.int64)
        cv = crc(x, 16); cb = (cv[:, None] >> np.arange(15, -1, -1)) & 1
        u = np.c_[x, cb, np.zeros((n, 6), dtype=np.int64)].astype(np.uint8)
        v = np.zeros(n, dtype=np.int64); bits = []
        for b in u.T:
            v = (v >> 1) + (b.astype(np.int64) << 6)
            for pol in (0o133, 0o171): bits.append(np.bitwise_count(v & pol).astype(np.int64) & 1)
        return u, np.array(bits, dtype=np.int64).T
    ch_names = []
    ch_counts = [] # [case, 3=(f64_fer, static16_fer, bfp_fer)]
    def eval_ch(name, yy, uu):
        o64, c64, _ = call_go(go_w, H, 21, yy, 32, L)
        os_, cs_, _ = call_fxp(fxp_w, H, yy, 32, 2, L) # mode 2 = static 16*y
        ob_, cb_, _ = call_fxp(fxp_w, H, yy, 32, 1, L) # mode 1 = dyadic BFP-i16
        f64 = int((~(np.isfinite(c64) & (o64 == uu).all(1))).sum())
        fst = int((~(np.isfinite(cs_) & (os_ == uu).all(1))).sum())
        fbf = int((~(np.isfinite(cb_) & (ob_ == uu).all(1))).sum())
        ch_names.append(name); ch_counts.append([f64, fst, fbf])
        print(f'  [Channel {name:24s} N={len(yy)}]: f64={f64:4d} ({100*f64/len(yy):5.2f}%) | Static16={fst:4d} ({100*fst/len(yy):5.2f}%) | BFP-i16={fbf:4d} ({100*fbf/len(yy):5.2f}%)', flush=True)
    y_aw, u_aw = sim(910001, sig15, 6, L, n=N_ch, r=16)
    eval_ch('AWGN 1.5dB (0dB AGC)', y_aw, u_aw)
    eval_ch('AWGN 1.5dB (-20dB AGC)', np.ascontiguousarray(y_aw * 0.1), u_aw)
    eval_ch('AWGN 1.5dB (+12dB AGC)', np.ascontiguousarray(y_aw * 4.0), u_aw)
    eval_ch('AWGN 1.5dB (+20dB AGC)', np.ascontiguousarray(y_aw * 10.0), u_aw)
    rng_c = np.random.default_rng(920001)
    u_r, c_r = make_cw(920002, N_ch); s_r = 1.0 - 2.0 * c_r
    for eb in (3.0, 3.5):
        sig = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (eb / 10.0))))
        h_f = np.sqrt(0.5 * (rng_c.standard_normal((N_ch, 2*L))**2 + rng_c.standard_normal((N_ch, 2*L))**2))
        rx = h_f * s_r + sig * rng_c.standard_normal((N_ch, 2*L))
        eval_ch(f'i.i.d. Rayleigh {eb:.1f}dB', np.ascontiguousarray(2.0 * h_f * rx / (sig * sig)), u_r)
    u_q, c_q = make_cw(920003, N_ch); perm = rng_c.permutation(2*L); ci = c_q[:, perm]
    pam = np.array([3.0, 1.0, -3.0, -1.0]) / np.sqrt(10.0); sym = pam[ci[:, 0::2]*2 + ci[:, 1::2]]
    for eb in (3.5, 4.0):
        sd = np.sqrt(1.0 / (2.0 * 4.0 * R_eff * (10.0 ** (eb / 10.0))))
        rx = sym + sd * rng_c.standard_normal(sym.shape)
        d2 = (rx[:, :, None] - pam[None, None, :])**2
        l0 = (np.minimum(d2[:,:,2], d2[:,:,3]) - np.minimum(d2[:,:,0], d2[:,:,1])) / (2.0 * sd * sd)
        l1 = (np.minimum(d2[:,:,1], d2[:,:,3]) - np.minimum(d2[:,:,0], d2[:,:,2])) / (2.0 * sd * sd)
        li = np.empty((N_ch, 2*L)); li[:, 0::2] = l0; li[:, 1::2] = l1
        lq = np.empty_like(li); lq[:, perm] = li
        eval_ch(f'16-QAM BICM {eb:.1f}dB', np.ascontiguousarray(lq), u_q)

    np.savez_compressed(out_data_path('v61_innovations.npz'),
                        n_fb_checked=nf, n_stress_checked=n_stress_checked,
                        us_exact=us_exact, us_avx2=us_avx2,
                        slack_sc=slack_sc, slack_q16=slack_q16,
                        fu_sc_ex=np.array(fu_sc_ex), fu_sc_av=fu_sc_av,
                        fu_q_ex=np.array(fu_q_ex), fu_q_av=fu_q_av,
                        pareto_labels=pareto_labels, pareto_stats=pareto_stats,
                        ch_N=N_ch, ch_names=ch_names, ch_counts=np.array(ch_counts, dtype=np.int64))
    print(f'[V61 Innovations] Saved v61_innovations.npz in {time.time() - t0:.1f}s!', flush=True)

def run_v63_sparse():
    assert c.windll.kernel32.SetThreadAffinityMask(c.c_void_p(-2), 128)
    t0 = time.time()
    print('[V63 Sparse] Starting unified Dual-Mask Sparse-Butterfly QPT, held-out validation, SLVD-256 & Iso-UER audit...', flush=True)
    arm_labels = [
        'A*-FP-QPT (dense)', 'A*-FP-SpQPT',
        'SB-Jump-QPT (dense)', 'SB-Jump-SpQPT',
        'SB-Post-255-QPT (dense)', 'SB-Post-255-SpQPT',
        'SB-Post-SpQPT P512-C', 'SB-Post-SpQPT P512-MR',
        'FXP-SB-Post-QPT (dense)', 'FXP-SB-Post-SpQPT',
        'FXP-SB-Post-Nib17 (dense)', 'FXP-SB-Post-SpNib17',
        'FXP-SB-Post-SpNib17 P512',
    ]
    def make_arms(pcap):
        return [
            (0, pcap, 0), (1, pcap, 0),
            (2, pcap, 0), (3, pcap, 0),
            (4, pcap, 0), (5, pcap, 0),
            (5, 512,  1), (5, 512,  0),
            (6, pcap, 0), (8, pcap, 0),
            (7, pcap, 0), (9, pcap, 0),
            (9, 512,  0),
        ]
    def load_sp(dll_name):
        fn = c.CDLL('./' + dll_name).go63_sparse
        fn.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
        fn.restype = None
        return fn
    def run_suite(tag_name, Lx, dll_tag, rank, n_words, seed, pcap, n_sweeps=5):
        fn_w = load_sp(f'w57_{dll_tag}.dll')
        fn_z = load_sp(f'z57_{dll_tag}.dll')
        Hx = make_H(6, Lx, 16)
        sigma = np.random.default_rng(seed + 100).choice([0.85, 1.0, 1.15], (n_words, 1))
        yx, _ = sim(seed, sigma, 6, Lx, n=n_words, r=16)
        arms = make_arms(pcap)
        n_a = len(arms)
        meta = np.zeros((n_a, 7), dtype=np.float64)
        ref_f64 = ref_fxp = None
        for ai, (mode, pc, pm) in enumerate(arms):
            out = np.zeros((n_words, Lx), dtype=np.uint8)
            co = np.zeros(n_words, dtype=np.float64)
            st = np.zeros(n_words + 7, dtype=np.float64)
            fn_z(yx.ctypes.data, Hx.ctypes.data, mode, n_words, rank, pc, pm, out.ctypes.data, co.ctypes.data, st.ctypes.data)
            if mode < 6:
                if ref_f64 is None: ref_f64 = (out.copy(), co.copy())
                else: assert np.array_equal(out, ref_f64[0]) and np.array_equal(co, ref_f64[1]), (tag_name, arm_labels[ai])
            else:
                if ref_fxp is None: ref_fxp = (out.copy(), co.copy())
                else: assert np.array_equal(out, ref_fxp[0]) and np.array_equal(co, ref_fxp[1]), (tag_name, arm_labels[ai])
            meta[ai] = st[n_words:n_words+7]
        # Interleaved randomized sweeps (1 warmup + n_sweeps timed)
        rng = np.random.default_rng(seed + 999)
        ts = np.zeros((n_sweeps, n_a, n_words), dtype=np.float64)
        for sw in range(-1, n_sweeps):
            for ai in rng.permutation(n_a):
                mode, pc, pm = arms[int(ai)]
                out = np.zeros((n_words, Lx), dtype=np.uint8)
                co = np.zeros(n_words, dtype=np.float64)
                st = np.zeros(n_words + 7, dtype=np.float64)
                fn_w(yx.ctypes.data, Hx.ctypes.data, mode, n_words, rank, pc, pm, out.ctypes.data, co.ctypes.data, st.ctypes.data)
                if sw >= 0: ts[sw, int(ai)] = st[:n_words]
        wm = np.median(ts, axis=0) # [n_a, n_words]
        print(f'  [{tag_name}: L={Lx} r={rank} N={n_words} P={pcap} — 100% BIT-EXACT]', flush=True)
        for ai, lbl in enumerate(arm_labels):
            m = meta[ai]
            print(f'    {lbl:26s}: Med={np.median(wm[ai]):6.2f} WM-p99={np.percentile(wm[ai],99):6.2f} Max={wm[ai].max():6.1f} '
                  f'KiB={m[0]:5.1f} Nd={int(m[1]):4d} Ed={int(m[2]):6d} A={m[3]:4.1f}% L={m[4]:4.1f}% Sk={int(m[5])}/{int(m[6])}', flush=True)
        return wm, meta

    # 1. Main populations (L=126 r=16, L=126 r=32, L=256 r=32) + fresh 4096-word held-out validation (L=126 & L=256)
    wm_m126_16, meta_m126_16 = run_suite('Main-126-r16', 126, '6',   16, 2048, 509006, 1856, 5)
    wm_m126_32, meta_m126_32 = run_suite('Main-126-r32', 126, '6',   32, 2048, 509006, 1856, 5)
    wm_m256_32, meta_m256_32 = run_suite('Main-256-r32', 256, '256', 32, 2048, 540256, 2560, 5)
    wm_v126_32, meta_v126_32 = run_suite('Val-126-r32',  126, '6',   32, 4096, 630126, 1856, 5)
    wm_v256_32, meta_v256_32 = run_suite('Val-256-r32',  256, '256', 32, 4096, 630256, 2560, 5)

    # 2. Exactness on 2^-10-rounded inputs (512 words x 2 lengths x 2 ranks) + dyadic 2^+/-830 homogeneity!
    for Lx, dll_tag, pcap in [(126, '6', 1856), (256, '256', 2560)]:
        fn_w = load_sp(f'w57_{dll_tag}.dll')
        Hx = make_H(6, Lx, 16)
        sig = np.random.default_rng(630900 + Lx).choice([0.85, 1.0, 1.15], (512, 1))
        yx, _ = sim(630800 + Lx, sig, 6, Lx, n=512, r=16)
        yq = np.ascontiguousarray(np.rint(yx * 1024.0) / 1024.0)
        for rk in (16, 32):
            o0 = np.zeros((512, Lx), dtype=np.uint8); c0 = np.zeros(512); s0 = np.zeros(512 + 7)
            fn_w(yq.ctypes.data, Hx.ctypes.data, 0, 512, rk, pcap, 0, o0.ctypes.data, c0.ctypes.data, s0.ctypes.data)
            for md, pc in [(1, pcap), (3, pcap), (5, pcap), (5, 512)]:
                o1 = np.zeros((512, Lx), dtype=np.uint8); c1 = np.zeros(512); s1 = np.zeros(512 + 7)
                fn_w(yq.ctypes.data, Hx.ctypes.data, md, 512, rk, pc, 0, o1.ctypes.data, c1.ctypes.data, s1.ctypes.data)
                assert np.array_equal(c0, c1), ('Rounded cost mismatch', Lx, rk, md, pc)
            of0 = np.zeros((512, Lx), dtype=np.uint8); cf0 = np.zeros(512); sf0 = np.zeros(512 + 7)
            fn_w(yq.ctypes.data, Hx.ctypes.data, 6, 512, rk, pcap, 0, of0.ctypes.data, cf0.ctypes.data, sf0.ctypes.data)
            for md, pc in [(8, pcap), (9, pcap), (9, 512)]:
                of1 = np.zeros((512, Lx), dtype=np.uint8); cf1 = np.zeros(512); sf1 = np.zeros(512 + 7)
                fn_w(yq.ctypes.data, Hx.ctypes.data, md, 512, rk, pc, 0, of1.ctypes.data, cf1.ctypes.data, sf1.ctypes.data)
                assert np.array_equal(cf0, cf1), ('FXP Rounded cost mismatch', Lx, rk, md, pc)
        # Dyadic 2^+/-830 exact homogeneity check on 256 words (f64 sparse & FXP sparse Nib17)
        y256 = np.ascontiguousarray(yx[:256])
        for md in (1, 5, 8, 9):
            ob = np.zeros((256, Lx), dtype=np.uint8); cb = np.zeros(256); sb = np.zeros(256 + 7)
            fn_w(y256.ctypes.data, Hx.ctypes.data, md, 256, 32, pcap, 0, ob.ctypes.data, cb.ctypes.data, sb.ctypes.data)
            for p2 in (-830, 830):
                alpha = float(np.ldexp(1.0, p2))
                ys = np.ascontiguousarray(y256 * alpha)
                os_ = np.zeros((256, Lx), dtype=np.uint8); cs_ = np.zeros(256); ss_ = np.zeros(256 + 7)
                fn_w(ys.ctypes.data, Hx.ctypes.data, md, 256, 32, pcap, 0, os_.ctypes.data, cs_.ctypes.data, ss_.ctypes.data)
                assert np.array_equal(ob, os_), ('Dyadic word mismatch', Lx, md, p2)
                fin = np.isfinite(cb) & (cb > 0.0)
                rel = np.max(np.abs(cs_[fin] / alpha - cb[fin]) / cb[fin]) if fin.any() else 0.0
                assert rel == 0.0, ('Dyadic cost mismatch', Lx, md, p2, rel)
    print('  [Verified] Sparse 2^-10-rounded exactness (2048 word-rank cases) + exact 0.0 dyadic 2^+/-830 homogeneity!', flush=True)

    # 3. Same-depth 8192-word/SNR External SLVD-256 vs Dense Post vs Sparse Post vs FXP-SpNib17 (3 interleaved sweeps!)
    L = 126; R_eff = 104.0 / 252.0; H = make_H(6, L, 16)
    dll6 = c.CDLL('./w57_6.dll')
    fn_sp6 = load_sp('w57_6.dll')
    fn_slvd = dll6.go59_slvd_list
    fn_slvd.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]
    fn_slvd.restype = None
    slvd_snrs = np.array([1.5, 2.0, 2.5])
    N_ext = 8192
    # 4 arms: 0=SLVD-256, 1=Dense Post, 2=Sparse Post, 3=FXP-SpNib17
    slvd256_wm = np.zeros((3, 4, N_ext), dtype=np.float64)
    slvd256_fu = np.zeros((3, 4, 2), dtype=np.int64)
    rng_s = np.random.default_rng(6399)
    for si, eb in enumerate(slvd_snrs):
        sig = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (eb / 10.0))))
        ye, ue = sim(690000 + si * 1000, sig, 6, L, n=N_ext, r=16)
        ts = np.zeros((3, 4, N_ext), dtype=np.float64)
        for sw in range(-1, 3):
            for ai in rng_s.permutation(4):
                ai = int(ai)
                o = np.zeros((N_ext, L), dtype=np.uint8); co = np.zeros(N_ext)
                if ai == 0:
                    pops = np.zeros(N_ext, dtype=np.int32); tm = np.zeros(N_ext)
                    fn_slvd(ye.ctypes.data, H.ctypes.data, N_ext, 256, o.ctypes.data, co.ctypes.data, pops.ctypes.data, tm.ctypes.data)
                    if sw == 0:
                        ok = (pops > 0) & (pops <= 256); eq = (o == ue).all(1)
                        slvd256_fu[si, 0] = [int((~(ok & eq)).sum()), int((ok & ~eq).sum())]
                    if sw >= 0: ts[sw, 0] = tm
                else:
                    md = {1: 4, 2: 5, 3: 9}[ai]
                    st = np.zeros(N_ext + 7)
                    fn_sp6(ye.ctypes.data, H.ctypes.data, md, N_ext, 32, 1856, 0, o.ctypes.data, co.ctypes.data, st.ctypes.data)
                    if sw == 0:
                        ok = np.isfinite(co); eq = (o == ue).all(1)
                        slvd256_fu[si, ai] = [int((~(ok & eq)).sum()), int((ok & ~eq).sum())]
                    if sw >= 0: ts[sw, ai] = st[:N_ext]
        slvd256_wm[si] = np.median(ts, axis=0)
        print(f'  [Same-depth 8192w {eb:.1f}dB] SLVD-256: {slvd256_fu[si,0,0]}/{slvd256_fu[si,0,1]} ({np.percentile(slvd256_wm[si,0],99):.2f}us) | '
              f'Dense: {slvd256_fu[si,1,0]}/{slvd256_fu[si,1,1]} ({np.percentile(slvd256_wm[si,1],99):.2f}us) | '
              f'Sparse: {slvd256_fu[si,2,0]}/{slvd256_fu[si,2,1]} ({np.percentile(slvd256_wm[si,2],99):.2f}us) | '
              f'FXP-SpNib: {slvd256_fu[si,3,0]}/{slvd256_fu[si,3,1]} ({np.percentile(slvd256_wm[si,3],99):.2f}us)', flush=True)

    # 4. Iso-UER Matched FER audit for Prop. 9 Quotient-16 vs Supercode at 1.0 dB and 1.5 dB (N=16,384)
    snr_d = np.load(out_data_path('v57_snr_sweep.npz'))
    iso_res = np.zeros((2, 6), dtype=np.float64) # [1.0/1.5 dB, (sc_uer, sc_fer, q16_matched_uer, q16_matched_fer, q16_tau, fer_saved)]
    f_exact = dll6.go59_forney
    f_exact.argtypes = [c.c_void_p, c.c_void_p, c.c_double, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    f_exact.restype = None
    go_w = load_go('w57_6.dll')
    for si, (eb, sd_i, tau_sc_ref) in enumerate([(1.0, 650000, 8.09), (1.5, 651000, 8.09)]):
        sig = np.sqrt(1.0 / (2.0 * R_eff * (10.0 ** (eb / 10.0))))
        yy, uu = sim(sd_i, sig, 6, L, n=16384, r=16)
        oo, cc, _ = call_go(go_w, H, 21, yy, 32, L)
        ok = np.isfinite(cc); eq = (oo == uu).all(1); fb = ok & (cc > 0.0)
        yf = np.ascontiguousarray(yy[fb]); cf = cc[fb]; nf = len(yf)
        s0 = np.zeros(nf); q0 = np.zeros(nf); tt = np.zeros(2)
        f_exact(yf.ctypes.data, H.ctypes.data, sig, nf, s0.ctypes.data, q0.ctypes.data, tt.ctypes.data)
        eta_sc = s0 + cf / (sig * sig); eta_q = q0 + cf / (sig * sig)
        s_all = np.full(len(yy), -1e9); q_all = np.full(len(yy), -1e9)
        s_all[fb] = eta_sc; q_all[fb] = eta_q
        acc_sc = ok & ((cc == 0.0) | (s_all <= tau_sc_ref))
        sc_uer = int((acc_sc & ~eq).sum()); sc_fer = int((~(acc_sc & eq)).sum())
        # Find tightest Q16 threshold achieving UER <= sc_uer (maximizing accepted correct frames!)
        wrong_q = np.sort(q_all[fb & ~eq])
        # Allowing at most sc_uer wrong fallbacks (plus 0 wrong Tier-0):
        t0_uer = int((ok & (cc == 0.0) & ~eq).sum())
        allow = sc_uer - t0_uer
        tau_iso = float(wrong_q[allow] - 1e-9) if allow < len(wrong_q) else 1e9
        acc_q = ok & ((cc == 0.0) | (q_all <= tau_iso))
        q_uer = int((acc_q & ~eq).sum()); q_fer = int((~(acc_q & eq)).sum())
        iso_res[si] = [sc_uer, sc_fer, q_uer, q_fer, tau_iso, sc_fer - q_fer]
        print(f'  [Iso-UER {eb:.1f} dB] SC(tau={tau_sc_ref}): UER={sc_uer} FER={sc_fer} | '
              f'Q16(tau={tau_iso:.2f}): UER={q_uer} FER={q_fer} (saves {sc_fer - q_fer} false erasures!)', flush=True)

    np.savez_compressed(out_data_path('v63_sparse.npz'),
                        arm_labels=arm_labels,
                        wm_m126_16=wm_m126_16, meta_m126_16=meta_m126_16,
                        wm_m126_32=wm_m126_32, meta_m126_32=meta_m126_32,
                        wm_m256_32=wm_m256_32, meta_m256_32=meta_m256_32,
                        wm_v126_32=wm_v126_32, meta_v126_32=meta_v126_32,
                        wm_v256_32=wm_v256_32, meta_v256_32=meta_v256_32,
                        slvd_snrs=slvd_snrs, slvd256_wm=slvd256_wm, slvd256_fu=slvd256_fu,
                        iso_res=iso_res)
    print(f'[V63 Sparse] Saved v63_sparse.npz in {time.time() - t0:.1f}s!', flush=True)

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
        subprocess.check_call([sys.executable, __file__, 'v61'])
        subprocess.check_call([sys.executable, __file__, 'v63'])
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
    elif cmd in ('v60', 'v61'):
        run_v61_innovations()
    elif cmd == 'v63':
        run_v63_sparse()
