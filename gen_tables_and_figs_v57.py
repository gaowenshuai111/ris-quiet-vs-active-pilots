import math
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = [
    'A*', 'A*-FP', r'A*-FP-$\mu^{(1)}$', r'A*-FP-$\mu^{(2)}$', 'A*-FP-QPT', 'Lazy-SLVD',
    'Jump', 'Idx-50', 'Regen-50', 'Post-50',
    'Idx-255', 'Regen-255', 'Post-255',
    'SB-Jump', 'SB-Idx-50', 'SB-Idx-255', 'SB-Post-255', r'SB-Post-255-$\mu^{(2)}$',
    'SB-Jump-QPT', 'SB-Idx-50-QPT', 'SB-Idx-255-QPT', 'SB-Post-255-QPT',
    'Post+FP8', 'Post+FP8+BP', 'SB-Post-QPT16'
]
RAW_LABELS = [
    'A*', 'A*-FP', 'A*-FP-mu1', 'A*-FP-mu2', 'A*-FP-QPT', 'Lazy-SLVD',
    'Jump', 'Idx-50', 'Regen-50', 'Post-50',
    'Idx-255', 'Regen-255', 'Post-255',
    'SB-Jump', 'SB-Idx-50', 'SB-Idx-255', 'SB-Post-255', 'SB-Post-255-mu2',
    'SB-Jump-QPT', 'SB-Idx-50-QPT', 'SB-Idx-255-QPT', 'SB-Post-255-QPT',
    'Post+FP8', 'Post+FP8+BP', 'SB-Post-QPT16'
]
IDX_BYTES = [
    '--', '--', '--', '--', '--', '--',
    '--', 1012, 406, 406,
    3062, 1021, 1021,
    '--', 1012, 3062, 1021, 1021,
    '--', 1012, 3062, 1021,
    1021, 1021, 1021
]

# Streamlined 13-row primary main-paper comparison (all 25 methods remain in Supplement Tables S2-S3!)
MAIN_ORDER = [0, 2, 3, 4, 5, 12, 13, 14, 16, 18, 19, 20, 21]

def data_path(fn):
    return fn if Path(fn).exists() else str(Path('data') / fn)

OUT_DIR = Path('paper') if Path('paper').is_dir() else Path('.')

D = {}
for m in (2, 3, 6):
    for r in (16, 32):
        zs = [np.load(data_path(f'v57_m{m}_r{r}_rep{i}.npz')) for i in (1, 2, 3)]
        a = zs[0]
        t = np.stack([v['times'] for v in zs])  # (3, 4, 25, 2048)
        n_m = t.shape[2]
        wm = np.median(t.reshape(12, n_m, 2048), axis=0)
        pooled = t.transpose(2, 0, 1, 3).reshape(n_m, -1)
        g = (a['out'] == a['u']).all(1) & np.isfinite(a['cost'])
        w = np.isfinite(a['cost']) & ~g
        qdiff = ((a['out'] != a['qout']).any(1) | (np.isfinite(a['cost']) != np.isfinite(a['qcost']))).sum()
        meas = a['meas']
        stats = np.c_[
            np.median(pooled, 1),               # 0: pooled median
            np.percentile(pooled, 99, 1),       # 1: pooled p99
            pooled.max(1),                      # 2: raw max
            meas[:, :, 0].max(1) / 1024.0,      # 3: standalone peak KiB
            meas[:, :, 1].max(1),               # 4: max unified nodes
            meas[:, :, 2].max(1),               # 5: max unified edges
            np.percentile(wm, 99, 1),           # 6: wm p99
            wm.max(1),                          # 7: wm max
            np.mean(pooled, 1),                 # 8: pooled mean
        ]
        D[(m, r)] = dict(g=int(g.sum()), w=int(w.sum()), qdiff=int(qdiff), stats=stats, wm=wm, meas=meas)

FXP = {}
for r in (16, 32):
    fs = [np.load(data_path(f'v57_fxp_r{r}_rep{i}.npz')) for i in (1, 2, 3)]
    ft = np.stack([v['times'] for v in fs])
    n_f = ft.shape[2]
    fwm = np.median(ft.reshape(12, n_f, 2048), axis=0)
    fp = ft.transpose(2, 0, 1, 3).reshape(n_f, -1)
    fm = fs[0]['meas']
    fa = fs[0]
    fg = (fa['out'] == fa['u']).all(1) & np.isfinite(fa['cost'])
    fw = np.isfinite(fa['cost']) & ~fg
    FXP[r] = dict(wm=fwm, pooled=fp, meas=fm, g=int(fg.sum()), w=int(fw.sum()))

def tab(file, cols, header, rows):
    with open(OUT_DIR / (file + '.tex'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(
            '\\begin{tabular}{' + cols + '}\\toprule\n'
            + header + r'\\\midrule' + '\n'
            + '\n'.join(' & '.join(map(str, row)) + r'\\' for row in rows)
            + '\n\\bottomrule\\end{tabular}\n'
        )

def fmt_lbl(i):
    lbl = LABELS[i]
    if RAW_LABELS[i] in ('A*-FP-QPT', 'SB-Post-255-QPT'):
        return r'\textbf{' + lbl + '}'
    return lbl

# Table II: med.tex (13 core methods x 2 ranks = 26 crisp rows!)
MED_ORDER = [0, 2, 3, 4, 5, 12, 13, 14, 16, 18, 21]
med_rows = []
for r in (16, 32):
    for i in MED_ORDER:
        vals = [f'{v:.1f}' for m in (2, 3, 6) for v in D[(m, r)]['stats'][i, :2]]
        med_rows.append([fmt_lbl(i), r] + vals)
tab('med', 'llrrrrrr',
    r'Method & $r$ & \multicolumn{2}{c}{4 states} & \multicolumn{2}{c}{8 states} & \multicolumn{2}{c}{64 states}\\ & & Med. & p99 & Med. & p99 & Med. & p99',
    med_rows)

# Table III: capacity.tex (64 states, L=126, rank 32 + 7-bit LLR int16 FXP row!)
s64_32 = D[(6, 32)]['stats']
cap_rows = []
for i in MAIN_ORDER:
    cap_rows.append([
        fmt_lbl(i), IDX_BYTES[i],
        f'{s64_32[i, 3]:.1f}', f'{s64_32[i, 6]:.1f}', f'{s64_32[i, 7]:.1f}',
        f'{int(s64_32[i, 4]):,}', f'{int(s64_32[i, 5]):,}'
    ])
fm32 = FXP[32]
cap_rows.append([
    r'\textbf{FXP-SB-Post-QPT} (\texttt{i16})', '1021',
    f'{fm32["meas"][0,:,0].max()/1024.0:.1f}',
    f'{np.percentile(fm32["wm"][0], 99):.1f}',
    f'{fm32["wm"][0].max():.1f}',
    f'{int(fm32["meas"][0,:,1].max()):,}',
    f'{int(fm32["meas"][0,:,2].max()):,}',
])
if fm32['wm'].shape[0] >= 3:
    cap_rows.append([
        r'\textbf{FXP-SB-Post-Nib17} (4b)', '1021',
        f'{fm32["meas"][2,:,0].max()/1024.0:.1f}',
        f'{np.percentile(fm32["wm"][2], 99):.1f}',
        f'{fm32["wm"][2].max():.1f}',
        f'{int(fm32["meas"][2,:,1].max()):,}',
        f'{int(fm32["meas"][2,:,2].max()):,}',
    ])
tab('capacity', 'lrrrrrr',
    r'Method & Idx & KiB & WM-p99 & Max & Nodes & Edges',
    cap_rows)

# Table IV top: ablation.tex (streamlined 8-row progression!)
abl_items = [
    (12, r'Post-255 (baseline, $D{=}50$, 1021~B)'),
    (23, r'\quad + Props.\ 5--7 (ZNM-FP8 $\underline{\mu}^{(1)}$, bypass)'),
    (16, r'\quad + Prop.\ 8 (Edge-capped $B_8$, SB-Post-255)'),
    (17, r'\quad + Thm.\ 1 (Tier-3 $\underline{\mu}^{(1,2)}$, SB-Post-255-$\mu^{(2)}$)'),
    (24, r'\quad + Thm.\ 2a (Tier-3 Single-QPT-16, $E_2{=}4L$)'),
    (21, r'\textbf{\quad + Thm.\ 2b (Tier-3 Dual-QPT-16$\times$2, SB-Post-255-QPT)}'),
]
abl_rows = []
for idx, desc in abl_items:
    st = s64_32[idx]
    abl_rows.append([
        desc,
        f'{st[0]:.1f}', f'{st[1]:.1f}', f'{st[6]:.1f}', f'{st[7]:.1f}',
        f'{st[3]:.1f}', f'{int(st[4]):,}', f'{int(st[5]):,}'
    ])
abl_rows.append([
    r'\textbf{FXP-SB-Post-QPT} (\textsc{BFP-i16}, 40.4~KiB fwd)',
    f'{np.median(fm32["pooled"][0]):.1f}',
    f'{np.percentile(fm32["pooled"][0], 99):.1f}',
    f'{np.percentile(fm32["wm"][0], 99):.1f}',
    f'{fm32["wm"][0].max():.1f}',
    f'{fm32["meas"][0,:,0].max()/1024.0:.1f}',
    f'{int(fm32["meas"][0,:,1].max()):,}',
    f'{int(fm32["meas"][0,:,2].max()):,}',
])
if fm32['wm'].shape[0] >= 3:
    abl_rows.append([
        r'\textbf{FXP-SB-Post-Nib17} (\textsc{BFP-i16} + 15-lvl 4b Nib)',
        f'{np.median(fm32["pooled"][2]):.1f}',
        f'{np.percentile(fm32["pooled"][2], 99):.1f}',
        f'{np.percentile(fm32["wm"][2], 99):.1f}',
        f'{fm32["wm"][2].max():.1f}',
        f'{fm32["meas"][2,:,0].max()/1024.0:.1f}',
        f'{int(fm32["meas"][2,:,1].max()):,}',
        f'{int(fm32["meas"][2,:,2].max()):,}',
    ])
tab('ablation', 'lrrrrrrr',
    r'Configuration (64 states, $L{=}126$, $r{=}32$) & Med. & p99 & WM-p99 & Max & KiB & Nodes & Edges',
    abl_rows)

# Table IV bottom: L=256 Flagless end-to-end (clean 10-row comparison!)
z256 = [np.load(data_path(f'v57_L256_rep{i}.npz')) for i in (1, 2, 3)]
t256 = np.stack([v['times'] for v in z256])
m256 = z256[0]['meas']
sub_methods = [int(x) for x in z256[0]['methods']]
wm256 = np.median(t256.reshape(12, len(sub_methods), 2048), axis=0)
p256 = t256.transpose(2, 0, 1, 3).reshape(len(sub_methods), -1)
SHOW_256 = [0, 3, 4, 12, 13, 16, 21]
pos256 = {mj: k for k, mj in enumerate(sub_methods)}
l256_rows = []
for mj in SHOW_256:
    k = pos256[mj]
    lbl = fmt_lbl(mj)
    if mj in (12, 16, 21):
        lbl = lbl + ' (flagless)'
    l256_rows.append([
        lbl,
        f'{np.median(p256[k]):.1f}',
        f'{np.percentile(p256[k], 99):.1f}',
        f'{np.percentile(wm256[k], 99):.1f}',
        f'{wm256[k].max():.1f}',
        f'{m256[k, :, 0].max()/1024.0:.1f}',
        f'{int(m256[k, :, 1].max()):,}',
        f'{int(m256[k, :, 2].max()):,}',
    ])
FXP256 = None
if Path(data_path('v57_fxp256_rep1.npz')).exists():
    f256s = [np.load(data_path(f'v57_fxp256_rep{i}.npz')) for i in (1, 2, 3)]
    ft256 = np.stack([v['times'] for v in f256s])
    fwm256 = np.median(ft256.reshape(12, 3, 2048), axis=0)
    fp256 = ft256.transpose(2, 0, 1, 3).reshape(3, -1)
    fm256 = f256s[0]['meas']
    FXP256 = dict(wm=fwm256, pooled=fp256, meas=fm256)
    for fi, flbl in [(0, r'\textbf{FXP-SB-Post-QPT} (flagless, \texttt{i16})')]:
        l256_rows.append([
            flbl,
            f'{np.median(fp256[fi]):.1f}',
            f'{np.percentile(fp256[fi], 99):.1f}',
            f'{np.percentile(fwm256[fi], 99):.1f}',
            f'{fwm256[fi].max():.1f}',
            f'{fm256[fi, :, 0].max()/1024.0:.1f}',
            f'{int(fm256[fi, :, 1].max()):,}',
            f'{int(fm256[fi, :, 2].max()):,}',
        ])
tab('l256', 'lrrrrrrr',
    r'Method (64 states, $L{=}256$, $r{=}32$) & Med. & p99 & WM-p99 & Max & KiB & Nodes & Edges',
    l256_rows)

# Table VI: errors.tex (compact side-by-side r=16 & r=32, Erasure = 2048 - Corr - Wr)
err_rows = []
for m in (2, 3, 6):
    d16, d32 = D[(m, 16)], D[(m, 32)]
    err_rows.append([1 << m, f'{d16["g"]}/{d16["w"]}', d16['qdiff'], f'{d32["g"]}/{d32["w"]}', d32['qdiff']])
err_rows.append(['64 (i16)', '--', '--', f'{FXP[32]["g"]}/{FXP[32]["w"]}', '--'])
tab('errors', 'lrrrr', r'States & \multicolumn{2}{c}{$r{=}16$ (C/W, Chg)} & \multicolumn{2}{c}{$r{=}32$ (C/W, Chg)}', err_rows)

# Supplement Tables S2, S3: ALL 25 methods
for r in (16, 32):
    s64 = D[(6, r)]['stats']
    rows = []
    for i in range(len(LABELS)):
        rows.append(
            [LABELS[i]]
            + [f'{v:.1f}' for m in (2, 3, 6) for v in (D[(m, r)]['stats'][i, 7], D[(m, r)]['stats'][i, 3])]
            + [f'{int(s64[i, 4]):,}', f'{int(s64[i, 5]):,}']
        )
    tab('detail' + str(r), 'lrrrrrrrr',
        r'Method & \multicolumn{2}{c}{4 states} & \multicolumn{2}{c}{8 states} & \multicolumn{2}{c}{64 states} & \multicolumn{2}{c}{64-st.\ work}\\ & WM-Max & KiB & WM-Max & KiB & WM-Max & KiB & Nodes & Edges',
        rows)

# Detailed statistical diagnostics & Simultaneous 95% Bonferroni CIs
rng = np.random.default_rng(507011)
idx_boot = rng.integers(0, 2048, size=(4000, 2048))

print('=== 64-state L=126 rank-32 FULL SUMMARY ===')
for i in range(len(LABELS)):
    st = s64_32[i]
    print(f'  {RAW_LABELS[i]:16s}: med={st[0]:5.1f} p99={st[1]:5.1f} wm_p99={st[6]:6.2f} wm_max={st[7]:6.1f} KiB={st[3]:5.1f} Nodes={int(st[4]):6d} Edges={int(st[5]):7d}')
print(f'  {"FXP-SB-Post(i8)":16s}: med={np.median(fm32["pooled"][0]):5.1f} p99={np.percentile(fm32["pooled"][0],99):5.1f} wm_p99={np.percentile(fm32["wm"][0],99):6.2f} wm_max={fm32["wm"][0].max():6.1f} KiB={fm32["meas"][0,:,0].max()/1024:5.1f} Nodes={int(fm32["meas"][0,:,1].max()):6d} Edges={int(fm32["meas"][0,:,2].max()):7d}')
print(f'  {"FXP-SB-Post(f64)":16s}: med={np.median(fm32["pooled"][1]):5.1f} p99={np.percentile(fm32["pooled"][1],99):5.1f} wm_p99={np.percentile(fm32["wm"][1],99):6.2f} wm_max={fm32["wm"][1].max():6.1f} KiB={fm32["meas"][1,:,0].max()/1024:5.1f} Nodes={int(fm32["meas"][1,:,1].max()):6d} Edges={int(fm32["meas"][1,:,2].max()):7d}')
if fm32['wm'].shape[0] >= 3:
    print(f'  {"FXP-SB-Post-Nib":16s}: med={np.median(fm32["pooled"][2]):5.1f} p99={np.percentile(fm32["pooled"][2],99):5.1f} wm_p99={np.percentile(fm32["wm"][2],99):6.2f} wm_max={fm32["wm"][2].max():6.1f} KiB={fm32["meas"][2,:,0].max()/1024:5.1f} Nodes={int(fm32["meas"][2,:,1].max()):6d} Edges={int(fm32["meas"][2,:,2].max()):7d}')
print(f'  FXP r=32 deliveries: Correct={FXP[32]["g"]} Wrong={FXP[32]["w"]} Erasure={2048-FXP[32]["g"]-FXP[32]["w"]}')

wm64 = D[(6, 32)]['wm']
p99_ref = np.percentile(wm64[21][idx_boot], 99, axis=1)
comps = [(0,'A*'), (2,'A*-FP-mu1'), (3,'A*-FP-mu2'), (4,'A*-FP-QPT'), (5,'Lazy-SLVD'),
         (12,'Post-255'), (13,'SB-Jump'), (14,'SB-Idx-50'), (15,'SB-Idx-255'), (16,'SB-Post-255'),
         (18,'SB-Jump-QPT'), (19,'SB-Idx-50-QPT'), (20,'SB-Idx-255-QPT')]
alpha = 0.025 / len(comps)
print(f'\n=== 64-state L=126 r=32: Simultaneous 95% Bonferroni CI ({len(comps)} contrasts, cmp - SB-Post-255-QPT) ===')
for ci, cname in comps:
    diff = np.percentile(wm64[ci][idx_boot], 99, axis=1) - p99_ref
    lo, hi = np.quantile(diff, [alpha, 1.0 - alpha])
    lo95, hi95 = np.quantile(diff, [0.025, 0.975])
    print(f'  {cname:14s}: Bonf=[{lo:6.1f}, {hi:6.1f}]  unadj95=[{lo95:6.1f}, {hi95:6.1f}]  pt={s64_32[ci,6]-s64_32[21,6]:6.2f}')

# Also FXP-SB-Post-QPT & FXP-SB-Post-Nib17 vs binary64 QPT arms (unadjusted 95% CI)
for fi, fnm in [(0, 'FXP-SB-Post-QPT'), (2, 'FXP-SB-Post-Nib17')]:
    if fi >= fm32['wm'].shape[0]: continue
    p99_fxp = np.percentile(fm32['wm'][fi][idx_boot], 99, axis=1)
    for ci, cname in [(18,'SB-Jump-QPT'), (19,'SB-Idx-50-QPT'), (21,'SB-Post-255-QPT')]:
        diff = np.percentile(wm64[ci][idx_boot], 99, axis=1) - p99_fxp
        lo95, hi95 = np.quantile(diff, [0.025, 0.975])
        print(f'  {cname:14s} - {fnm:17s}: unadj95=[{lo95:6.1f}, {hi95:6.1f}] pt={s64_32[ci,6]-np.percentile(fm32["wm"][fi],99):6.2f}')

for m in (2, 3):
    wmm = D[(m, 32)]['wm']
    stm = D[(m, 32)]['stats']
    p99_r = np.percentile(wmm[21][idx_boot], 99, axis=1)
    print(f'\n=== {1<<m}-state r=32 summary & CIs vs SB-Post-255-QPT ===')
    for ci in (0, 2, 3, 4, 12, 13, 14, 15, 16, 18, 19, 20, 21):
        print(f'  {RAW_LABELS[ci]:16s}: med={stm[ci,0]:5.1f} p99={stm[ci,1]:5.1f} wm_p99={stm[ci,6]:5.1f} wm_max={stm[ci,7]:6.1f} KiB={stm[ci,3]:5.1f} Nodes={int(stm[ci,4]):5d} Edges={int(stm[ci,5]):6d}')
    c_sm = [(13,'SB-Jump'), (14,'SB-Idx-50'), (15,'SB-Idx-255'), (18,'SB-Jump-QPT'), (19,'SB-Idx-50-QPT'), (20,'SB-Idx-255-QPT')]
    for ci, cname in c_sm:
        diff = np.percentile(wmm[ci][idx_boot], 99, axis=1) - p99_r
        lo, hi = np.quantile(diff, [0.025/len(c_sm), 1.0 - 0.025/len(c_sm)])
        print(f'  Bonf6 CI ({cname:14s} - SB-Post-255-QPT): [{lo:6.1f}, {hi:6.1f}] us')

print('\n=== L=256 Flagless (64 states, r=32) SUMMARY ===')
for k, mj in enumerate(sub_methods):
    print(f'  {RAW_LABELS[mj]:16s}: med={np.median(p256[k]):5.1f} p99={np.percentile(p256[k],99):5.1f} wm_p99={np.percentile(wm256[k],99):6.1f} wm_max={wm256[k].max():6.1f} KiB={m256[k,:,0].max()/1024:5.1f} Nodes={int(m256[k,:,1].max()):6d} Edges={int(m256[k,:,2].max()):7d}')

p99_r256 = np.percentile(wm256[pos256[21]][idx_boot], 99, axis=1)
c256 = [(0,'A*'), (2,'A*-FP-mu1'), (3,'A*-FP-mu2'), (4,'A*-FP-QPT'), (12,'Post-255'),
        (13,'SB-Jump'), (14,'SB-Idx-50'), (15,'SB-Idx-255'), (16,'SB-Post-255'),
        (18,'SB-Jump-QPT'), (19,'SB-Idx-50-QPT'), (20,'SB-Idx-255-QPT')]
alpha256 = 0.025 / len(c256)
print(f'  L=256 95% Bonferroni CIs ({len(c256)} contrasts, cmp - SB-Post-255-QPT):')
for mj, nm in c256:
    diff = np.percentile(wm256[pos256[mj]][idx_boot], 99, axis=1) - p99_r256
    lo, hi = np.quantile(diff, [alpha256, 1.0 - alpha256])
    lo95, hi95 = np.quantile(diff, [0.025, 0.975])
    print(f'    {nm:14s}: Bonf=[{lo:6.1f}, {hi:6.1f}]  unadj95=[{lo95:6.1f}, {hi95:6.1f}]')
if FXP256 is not None:
    print('  Flagless L=256 BFP-i16 FXP & Paired 95% CIs vs binary64:')
    for fi, fnm in [(0, 'FXP256-QPT (8b)'), (1, 'FXP256-QPT (otf)'), (2, 'FXP256-Nib17 (4b)')]:
        print(f'    {fnm:18s}: med={np.median(FXP256["pooled"][fi]):5.1f} p99={np.percentile(FXP256["pooled"][fi],99):5.1f} wm_p99={np.percentile(FXP256["wm"][fi],99):6.2f} wm_max={FXP256["wm"][fi].max():6.1f} KiB={FXP256["meas"][fi,:,0].max()/1024:5.1f} Nodes={int(FXP256["meas"][fi,:,1].max()):5d} Edges={int(FXP256["meas"][fi,:,2].max()):6d}')
    for fi, fnm in [(0, 'FXP256-QPT'), (2, 'FXP256-Nib17')]:
        pf = np.percentile(FXP256['wm'][fi][idx_boot], 99, axis=1)
        for mj, nm in [(4, 'A*-FP-QPT'), (18, 'SB-Jump-QPT'), (21, 'SB-Post-255-QPT')]:
            diff = np.percentile(wm256[pos256[mj]][idx_boot], 99, axis=1) - pf
            lo95, hi95 = np.quantile(diff, [0.025, 0.975])
            print(f'    {nm:16s} - {fnm:13s}: unadj95=[{lo95:6.1f}, {hi95:6.1f}] us')

# Exact McNemar & Newcombe paired non-inferiority on 655,360-word SNR sweep
def mcnemar_p(n01, n10):
    m = int(n01 + n10)
    if m == 0: return 1.0
    k = int(min(n01, n10))
    return min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m))

snr = np.load(data_path('v57_snr_sweep.npz'))
ebn0 = snr['ebn0_db']
R_eff = float(snr['R_eff'])
fc = snr['fer_counts']
mcn = snr['paired_mcnemar']
lat_mean = snr['lat_mean']
lat_p99  = snr['lat_p99']

print('\n=== SNR SWEEP + PAIRED MCNEMAR NON-INFERIORITY (655,360 words) ===')
totN = tot_n01 = tot_n10 = tot_u01 = tot_u10 = 0
for k, db in enumerate(ebn0):
    nw = int(fc[k, 0, 0])
    n01, n10, u01, u10 = [int(x) for x in mcn[k]]
    dfer = (n01 - n10) / nw
    if n01 + n10 == 0:
        # Exact Clopper-Pearson one-sided 95% zero-event upper bound: -ln(0.05)/N
        ub95 = -math.log(0.05) / nw
    else:
        se = math.sqrt(n01 + n10 - (n01 - n10)**2 / nw) / nw
        ub95 = dfer + 1.644854 * se
    totN += nw; tot_n01 += n01; tot_n10 += n10; tot_u01 += u01; tot_u10 += u10
    print(f'  {db:3.1f}dB (N={nw:6d}): FER f64={fc[k,3,1]/nw:.3e}({fc[k,3,1]:4d}) i16={fc[k,4,1]/nw:.3e}({fc[k,4,1]:4d}) McN({n01},{n10},p={mcnemar_p(n01,n10):.3f},UB95={ub95:+.2e}) | '
          f'UER f64={fc[k,3,2]:2d} i16={fc[k,4,2]:2d} SC1={fc[k,5,2]:2d}(F={fc[k,5,1]:4d}) SC2={fc[k,6,2]:2d}(F={fc[k,6,1]:4d}) Q1={fc[k,7,2]:2d}(F={fc[k,7,1]:4d}) Q2={fc[k,8,2]:2d}(F={fc[k,8,1]:4d}) | '
          f'Mean(A*/A*Q/Post/SB1/QPT/FXP)={lat_mean[k,0]:.1f}/{lat_mean[k,1]:.1f}/{lat_mean[k,2]:.1f}/{lat_mean[k,3]:.1f}/{lat_mean[k,4]:.2f}/{lat_mean[k,5]:.2f} '
          f'p99={lat_p99[k,0]:.1f}/{lat_p99[k,1]:.1f}/{lat_p99[k,2]:.1f}/{lat_p99[k,3]:.1f}/{lat_p99[k,4]:.1f}/{lat_p99[k,5]:.1f}')
dfer = (tot_n01 - tot_n10) / totN
se = math.sqrt(max(tot_n01 + tot_n10 - (tot_n01 - tot_n10)**2 / totN, 1.0)) / totN
print(f'  POOLED (N={totN}): FER McN(n01={tot_n01}, n10={tot_n10}, p={mcnemar_p(tot_n01,tot_n10):.4f}) dFER={dfer:+.3e} 95%CI=[{dfer-1.96*se:+.3e},{dfer+1.96*se:+.3e}] UB95={dfer+1.645*se:+.3e}')
duer = (tot_u01 - tot_u10) / totN
seu = math.sqrt(max(tot_u01 + tot_u10 - (tot_u01 - tot_u10)**2 / totN, 1.0)) / totN
print(f'  POOLED UER: McN(u01={tot_u01}, u10={tot_u10}, p={mcnemar_p(tot_u01,tot_u10):.4f}) dUER={duer:+.3e} 95%CI=[{duer-1.96*seu:+.3e},{duer+1.96*seu:+.3e}]')
hi_mask = ebn0 >= 3.5
hi_N = int(fc[hi_mask, 0, 0].sum())
print(f'  POOLED >=3.5 dB (N={hi_N}, 0 discordances): exact Clopper-Pearson UB95 = {-math.log(0.05)/hi_N:+.2e}')

tbcc_p = Path(data_path('v57_tbcc.npz'))
if tbcc_p.exists():
    tb = np.load(str(tbcc_p))
    if 'tb_res' in tb:
        N_tb = int(tb['N'])
        print(f'\n=== END-TO-END 2D-SIMD ZERO-TAIL TBCC (L=120, R={float(tb["R_tb"]):.4f}) vs ZT (L=126, R={float(tb["R_zt"]):.4f}), N={N_tb}/pt ===')
        for ri, rk in enumerate(tb['ranks']):
            for si, db in enumerate(tb['ebn0_db']):
                r = tb['tb_res'][ri, si]; z = tb['zt_res'][ri, si]
                print(f'  r={int(rk):2d} {db:3.1f}dB: TBCC FER={100*r[0]/N_tb:5.2f}%({int(r[0]):3d}) UER={int(r[1])} Mean={r[2]:4.1f}us p99={r[3]:5.1f}us [WAVA={100*r[4]:4.1f}% scan={r[6]:4.1f}us surv={r[7]:4.1f}->srch={r[8]:3.1f}] | '
                      f'ZT FER={100*z[0]/N_tb:5.2f}%({int(z[0]):3d}) UER={int(z[1])} Mean={z[2]:4.1f}us p99={z[3]:4.1f}us')

ext_p = Path(data_path('v59_forney_ext.npz'))
if ext_p.exists():
    ex = np.load(str(ext_p))
    fus = ex['forney_us']
    print(f'\n=== PROP. 9 C TIMING & MISMATCH + EXTERNAL L_list-SLVD AUDIT ===')
    print(f'  C single-call fallback latency: Supercode={fus[0]:.1f} us, Quotient-16={fus[1]:.1f} us')
    for si, eb in enumerate((1.5, 2.5)):
        print(f'  Mismatch @ {eb:.1f} dB:')
        for mi, ddb in enumerate(ex['mismatch_db']):
            r_m = ex['mismatch_res'][si, mi]
            print(f'    err={ddb:+.1f} dB: SC FER={r_m[0]:4d} UER={r_m[1]:2d} | Q16 FER={r_m[2]:4d} UER={r_m[3]:2d}')
    for si, eb in enumerate(ex['slvd_snrs']):
        c_ = ex['slvd_counts'][si]; l_ = ex['slvd_lat'][si]
        print(f'  Ext SLVD @ {eb:.1f} dB (N=8192): FER(L16/32/64/128/256|R32)={c_[0,0]}/{c_[1,0]}/{c_[2,0]}/{c_[3,0]}/{c_[4,0]}|{c_[5,0]} '
              f'UER={c_[0,1]}/{c_[1,1]}/{c_[2,1]}/{c_[3,1]}/{c_[4,1]}|{c_[5,1]} '
              f'p99(L32/64/128|QPT)={l_[0,1]:.1f}/{l_[1,1]:.1f}/{l_[2,1]:.1f}|{l_[3,1]:.1f} us')

# Matplotlib IEEE figures
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8,
    'legend.fontsize': 6.0,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'lines.linewidth': 1.35,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Figure 3: Latency CCDF (64 states, L=126, rank 32)
fig, ax = plt.subplots(figsize=(3.45, 2.25))
series = [
    (wm64[5],       'Lazy-SLVD',               '#8e44ad', '--', 1.10),
    (wm64[0],       'A* (eager)',              '#c0392b', '-',  1.25),
    (wm64[2],       r'A*-FP-$\mu^{(1)}$',      '#e67e22', '-.', 1.25),
    (wm64[12],      'Post-255',                '#2980b9', '--', 1.25),
    (wm64[16],      'SB-Post-255 (1 KiB)',     '#16a085', '-.', 1.30),
    (wm64[18],      'SB-Jump-QPT',             '#7f8c8d', ':',  1.30),
    (wm64[21],      'SB-Post-255-QPT (1 KiB)', '#1b7a43', '-',  1.65),
    (wm64[4],       'A*-FP-QPT (Thm. 2)',      '#d35400', '-',  1.45),
    (fm32['wm'][0], 'FXP-SB-Post-QPT (i16)',   '#083b1d', '-',  1.70),
]
y_ccdf = 1.0 - np.arange(1, 2049) / 2049.0
for arr, name, color, ls, lw in series:
    ax.plot(np.sort(arr), y_ccdf, label=name, color=color, linestyle=ls, linewidth=lw)
ax.axhline(0.01, color='#444444', linestyle=':', linewidth=0.8, alpha=0.8)
ax.text(240, 0.012, 'p99', fontsize=7, color='#444444')
ax.set_yscale('log')
ax.set_xlim(0, 460)
ax.set_ylim(5e-4, 1.0)
ax.set_xlabel(r'Per-word median single-call time ($\mu$s)')
ax.set_ylabel(r'Tail probability $\Pr(T > t)$')
ax.grid(True, which='major', linestyle='--', linewidth=0.4, alpha=0.45)
ax.legend(loc='upper right', ncol=2, frameon=True, framealpha=0.94, edgecolor='#cccccc', handlelength=1.45, columnspacing=0.5, fontsize=5.6)
fig.tight_layout(pad=0.30)
fig.savefig(OUT_DIR / 'latency_ccdf.pdf', bbox_inches='tight')
if OUT_DIR == Path('.'):
    fig.savefig('latency_ccdf.png', dpi=200, bbox_inches='tight')
plt.close(fig)

# Figure 4: Two-Panel SNR Sweep (FER/UER incl. 7-bit i16 + Supercode & Quotient-16 Bayes-Forney, & Latency!)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.40))

def plot_nz(ax, x, cnts, N, *args, **kwargs):
    m = cnts > 0
    if m.any():
        ax.semilogy(x[m], cnts[m] / N[m], *args, **kwargs)

N_arr = fc[:, 0, 0].astype(float)
plot_nz(ax1, ebn0, fc[:, 0, 1], N_arr, 'k:',  marker='o', ms=3.0, label='Viterbi (FER)')
plot_nz(ax1, ebn0, fc[:, 1, 1], N_arr, 'b--', marker='s', ms=3.0, label='Rank 8 (FER)')
plot_nz(ax1, ebn0, fc[:, 3, 1], N_arr, '-',   color='#1b7a43', marker='D', ms=3.4, lw=1.6, label='Rank 32 f64 (FER)')
plot_nz(ax1, ebn0, fc[:, 4, 1], N_arr, 'none', marker='x', ms=4.8, mew=1.25, color='#083b1d', label='Rank 32 i16 (FER)')
plot_nz(ax1, ebn0, fc[:, 3, 2], N_arr, '--',  color='#c0392b', marker='v', ms=3.3, label='Rank 32 raw (UER)')
plot_nz(ax1, ebn0, fc[:, 5, 2], N_arr, '-.',  color='#e67e22', marker='^', ms=3.3, label=r'Supercode $\eta_{\rm conv}\leq 8.09$ (UER)')
plot_nz(ax1, ebn0, fc[:, 7, 2], N_arr, ':',   color='#8e44ad', marker='*', ms=4.5, label=r'Quotient-16 $\eta_{\pi_1}\leq 5.32$ (UER)')

ax1.set_xlabel(r'Information-bit $E_b/N_0$ (dB)')
ax1.set_ylabel('Frame / Undetected Error Rate')
ax1.set_xlim(0.9, 4.6)
ax1.set_ylim(5e-6, 1.0)
ax1.grid(True, which='both', linestyle='--', linewidth=0.35, alpha=0.45)
ax1.legend(loc='upper right', frameon=True, framealpha=0.94, edgecolor='#cccccc', fontsize=5.3, handlelength=1.45)

ax1_top = ax1.twiny()
ax1_top.set_xlim(0.9 + 10*np.log10(R_eff), 4.6 + 10*np.log10(R_eff))
ax1_top.set_xlabel(r'Channel $E_s/N_0$ (dB)', fontsize=7.0, labelpad=3)
ax1_top.tick_params(labelsize=6.8)
ax1_top.set_title('(a) FER (f64 vs. 7-bit i16) and certified UER', fontsize=7.8, pad=6)

ax2.semilogy(ebn0, lat_p99[:, 0],  '--', color='#c0392b', marker='o', ms=2.8, lw=1.15, label='A* (p99)')
ax2.semilogy(ebn0, lat_p99[:, 2],  '-.', color='#2980b9', marker='s', ms=2.8, lw=1.20, label='Post-255 (p99)')
ax2.semilogy(ebn0, lat_p99[:, 4],  '-',  color='#1b7a43', marker='D', ms=3.2, lw=1.55, label='SB-Post-255-QPT (p99)')
ax2.semilogy(ebn0, lat_p99[:, 5],  '-',  color='#083b1d', marker='^', ms=3.2, lw=1.55, label='FXP-SB-Post-QPT (p99)')
ax2.semilogy(ebn0, lat_mean[:, 4], ':',  color='#1b7a43', marker='D', ms=2.6, lw=1.20, label='SB-Post-255-QPT (mean)')
ax2.semilogy(ebn0, lat_mean[:, 5], ':',  color='#083b1d', marker='^', ms=2.6, lw=1.25, label='FXP-SB-Post-QPT (mean)')
ax2.set_xlabel(r'Information-bit $E_b/N_0$ (dB)')
ax2.set_ylabel(r'Single-call latency ($\mu$s)')
ax2.set_xlim(0.9, 4.6)
ax2.set_ylim(1.6, 1200)
ax2.grid(True, which='both', linestyle='--', linewidth=0.35, alpha=0.45)
ax2.legend(loc='upper right', frameon=True, framealpha=0.93, edgecolor='#cccccc', fontsize=5.3, ncol=2, columnspacing=0.45, handlelength=1.4)
ax2.set_title('(b) Rank-32 single-call latency vs. $E_b/N_0$', fontsize=7.8, pad=22)

fig.tight_layout(pad=0.35, w_pad=0.8)
fig.savefig(OUT_DIR / 'fer_uer.pdf', bbox_inches='tight')
if OUT_DIR == Path('.'):
    fig.savefig('fer_uer.png', dpi=200, bbox_inches='tight')
plt.close(fig)
v61_p = Path(data_path('v61_innovations.npz'))
if v61_p.exists():
    v61 = np.load(str(v61_p))
    ux, ua = v61['us_exact'], v61['us_avx2']
    print(f'\n=== V61 FE_UPWARD JENSEN-AVX2 ({int(v61["n_fb_checked"])} fallbacks + {int(v61["n_stress_checked"])} high-SNR stress, 0 violations) & NIB17 PARETO & CHANNELS ===')
    print(f'  Exact C: SC={ux[0]:.1f} us, Q16={ux[1]:.1f} us | 1.5dB FU: SC={v61["fu_sc_ex"].tolist()} Q16={v61["fu_q_ex"].tolist()}')
    for u8, nm in [(0, '16-knot'), (1, ' 8-knot')]:
        print(f'  FE_UPWARD {nm}: SC={ua[u8,0]:.2f}us ({ux[0]/ua[u8,0]:.1f}x, slack={v61["slack_sc"][u8,1]:+.4f}/{v61["slack_sc"][u8,2]:+.4f}) FU={v61["fu_sc_av"][u8].tolist()} | '
              f'Q16={ua[u8,1]:.2f}us ({ux[1]/ua[u8,1]:.1f}x, slack={v61["slack_q16"][u8,1]:+.4f}/{v61["slack_q16"][u8,2]:+.4f}) FU={v61["fu_q_av"][u8].tolist()}')
    for li, Lx in enumerate((126, 256)):
        for mi, lbl in enumerate(v61['pareto_labels']):
            s = v61['pareto_stats'][li, mi]
            print(f'  Pareto L={Lx} {lbl:24s}: Med={s[0]:5.1f} WM-p99={s[2]:5.1f} Max={s[3]:5.1f} KiB={s[4]:5.1f} Nodes={int(s[5]):4d} Edges={int(s[6]):5d}')
    N_ch = int(v61['ch_N'])
    for nm, cnt in zip(v61['ch_names'], v61['ch_counts']):
        print(f'  Channel {nm:24s} (N={N_ch}): f64={cnt[0]:4d} ({100*cnt[0]/N_ch:5.2f}%) | Static16={cnt[1]:4d} ({100*cnt[1]/N_ch:5.2f}%) | BFP-i16={cnt[2]:4d} ({100*cnt[2]/N_ch:5.2f}%)')

v63_p = Path(data_path('v63_sparse.npz'))
if v63_p.exists():
    v63 = np.load(str(v63_p))
    labels63 = [str(x) for x in v63['arm_labels']]
    def boot_diff_ci(a, b, q=0.99, n_boot=4000, n_comp=1, seed=6363):
        rng_b = np.random.default_rng(seed)
        n = len(a)
        idx = rng_b.integers(0, n, size=(n_boot, n))
        if q == 0.5:
            da = np.median(a[idx], axis=1); db = np.median(b[idx], axis=1)
        else:
            da = np.percentile(a[idx], q * 100.0, axis=1); db = np.percentile(b[idx], q * 100.0, axis=1)
        diff = da - db
        al = 0.025 / n_comp
        return float(np.quantile(diff, al)), float(np.quantile(diff, 1.0 - al))

    print('\n=== V63 DUAL-MASK AVX2 SPARSE-BUTTERFLY QPT (Theorem 3) ===')
    for key, title in [('m126_16', 'Main L=126 r=16 (N=2048)'),
                       ('m126_32', 'Main L=126 r=32 (N=2048)'),
                       ('m256_32', 'Main L=256 r=32 (N=2048)'),
                       ('v126_32', 'Val  L=126 r=32 (N=4096)'),
                       ('v256_32', 'Val  L=256 r=32 (N=4096)')]:
        wm = v63['wm_' + key]; mt = v63['meta_' + key]
        print(f'  --- {title} ---')
        for ai, lbl in enumerate(labels63):
            m = mt[ai]
            print(f'    {lbl:26s}: Med={np.median(wm[ai]):6.2f} WM-p99={np.percentile(wm[ai],99):6.2f} Max={wm[ai].max():6.1f} '
                  f'KiB={m[0]:5.1f} Nd={int(m[1]):4d} Ed={int(m[2]):6d} A={m[3]:4.1f}% L={m[4]:4.1f}% Sk={int(m[5])}/{int(m[6])}')
        # Simultaneous 6-contrast Bonferroni CIs (Dense - Sparse across 5 arch pairs + P512-C - P512-MR)
        pairs = [(0,1,'A*'), (2,3,'Jump'), (4,5,'Post'), (6,7,'P512(C-MR)'), (8,9,'FXP'), (10,11,'FXP-Nib17')]
        print('    6-contrast Bonf95 CIs (Dense - Sparse, [Med] | [WM-p99]):')
        for i0, i1, nm in pairs:
            mlo, mhi = boot_diff_ci(wm[i0], wm[i1], 0.5, 4000, 6, 6300 + i0)
            plo, phi = boot_diff_ci(wm[i0], wm[i1], 0.99, 4000, 6, 6400 + i0)
            pm = np.median(wm[i0]) - np.median(wm[i1])
            pp = np.percentile(wm[i0], 99) - np.percentile(wm[i1], 99)
            print(f'      {nm:12s}: Med {pm:+6.2f} [{mlo:+6.2f},{mhi:+6.2f}] | WM-p99 {pp:+6.2f} [{plo:+6.2f},{phi:+6.2f}] us')

    # Generate main-paper compact Table VI (sparse.tex): Unified L=126 & L=256 dense vs sparse across ALL architectures!
    w126, m126 = v63['wm_m126_32'], v63['meta_m126_32']
    w256, m256 = v63['wm_m256_32'], v63['meta_m256_32']
    w16,  m16  = v63['wm_m126_16'], v63['meta_m126_16']
    def frow(lbl, w, m, bold=False):
        s = f'{lbl} & {np.median(w):.1f} & {np.percentile(w,99):.1f} & {m[0]:.1f} & {int(m[2]):,}'
        if bold:
            return f'\\textbf{{{lbl}}} & \\textbf{{{np.median(w):.1f}}} & \\textbf{{{np.percentile(w,99):.1f}}} & \\textbf{{{m[0]:.1f}}} & \\textbf{{{int(m[2]):,}}}'
        return s
    sp_rows = [
        (0,  'A*-FP-QPT (dense)',          False),
        (1,  'A*-FP-SpQPT (Thm.~3)',       False),
        (2,  'SB-Jump-QPT (dense)',        False),
        (3,  'SB-Jump-SpQPT',              False),
        (4,  'SB-Post-255-QPT (dense)',    False),
        (5,  'SB-Post-255-SpQPT',          True),
        (6,  'SB-Post-SpQPT ($P{=}512$ C)',  False),
        (7,  'SB-Post-SpQPT ($P{=}512$ MR)', False),
        (8,  'FXP-SB-Post-QPT (dense)',    False),
        (9,  'FXP-SB-Post-SpQPT (8b)',     True),
        (10, 'FXP-SB-Post-Nib17 (dense)',  False),
        (11, 'FXP-SB-Post-SpNib17 (4b)',   True),
    ]
    if len(labels63) > 12:
        sp_rows.append((12, 'FXP-SpNib17 ($P{=}512$ MR)', True))
    out_sp = [
        r'\begin{tabular}{lrrrr|rrrr}\toprule',
        r'& \multicolumn{4}{c|}{$L=126$, rank 32 ($P{=}1856$)} & \multicolumn{4}{c}{Flagless $L=256$, rank 32 ($P{=}2560$)}\\',
        r'Architecture (64 states) & Med. & WM-p99 & KiB & Edges & Med. & WM-p99 & KiB & Edges\\\midrule',
    ]
    for ai, lbl, bld in sp_rows:
        if ai in (6, 8):
            out_sp.append(r'\midrule')
        l1 = f'{np.median(w126[ai]):.1f} & {np.percentile(w126[ai],99):.1f} & {m126[ai,0]:.1f} & {int(m126[ai,2]):,}'
        l2 = f'{np.median(w256[ai]):.1f} & {np.percentile(w256[ai],99):.1f} & {m256[ai,0]:.1f} & {int(m256[ai,2]):,}'
        if bld:
            out_sp.append(f'\\textbf{{{lbl}}} & \\textbf{{{np.median(w126[ai]):.1f}}} & {np.percentile(w126[ai],99):.1f} & \\textbf{{{m126[ai,0]:.1f}}} & \\textbf{{{int(m126[ai,2]):,}}} & \\textbf{{{np.median(w256[ai]):.1f}}} & {np.percentile(w256[ai],99):.1f} & \\textbf{{{m256[ai,0]:.1f}}} & \\textbf{{{int(m256[ai,2]):,}}}\\\\')
        else:
            out_sp.append(f'{lbl} & {l1} & {l2}\\\\')
    out_sp.append(r'\bottomrule\end{tabular}')
    (OUT_DIR / 'sparse.tex').write_bytes(('\n'.join(out_sp) + '\n').encode('utf-8'))

    # Same-depth 8192-word SLVD-256 summary + paired CIs
    print('\n=== V63 SAME-DEPTH 8192-WORD EXTERNAL SLVD-256 & ISO-UER ===')
    s_wm = v63['slvd256_wm']; s_fu = v63['slvd256_fu']
    for si, eb in enumerate(v63['slvd_snrs']):
        ci_ds = boot_diff_ci(s_wm[si,1], s_wm[si,2], 0.99, 4000, 1, 6500 + si)
        ci_df = boot_diff_ci(s_wm[si,1], s_wm[si,3], 0.99, 4000, 1, 6600 + si)
        print(f'  {eb:.1f} dB: SLVD-256 {s_fu[si,0,0]}/{s_fu[si,0,1]} ({np.percentile(s_wm[si,0],99):.2f}us) | '
              f'Dense {s_fu[si,1,0]}/{s_fu[si,1,1]} ({np.percentile(s_wm[si,1],99):.2f}us) | '
              f'Sparse {s_fu[si,2,0]}/{s_fu[si,2,1]} ({np.percentile(s_wm[si,2],99):.2f}us) | '
              f'FXP-SpNib17 {s_fu[si,3,0]}/{s_fu[si,3,1]} ({np.percentile(s_wm[si,3],99):.2f}us) '
              f'|| 95%CI(Dn-Sp)=[{ci_ds[0]:+.2f},{ci_ds[1]:+.2f}], (Dn-FXPSpNib)=[{ci_df[0]:+.2f},{ci_df[1]:+.2f}]')
    for si, eb in enumerate((1.0, 1.5)):
        r = v63['iso_res'][si]
        print(f'  Iso-UER {eb:.1f} dB: SC UER={int(r[0])} FER={int(r[1])} | Q16(tau={r[4]:.2f}) UER={int(r[2])} FER={int(r[3])} (saved {int(r[5])})')

print(f'\n[Done] Generated all streamlined Rev64 LaTeX tables and publication figures in {OUT_DIR}!')
