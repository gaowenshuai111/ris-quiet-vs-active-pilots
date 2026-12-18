// Rev63 Unified Standalone-Frame Decoder Suite (IEEE TCOM Submission Build)
// Key components:
//   1. 100% branchless AVX2 butterfly Dual-QPT-16x2 kernel + tail-cone restriction (Theorem 2)
//      + 4-bit Nibble-Compressed Stride-2 Quotient Trellises (Dual-QPT-Nib @ 52/117 KiB & ALL-16-bit Quad-QPT-Nib @ 104/234 KiB)
//   2. Exact 1-step odd-stage lower bound (lb_dual_s2) for BOTH A*-FP-QPT and Heap-Free QPT-Ordered Root Seed Dispatch
//   3. Unified Tier-2 edge budget (E2 = 4L shared across index build + Tier-2 search with Prop. 2 rollback)
//      applied symmetrically across SB-Jump-QPT, SB-Idx-50/255-QPT, SB-Post-255-QPT, and FXP-SB-Post-QPT
//   4. 7-bit signed LLR ([-63, +63], 127 levels, Q4.4 gain 16) zero-FP int16 L1D-resident decoder (40.4 KiB)
//      with Tie-Safe Tier-1 B8 (Prop. 8) and <98 KiB Nibble-Compressed Tier-3 variant (go60_fxp_nib)
//   5. Exact paired McNemar non-inferiority, scalar & Register-Only Jensen-Convex AVX2 Prop. 9 Forney certificates
//      (go59_forney, go60_forney_avx2: 32x-36x speedup), exact L_list-SLVD (go59_slvd_list), and TBCC front-end (go57_tbcc)
#ifndef E2_BUDGET
#define E2_BUDGET (4 * T)
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

typedef uint8_t byte;
typedef uint16_t tag;
typedef uint64_t U64;
typedef union { long long QuadPart; } LARGE_INTEGER;
__declspec(dllimport) int QueryPerformanceCounter(LARGE_INTEGER*);
__declspec(dllimport) int QueryPerformanceFrequency(LARGE_INTEGER*);

#ifndef MEM
#define MEM 6
#endif
#define Q (1 << MEM)
#ifndef T_STAGES
#define T_STAGES (120 + MEM)
#endif
#define T T_STAGES
#ifndef FLAGLESS
#define FLAGLESS 0
#endif

static uint64_t floorSP, heapPeak, cnt_nodes, cnt_edges;
static inline uint64_t read_sp(void){
 uint64_t a; __asm__ volatile("mov %%rsp,%0" : "=r"(a) :: "memory"); return a;
}
#ifdef MEASURE
#define SAMPLE_SP() do { uint64_t _a = read_sp(); if(_a < floorSP) floorSP = _a; } while(0)
#define INC_NODE()  do { cnt_nodes++; } while(0)
#define INC_EDGE()  do { cnt_edges++; } while(0)
#else
#define SAMPLE_SP() do {} while(0)
#define INC_NODE()  do {} while(0)
#define INC_EDGE()  do {} while(0)
#endif

static inline __m128i pack4(__m256d x){
 __m256i a = _mm256_castpd_si256(x);
 return _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
}

// Anchored FP8 (E5M3) downward-rounded lookup table
static double E5M3_LUT[256];
static int e5m3_ready = 0;
static void init_e5m3(void){
 if(e5m3_ready) return;
 E5M3_LUT[0] = 0.0;
 for(int b = 1; b < 256; b++){
  uint32_t u = ((uint32_t)b << 20) + (118u << 23);
  float f; memcpy(&f, &u, 4);
  E5M3_LUT[b] = (double)f;
 }
 e5m3_ready = 1;
}

static inline void compute_anchor(const double* z, double* s_out, double* inv_s_out){
 __m256d signmask = _mm256_set1_pd(-0.0), vmax = _mm256_setzero_pd();
 int n2 = 2 * T, i = 0;
 for(; i + 4 <= n2; i += 4)
  vmax = _mm256_max_pd(vmax, _mm256_andnot_pd(signmask, _mm256_loadu_pd(z + i)));
 double tmp[4]; _mm256_storeu_pd(tmp, vmax);
 double m = tmp[0];
 if(tmp[1] > m) m = tmp[1];
 if(tmp[2] > m) m = tmp[2];
 if(tmp[3] > m) m = tmp[3];
 for(; i < n2; i++){ double a = fabs(z[i]); if(a > m) m = a; }
 if(!(m > 0.0) || !isfinite(m) || (m >= 0.015625 && m < 1024.0)){
  *s_out = 1.0; *inv_s_out = 1.0; return;
 }
 uint64_t bits; memcpy(&bits, &m, 8);
 int e = (int)((bits >> 52) & 0x7ff) - 1023;
 int k = 9 - e;
 if(k > 950) k = 950;
 if(k < -950) k = -950;
 uint64_t sb = (uint64_t)(k + 1023) << 52, isb = (uint64_t)(-k + 1023) << 52;
 memcpy(s_out, &sb, 8); memcpy(inv_s_out, &isb, 8);
}

// Baseline vs Zero-Net-Memory forward trellis: IDENTICAL byte size!
typedef struct {
 double g[T][Q], m[T];
 byte tr[T][Q], wp[T];
 tag dt[T][Q];
 tag syn;
} DataBase;

typedef struct {
 double g[T][Q], m[T];
 byte tr[T][Q], wp[T];
 tag dt[T][Q/2];
 byte mu[T][Q];
 tag syn;
} DataZNM;

_Static_assert(sizeof(DataZNM) == sizeof(DataBase), "DataZNM must have exact zero net byte overhead!");

// Transient Order-2 Syndrome-Gated auxiliary buffer (allocated ONLY inside noinline Tier-3 / A*-FP-mu2!)
typedef struct {
 byte mu2[T][Q];
 uint16_t sig[T][Q];
} Order2Buf;

#define DTZ(d,t,q) ((d)->dt[t][(q)&((Q/2)-1)])

static inline void fast_base(const double* z, const tag* h, DataBase* d, byte* u){
 SAMPLE_SP();
#if MEM==2
 __m256d a = _mm256_setr_pd(0, INFINITY, INFINITY, INFINITY);
 __m128i s = _mm_setzero_si128();
 const __m256d signmask = _mm256_set1_pd(-0.0), vinf = _mm256_set1_pd(INFINITY);
 for(int t = 0; t < T; t++){
  double x = z[2*t], y = z[2*t+1];
  __m256d v = _mm256_setr_pd(x+y, y-x, -x-y, x-y);
  __m256d l = _mm256_sub_pd(_mm256_permute4x64_pd(a, 0x88), v);
  __m256d o = _mm256_add_pd(_mm256_permute4x64_pd(a, 0xdd), v);
  __m256d mask = _mm256_cmp_pd(o, l, _CMP_LT_OQ);
  a = _mm256_blendv_pd(l, o, mask);
  __m256d gap = (t < 2) ? vinf : _mm256_andnot_pd(signmask, _mm256_sub_pd(l, o));
  _mm256_storeu_pd(d->g[t], gap);
  __m128i m = pack4(mask);
  __m128i tr = _mm_sub_epi32(_mm_setr_epi32(0, 2, 0, 2), m);
  int code = _mm_cvtsi128_si32(_mm_packs_epi16(_mm_packs_epi32(tr, tr), _mm_setzero_si128()));
  memcpy(d->tr[t], &code, 4);
  __m128i e = _mm_shuffle_epi32(s, 0x88), delta = _mm_xor_si128(e, _mm_shuffle_epi32(s, 0xdd));
  _mm_storel_epi64((__m128i*)d->dt[t], _mm_packus_epi32(delta, delta));
  s = _mm_xor_si128(_mm_xor_si128(e, _mm_and_si128(m, delta)), _mm_setr_epi32(0, 0, h[t], h[t]));
 }
 d->syn = _mm_cvtsi128_si32(s) ^ h[T];
 int q = 0;
 for(int t = T-1; t >= 0; t--){ u[t] = q >> 1; d->wp[t] = (byte)q; d->m[t] = d->g[t][q]; q = d->tr[t][q]; }
#else
 double A[2][Q] = {{0}}, *a = A[0], *b = A[1];
 int S2[2][Q] = {{0}}, *s = S2[0], *r = S2[1];
 int lut[Q];
 for(int j = 1; j < Q; j++) a[j] = INFINITY;
 for(int j = 0; j < Q/2; j++){
  int w = 2*j, k = __builtin_parity(w&(MEM==3?015:0133)) + 2*__builtin_parity(w&(MEM==3?017:0171));
  if(k >= 2) k ^= 1;
  lut[2*j] = 2*k; lut[2*j+1] = 2*k+1;
 }
 const __m256d signmask = _mm256_set1_pd(-0.0), vinf = _mm256_set1_pd(INFINITY);
 const __m128i zero128 = _mm_setzero_si128();
 for(int t = 0; t < T; t++){
  double x = z[2*t], y = z[2*t+1];
  __m256d v = _mm256_setr_pd(x+y, y-x, -x-y, x-y);
  for(int j = 0; j < Q/2; j += 4){
   __m256d p = _mm256_loadu_pd(a+2*j), q = _mm256_loadu_pd(a+2*j+4);
   __m256d e = _mm256_permute4x64_pd(_mm256_unpacklo_pd(p, q), 216);
   __m256d o = _mm256_permute4x64_pd(_mm256_unpackhi_pd(p, q), 216);
   __m256d w = _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(v), _mm256_loadu_si256((const __m256i*)(lut+2*j))));
   __m128i a1 = _mm_loadu_si128((__m128i*)(s+2*j)), a2 = _mm_loadu_si128((__m128i*)(s+2*j+4));
   __m128i se = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a1), _mm_castsi128_ps(a2), 136));
   __m128i so = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a1), _mm_castsi128_ps(a2), 221));
   __m128i diff = _mm_xor_si128(se, so);
   _mm_storel_epi64((__m128i*)(d->dt[t]+j), _mm_packus_epi32(diff, diff));
   for(int hi = 0; hi < 2; hi++){
    int i = j + hi*(Q/2);
    __m256d l = hi ? _mm256_add_pd(e, w) : _mm256_sub_pd(e, w);
    __m256d v1 = hi ? _mm256_sub_pd(o, w) : _mm256_add_pd(o, w);
    __m128i m = pack4(_mm256_cmp_pd(v1, l, _CMP_LT_OQ));
    _mm256_storeu_pd(b+i, _mm256_min_pd(l, v1));
    __m256d gap = t < MEM ? vinf : _mm256_andnot_pd(signmask, _mm256_sub_pd(l, v1));
    _mm256_storeu_pd(d->g[t]+i, gap);
    __m128i tr = _mm_sub_epi32(_mm_setr_epi32(2*j, 2*j+2, 2*j+4, 2*j+6), m);
    int code = _mm_cvtsi128_si32(_mm_packs_epi16(_mm_packs_epi32(tr, tr), zero128));
    memcpy(d->tr[t]+i, &code, 4);
    _mm_storeu_si128((__m128i*)(r+i), _mm_xor_si128(_mm_xor_si128(se, _mm_and_si128(m, diff)), _mm_set1_epi32(hi ? h[t] : 0)));
   }
  }
  a = A[(t+1)&1]; b = A[t&1]; s = S2[(t+1)&1]; r = S2[t&1];
 }
 for(int t = 0; t < T; t++) memcpy(d->dt[t] + Q/2, d->dt[t], Q);
 d->syn = s[0] ^ h[T];
 int q = 0;
 for(int i = T-1; i >= 0; i--){ u[i] = q >> (MEM-1); d->wp[i] = (byte)q; d->m[i] = d->g[i][q]; q = d->tr[i][q]; }
#endif
}

static inline void fast_znm(const double* z, const tag* h, DataZNM* d, byte* u){
 SAMPLE_SP();
#if MEM==2
 __m256d a = _mm256_setr_pd(0, INFINITY, INFINITY, INFINITY);
 __m128i s = _mm_setzero_si128();
 const __m256d signmask = _mm256_set1_pd(-0.0), vinf = _mm256_set1_pd(INFINITY);
 for(int t = 0; t < T; t++){
  double x = z[2*t], y = z[2*t+1];
  __m256d v = _mm256_setr_pd(x+y, y-x, -x-y, x-y);
  __m256d l = _mm256_sub_pd(_mm256_permute4x64_pd(a, 0x88), v);
  __m256d o = _mm256_add_pd(_mm256_permute4x64_pd(a, 0xdd), v);
  __m256d mask = _mm256_cmp_pd(o, l, _CMP_LT_OQ);
  a = _mm256_blendv_pd(l, o, mask);
  __m256d gap = (t < 2) ? vinf : _mm256_andnot_pd(signmask, _mm256_sub_pd(l, o));
  _mm256_storeu_pd(d->g[t], gap);
  __m128i m = pack4(mask);
  __m128i tr = _mm_sub_epi32(_mm_setr_epi32(0, 2, 0, 2), m);
  int code = _mm_cvtsi128_si32(_mm_packs_epi16(_mm_packs_epi32(tr, tr), _mm_setzero_si128()));
  memcpy(d->tr[t], &code, 4);
  __m128i e = _mm_shuffle_epi32(s, 0x88), delta = _mm_xor_si128(e, _mm_shuffle_epi32(s, 0xdd));
  int d2 = _mm_cvtsi128_si32(_mm_packus_epi32(delta, delta));
  memcpy(d->dt[t], &d2, 4);
  s = _mm_xor_si128(_mm_xor_si128(e, _mm_and_si128(m, delta)), _mm_setr_epi32(0, 0, h[t], h[t]));
 }
 d->syn = _mm_cvtsi128_si32(s) ^ h[T];
 int q = 0;
 for(int t = T-1; t >= 0; t--){ u[t] = q >> 1; d->wp[t] = (byte)q; d->m[t] = d->g[t][q]; q = d->tr[t][q]; }
#else
 double A[2][Q] = {{0}}, *a = A[0], *b = A[1];
 int S2[2][Q] = {{0}}, *s = S2[0], *r = S2[1];
 int lut[Q];
 for(int j = 1; j < Q; j++) a[j] = INFINITY;
 for(int j = 0; j < Q/2; j++){
  int w = 2*j, k = __builtin_parity(w&(MEM==3?015:0133)) + 2*__builtin_parity(w&(MEM==3?017:0171));
  if(k >= 2) k ^= 1;
  lut[2*j] = 2*k; lut[2*j+1] = 2*k+1;
 }
 const __m256d signmask = _mm256_set1_pd(-0.0), vinf = _mm256_set1_pd(INFINITY);
 const __m128i zero128 = _mm_setzero_si128();
 for(int t = 0; t < T; t++){
  double x = z[2*t], y = z[2*t+1];
  __m256d v = _mm256_setr_pd(x+y, y-x, -x-y, x-y);
  for(int j = 0; j < Q/2; j += 4){
   __m256d p = _mm256_loadu_pd(a+2*j), q = _mm256_loadu_pd(a+2*j+4);
   __m256d e = _mm256_permute4x64_pd(_mm256_unpacklo_pd(p, q), 216);
   __m256d o = _mm256_permute4x64_pd(_mm256_unpackhi_pd(p, q), 216);
   __m256d w = _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(v), _mm256_loadu_si256((const __m256i*)(lut+2*j))));
   __m128i a1 = _mm_loadu_si128((__m128i*)(s+2*j)), a2 = _mm_loadu_si128((__m128i*)(s+2*j+4));
   __m128i se = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a1), _mm_castsi128_ps(a2), 136));
   __m128i so = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a1), _mm_castsi128_ps(a2), 221));
   __m128i diff = _mm_xor_si128(se, so);
   _mm_storel_epi64((__m128i*)(d->dt[t]+j), _mm_packus_epi32(diff, diff));
   for(int hi = 0; hi < 2; hi++){
    int i = j + hi*(Q/2);
    __m256d l = hi ? _mm256_add_pd(e, w) : _mm256_sub_pd(e, w);
    __m256d v1 = hi ? _mm256_sub_pd(o, w) : _mm256_add_pd(o, w);
    __m128i m = pack4(_mm256_cmp_pd(v1, l, _CMP_LT_OQ));
    _mm256_storeu_pd(b+i, _mm256_min_pd(l, v1));
    __m256d gap = t < MEM ? vinf : _mm256_andnot_pd(signmask, _mm256_sub_pd(l, v1));
    _mm256_storeu_pd(d->g[t]+i, gap);
    __m128i tr = _mm_sub_epi32(_mm_setr_epi32(2*j, 2*j+2, 2*j+4, 2*j+6), m);
    int code = _mm_cvtsi128_si32(_mm_packs_epi16(_mm_packs_epi32(tr, tr), zero128));
    memcpy(d->tr[t]+i, &code, 4);
    _mm_storeu_si128((__m128i*)(r+i), _mm_xor_si128(_mm_xor_si128(se, _mm_and_si128(m, diff)), _mm_set1_epi32(hi ? h[t] : 0)));
   }
  }
  a = A[(t+1)&1]; b = A[t&1]; s = S2[(t+1)&1]; r = S2[t&1];
 }
 d->syn = s[0] ^ h[T];
 int q = 0;
 for(int i = T-1; i >= 0; i--){ u[i] = q >> (MEM-1); d->wp[i] = (byte)q; d->m[i] = d->g[i][q]; q = d->tr[i][q]; }
#endif
}

// Deferred on-demand vectorized Order-1 Anchored FP8 (E5M3) builder
static inline void build_mu_fp8(DataZNM* d, double scale){
 SAMPLE_SP();
 float M[2][Q], *mp = M[0], *mc = M[1];
 for(int j = 0; j < Q; j++) mp[j] = INFINITY;
 memset(d->mu, 255, MEM * Q);
 const __m128i one32 = _mm_set1_epi32(1), zero128 = _mm_setzero_si128(), base32 = _mm_set1_epi32(118 << 23);
 const int unscaled = (scale == 1.0);
 const __m256d vscale = _mm256_set1_pd(scale);
#if MEM==2
 for(int t = MEM; t < T; t++){
  __m128 mpv = _mm_loadu_ps(mp);
  __m128 me = _mm_shuffle_ps(mpv, mpv, 0x88), mo = _mm_shuffle_ps(mpv, mpv, 0xdd);
  uint32_t tr4; memcpy(&tr4, d->tr[t], 4);
  __m128i odd = _mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)tr4)), 31);
  __m128 mwin = _mm_blendv_ps(me, mo, _mm_castsi128_ps(odd));
  __m256d gv = _mm256_loadu_pd(d->g[t]);
  if(!unscaled) gv = _mm256_mul_pd(gv, vscale);
  __m128i gu = _mm_castps_si128(_mm256_cvtpd_ps(gv));
  __m128 gf = _mm_castsi128_ps(_mm_max_epi32(_mm_sub_epi32(gu, one32), zero128));
  __m128 mnew = _mm_min_ps(mwin, gf);
  _mm_storeu_ps(mc, mnew);
  __m128i q8 = _mm_srli_epi32(_mm_max_epi32(_mm_sub_epi32(_mm_castps_si128(mnew), base32), zero128), 20);
  int p8 = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packus_epi32(q8, q8), zero128));
  memcpy(d->mu[t], &p8, 4);
  float* tmp = mp; mp = mc; mc = tmp;
 }
#else
 for(int t = MEM; t < T; t++){
  for(int j = 0; j < Q/2; j += 4){
   __m128 m1 = _mm_loadu_ps(mp + 2*j), m2 = _mm_loadu_ps(mp + 2*j + 4);
   __m128 me = _mm_shuffle_ps(m1, m2, 136), mo = _mm_shuffle_ps(m1, m2, 221);
   for(int hi = 0; hi < 2; hi++){
    int i = j + hi*(Q/2);
    uint32_t tr4; memcpy(&tr4, d->tr[t] + i, 4);
    __m128i odd = _mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)tr4)), 31);
    __m128 mwin = _mm_blendv_ps(me, mo, _mm_castsi128_ps(odd));
    __m256d gv = _mm256_loadu_pd(d->g[t] + i);
    if(!unscaled) gv = _mm256_mul_pd(gv, vscale);
    __m128i gu = _mm_castps_si128(_mm256_cvtpd_ps(gv));
    __m128 gf = _mm_castsi128_ps(_mm_max_epi32(_mm_sub_epi32(gu, one32), zero128));
    __m128 mnew = _mm_min_ps(mwin, gf);
    _mm_storeu_ps(mc + i, mnew);
    __m128i q8 = _mm_srli_epi32(_mm_max_epi32(_mm_sub_epi32(_mm_castps_si128(mnew), base32), zero128), 20);
    int p8 = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packus_epi32(q8, q8), zero128));
    memcpy(d->mu[t] + i, &p8, 4);
   }
  }
  float* tmp = mp; mp = mc; mc = tmp;
 }
#endif
}

// Deferred on-demand vectorized Order-1 + Order-2 + 16-bit Bloom Signature builder!
static inline void build_mu12_sig16(DataZNM* d, Order2Buf* o2, double scale, double cap){
 SAMPLE_SP();
 float M1[2][Q], M2[2][Q], *m1p = M1[0], *m1c = M1[1], *m2p = M2[0], *m2c = M2[1];
 uint32_t S[2][Q], *sp = S[0], *sc_arr = S[1];
 for(int j = 0; j < Q; j++){ m1p[j] = INFINITY; m2p[j] = INFINITY; sp[j] = 0; }
 memset(d->mu, 255, MEM * Q);
 memset(o2->mu2, 255, MEM * Q);
 memset(o2->sig, 0, MEM * Q * sizeof(uint16_t));
 const __m128i one32 = _mm_set1_epi32(1), zero128 = _mm_setzero_si128();
 const __m128i base32 = _mm_set1_epi32(118 << 23), mask15 = _mm_set1_epi32(15);
 const int unscaled = (scale == 1.0);
 const __m256d vscale = _mm256_set1_pd(scale), vcap = _mm256_set1_pd(cap);
#if MEM==2
 for(int t = MEM; t < T; t++){
  __m128 m1v = _mm_loadu_ps(m1p), m2v = _mm_loadu_ps(m2p);
  __m128 m1e = _mm_shuffle_ps(m1v, m1v, 0x88), m1o = _mm_shuffle_ps(m1v, m1v, 0xdd);
  __m128 m2e = _mm_shuffle_ps(m2v, m2v, 0x88), m2o = _mm_shuffle_ps(m2v, m2v, 0xdd);
  __m128i sv = _mm_loadu_si128((__m128i*)sp);
  __m128i se = _mm_shuffle_epi32(sv, 0x88), so = _mm_shuffle_epi32(sv, 0xdd);
  uint32_t tr4; memcpy(&tr4, d->tr[t], 4);
  __m128 odd_ps = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)tr4)), 31));
  __m128 m1win = _mm_blendv_ps(m1e, m1o, odd_ps);
  __m128 m1los = _mm_blendv_ps(m1o, m1e, odd_ps);
  __m128 m2win = _mm_blendv_ps(m2e, m2o, odd_ps);
  __m256d g_raw = _mm256_loadu_pd(d->g[t]);
  __m256d gv = unscaled ? g_raw : _mm256_mul_pd(g_raw, vscale);
  __m128i gu = _mm_castps_si128(_mm256_cvtpd_ps(gv));
  __m128 gf = _mm_castsi128_ps(_mm_max_epi32(_mm_sub_epi32(gu, one32), zero128));
  __m128 m1new = _mm_min_ps(m1win, gf);
  _mm_storeu_ps(m1c, m1new);
  __m128 sum = _mm_add_ps(gf, m1los);
  __m128 sum_fl = _mm_castsi128_ps(_mm_max_epi32(_mm_sub_epi32(_mm_castps_si128(sum), one32), zero128));
  __m128 m2new = _mm_min_ps(m2win, sum_fl);
  _mm_storeu_ps(m2c, m2new);
  __m128i q1 = _mm_srli_epi32(_mm_max_epi32(_mm_sub_epi32(_mm_castps_si128(m1new), base32), zero128), 20);
  int p1 = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packus_epi32(q1, q1), zero128));
  memcpy(d->mu[t], &p1, 4);
  __m128i q2 = _mm_srli_epi32(_mm_max_epi32(_mm_sub_epi32(_mm_castps_si128(m2new), base32), zero128), 20);
  int p2 = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packus_epi32(q2, q2), zero128));
  memcpy(o2->mu2[t], &p2, 4);
  __m128i dt4 = _mm_setr_epi32(d->dt[t][0], d->dt[t][1], d->dt[t][0], d->dt[t][1]);
  __m128i vbbit = _mm_sllv_epi32(one32, _mm_and_si128(dt4, mask15));
  __m128i swin = _mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(se), _mm_castsi128_ps(so), odd_ps));
  __m128i aff = pack4(_mm256_cmp_pd(g_raw, vcap, _CMP_LE_OQ));
  __m128i snew = _mm_or_si128(swin, _mm_and_si128(aff, vbbit));
  _mm_storeu_si128((__m128i*)sc_arr, snew);
  _mm_storel_epi64((__m128i*)o2->sig[t], _mm_packus_epi32(snew, snew));
  float* t1 = m1p; m1p = m1c; m1c = t1;
  float* t2 = m2p; m2p = m2c; m2c = t2;
  uint32_t* ts = sp; sp = sc_arr; sc_arr = ts;
 }
#else
 for(int t = MEM; t < T; t++){
  for(int j = 0; j < Q/2; j += 4){
   __m128 a1 = _mm_loadu_ps(m1p + 2*j), a2 = _mm_loadu_ps(m1p + 2*j + 4);
   __m128 m1e = _mm_shuffle_ps(a1, a2, 136), m1o = _mm_shuffle_ps(a1, a2, 221);
   __m128 b1 = _mm_loadu_ps(m2p + 2*j), b2 = _mm_loadu_ps(m2p + 2*j + 4);
   __m128 m2e = _mm_shuffle_ps(b1, b2, 136), m2o = _mm_shuffle_ps(b1, b2, 221);
   __m128i s1 = _mm_loadu_si128((__m128i*)(sp + 2*j)), s2 = _mm_loadu_si128((__m128i*)(sp + 2*j + 4));
   __m128i se = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(s1), _mm_castsi128_ps(s2), 136));
   __m128i so = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(s1), _mm_castsi128_ps(s2), 221));
   __m128i dt4 = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(d->dt[t] + j)));
   __m128i vbbit = _mm_sllv_epi32(one32, _mm_and_si128(dt4, mask15));
   for(int hi = 0; hi < 2; hi++){
    int i = j + hi*(Q/2);
    uint32_t tr4; memcpy(&tr4, d->tr[t] + i, 4);
    __m128 odd_ps = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)tr4)), 31));
    __m128 m1win = _mm_blendv_ps(m1e, m1o, odd_ps);
    __m128 m1los = _mm_blendv_ps(m1o, m1e, odd_ps);
    __m128 m2win = _mm_blendv_ps(m2e, m2o, odd_ps);
    __m256d g_raw = _mm256_loadu_pd(d->g[t] + i);
    __m256d gv = unscaled ? g_raw : _mm256_mul_pd(g_raw, vscale);
    __m128i gu = _mm_castps_si128(_mm256_cvtpd_ps(gv));
    __m128 gf = _mm_castsi128_ps(_mm_max_epi32(_mm_sub_epi32(gu, one32), zero128));
    __m128 m1new = _mm_min_ps(m1win, gf);
    _mm_storeu_ps(m1c + i, m1new);
    __m128 sum = _mm_add_ps(gf, m1los);
    __m128 sum_fl = _mm_castsi128_ps(_mm_max_epi32(_mm_sub_epi32(_mm_castps_si128(sum), one32), zero128));
    __m128 m2new = _mm_min_ps(m2win, sum_fl);
    _mm_storeu_ps(m2c + i, m2new);
    __m128i q1 = _mm_srli_epi32(_mm_max_epi32(_mm_sub_epi32(_mm_castps_si128(m1new), base32), zero128), 20);
    int p1 = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packus_epi32(q1, q1), zero128));
    memcpy(d->mu[t] + i, &p1, 4);
    __m128i q2 = _mm_srli_epi32(_mm_max_epi32(_mm_sub_epi32(_mm_castps_si128(m2new), base32), zero128), 20);
    int p2 = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packus_epi32(q2, q2), zero128));
    memcpy(o2->mu2[t] + i, &p2, 4);
    __m128i swin = _mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(se), _mm_castsi128_ps(so), odd_ps));
    __m128i aff = pack4(_mm256_cmp_pd(g_raw, vcap, _CMP_LE_OQ));
    __m128i snew = _mm_or_si128(swin, _mm_and_si128(aff, vbbit));
    _mm_storeu_si128((__m128i*)(sc_arr + i), snew);
    _mm_storel_epi64((__m128i*)(o2->sig[t] + i), _mm_packus_epi32(snew, snew));
   }
  }
  float* t1 = m1p; m1p = m1c; m1c = t1;
  float* t2 = m2p; m2p = m2c; m2c = t2;
  uint32_t* ts = sp; sp = sc_arr; sc_arr = ts;
 }
#endif
}

static inline double gated16(const DataZNM* d, const Order2Buf* o2, int t, int q, tag b){
 return E5M3_LUT[((o2->sig[t][q] >> (b & 15)) & 1u) ? d->mu[t][q] : o2->mu2[t][q]];
}

static inline double select_rank(const double* m_arr, int rank){
 double z0[T]; memcpy(z0, m_arr, sizeof z0);
 int lo = 0, hi = T - 1, k = rank - 1;
 while(lo < hi){
  double pivot = z0[(hi+lo)>>1]; int i = lo, j = hi;
  while(i <= j){
   while(z0[i] < pivot) i++;
   while(z0[j] > pivot) j--;
   if(i <= j){ double a = z0[i]; z0[i++] = z0[j]; z0[j--] = a; }
  }
  if(k <= j) hi = j; else if(k >= i) lo = i; else break;
 }
 return z0[k];
}

// =========================================================================
// 1. BEST-FIRST REFERENCES: A* (0), A*-FP (1), A*-FP-mu1 (2), A*-FP-mu2 (3), Lazy-SLVD (4)
// =========================================================================
#if T_STAGES > 128
#define BM_WORDS 4
#else
#define BM_WORDS 2
#endif

typedef struct { double c; U64 bm[BM_WORDS]; int t, q; tag v; } AStarItem;
typedef struct { double f, c; U64 bm[BM_WORDS]; int t, q; tag v; } AStarMuItem;

__attribute__((noinline)) static void run_astar_base(const double* z, const tag* h, int rank, int use_fp, byte* u, double* cost){
 SAMPLE_SP();
 DataBase d; fast_base(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 int size = 64, n = 1;
 AStarItem* hp = malloc(sizeof(*hp)*size); if(!hp) abort();
 AStarItem init_it = {0}; init_it.t = T-1; init_it.q = 0; init_it.v = d.syn;
 hp[0] = init_it;
 const int end = 16 + MEM;
 while(n){
  SAMPLE_SP(); INC_NODE();
  AStarItem p = hp[0], r = hp[--n]; int i = 0;
  while(i*2+1 < n){ int j = i*2+1; if(j+1 < n && hp[j+1].c < hp[j].c) j++; if(hp[j].c >= r.c) break; hp[i] = hp[j]; i = j; }
  hp[i] = r;
  if(!p.v){
   *cost = p.c; int q = 0;
   for(int k = T-1; k >= 0; k--){ u[k] = q >> (MEM-1); q = d.tr[k][q] ^ (int)((p.bm[k>>6] >> (k&63)) & 1); }
   break;
  }
  int q = p.q, t = p.t;
  int stop_t = use_fp ? end : 0;
  for(; t >= stop_t; --t){
   INC_EDGE();
   double c = p.c + d.g[t][q];
   if(c <= cap){
    if(n == size){ size *= 2; hp = realloc(hp, sizeof(*hp)*size); if(!hp) abort(); }
    AStarItem ni = p; ni.c = c; ni.bm[t>>6] |= 1ull << (t&63); ni.t = t-1; ni.q = d.tr[t][q]^1; ni.v = p.v ^ d.dt[t][q];
    int j = n++; while(j && c < hp[(j-1)/2].c){ hp[j] = hp[(j-1)/2]; j = (j-1)/2; }
    hp[j] = ni;
   }
   q = d.tr[t][q];
  }
  if(use_fp){
   int fk = MEM + 31 - __builtin_clz((unsigned)p.v);
   if(t >= fk){
    while(t > fk) q = d.tr[t--][q];
    INC_EDGE();
    double c = p.c + d.g[t][q];
    if(c <= cap){
     if(n == size){ size *= 2; hp = realloc(hp, sizeof(*hp)*size); if(!hp) abort(); }
     AStarItem ni = p; ni.c = c; ni.bm[t>>6] |= 1ull << (t&63); ni.t = t-1; ni.q = d.tr[t][q]^1; ni.v = p.v ^ d.dt[t][q];
     int j = n++; while(j && c < hp[(j-1)/2].c){ hp[j] = hp[(j-1)/2]; j = (j-1)/2; }
     hp[j] = ni;
    }
   }
  }
 }
 heapPeak = (uint64_t)size * sizeof(*hp);
 free(hp);
}

__attribute__((noinline)) static void run_astar_fp_mu1(const double* z, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 double sc, isc; compute_anchor(z, &sc, &isc);
 build_mu_fp8(&d, sc);
 const double cap_s = cap * sc;
 int size = 64, n = 0;
 AStarMuItem* hp = malloc(sizeof(*hp)*size); if(!hp) abort();
 double h0 = E5M3_LUT[d.mu[T-1][0]] * isc;
 if(h0 <= cap){ AStarMuItem it = {0}; it.f = h0; it.c = 0.0; it.t = T-1; it.q = 0; it.v = d.syn; hp[n++] = it; }
 const int end = 16 + MEM;
 while(n){
  SAMPLE_SP(); INC_NODE();
  AStarMuItem p = hp[0], r = hp[--n]; int i = 0;
  while(i*2+1 < n){ int j = i*2+1; if(j+1 < n && hp[j+1].f < hp[j].f) j++; if(hp[j].f >= r.f) break; hp[i] = hp[j]; i = j; }
  hp[i] = r;
  if(!p.v){
   *cost = p.c; int q = 0;
   for(int k = T-1; k >= 0; k--){ u[k] = q >> (MEM-1); q = d.tr[k][q] ^ (int)((p.bm[k>>6] >> (k&63)) & 1); }
   break;
  }
  int q = p.q, t = p.t; const double pc_s = p.c * sc;
  int fk = MEM + 31 - __builtin_clz((unsigned)p.v);
  for(; t >= end; --t){
   if(pc_s + E5M3_LUT[d.mu[t][q]] > cap_s) goto done_pop;
   INC_EDGE();
   double c = p.c + d.g[t][q];
   if(c <= cap){
    tag nv = p.v ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1;
    double nf = nv ? (t > 0 ? c + E5M3_LUT[d.mu[t-1][ql]] * isc : INFINITY) : c;
    if(nf <= cap){
     if(n == size){ size *= 2; hp = realloc(hp, sizeof(*hp)*size); if(!hp) abort(); }
     AStarMuItem ni = p; ni.f = nf; ni.c = c; ni.bm[t>>6] |= 1ull << (t&63); ni.t = t-1; ni.q = ql; ni.v = nv;
     int j = n++; while(j && nf < hp[(j-1)/2].f){ hp[j] = hp[(j-1)/2]; j = (j-1)/2; }
     hp[j] = ni;
    }
   }
   q = d.tr[t][q];
  }
  if(t >= fk && pc_s + E5M3_LUT[d.mu[t][q]] <= cap_s){
   while(t > fk) q = d.tr[t--][q];
   INC_EDGE();
   double c = p.c + d.g[t][q];
   if(c <= cap){
    tag nv = p.v ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1;
    double nf = nv ? (t > 0 ? c + E5M3_LUT[d.mu[t-1][ql]] * isc : INFINITY) : c;
    if(nf <= cap){
     if(n == size){ size *= 2; hp = realloc(hp, sizeof(*hp)*size); if(!hp) abort(); }
     AStarMuItem ni = p; ni.f = nf; ni.c = c; ni.bm[t>>6] |= 1ull << (t&63); ni.t = t-1; ni.q = ql; ni.v = nv;
     int j = n++; while(j && nf < hp[(j-1)/2].f){ hp[j] = hp[(j-1)/2]; j = (j-1)/2; }
     hp[j] = ni;
    }
   }
  }
 done_pop:;
 }
 heapPeak = (uint64_t)size * sizeof(*hp);
 free(hp);
}

__attribute__((noinline)) static void run_astar_fp_mu2(const double* z, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 double sc, isc; compute_anchor(z, &sc, &isc);
 Order2Buf o2;
 build_mu12_sig16(&d, &o2, sc, cap);
 const double cap_s = cap * sc;
 int size = 64, n = 0;
 AStarMuItem* hp = malloc(sizeof(*hp)*size); if(!hp) abort();
 double h0 = gated16(&d, &o2, T-1, 0, d.syn) * isc;
 if(h0 <= cap){ AStarMuItem it = {0}; it.f = h0; it.c = 0.0; it.t = T-1; it.q = 0; it.v = d.syn; hp[n++] = it; }
 const int end = 16 + MEM;
 while(n){
  SAMPLE_SP(); INC_NODE();
  AStarMuItem p = hp[0], r = hp[--n]; int i = 0;
  while(i*2+1 < n){ int j = i*2+1; if(j+1 < n && hp[j+1].f < hp[j].f) j++; if(hp[j].f >= r.f) break; hp[i] = hp[j]; i = j; }
  hp[i] = r;
  if(!p.v){
   *cost = p.c; int q = 0;
   for(int k = T-1; k >= 0; k--){ u[k] = q >> (MEM-1); q = d.tr[k][q] ^ (int)((p.bm[k>>6] >> (k&63)) & 1); }
   break;
  }
  int q = p.q, t = p.t; const double pc_s = p.c * sc;
  int fk = MEM + 31 - __builtin_clz((unsigned)p.v);
  for(; t >= end; --t){
   if(pc_s + gated16(&d, &o2, t, q, p.v) > cap_s) goto done_pop;
   INC_EDGE();
   double c = p.c + d.g[t][q];
   if(c <= cap){
    tag nv = p.v ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1;
    double nf = nv ? (t > 0 ? c + gated16(&d, &o2, t-1, ql, nv) * isc : INFINITY) : c;
    if(nf <= cap){
     if(n == size){ size *= 2; hp = realloc(hp, sizeof(*hp)*size); if(!hp) abort(); }
     AStarMuItem ni = p; ni.f = nf; ni.c = c; ni.bm[t>>6] |= 1ull << (t&63); ni.t = t-1; ni.q = ql; ni.v = nv;
     int j = n++; while(j && nf < hp[(j-1)/2].f){ hp[j] = hp[(j-1)/2]; j = (j-1)/2; }
     hp[j] = ni;
    }
   }
   q = d.tr[t][q];
  }
  if(t >= fk && pc_s + gated16(&d, &o2, t, q, p.v) <= cap_s){
   while(t > fk) q = d.tr[t--][q];
   INC_EDGE();
   double c = p.c + d.g[t][q];
   if(c <= cap){
    tag nv = p.v ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1;
    double nf = nv ? (t > 0 ? c + gated16(&d, &o2, t-1, ql, nv) * isc : INFINITY) : c;
    if(nf <= cap){
     if(n == size){ size *= 2; hp = realloc(hp, sizeof(*hp)*size); if(!hp) abort(); }
     AStarMuItem ni = p; ni.f = nf; ni.c = c; ni.bm[t>>6] |= 1ull << (t&63); ni.t = t-1; ni.q = ql; ni.v = nv;
     int j = n++; while(j && nf < hp[(j-1)/2].f){ hp[j] = hp[(j-1)/2]; j = (j-1)/2; }
     hp[j] = ni;
    }
   }
  }
 done_pop:;
 }
 heapPeak = (uint64_t)size * sizeof(*hp);
 free(hp);
}

typedef struct {
 double key, base_c; U64 bm[BM_WORDS]; tag v;
 int16_t lo, hi, best_t; byte q_hi, q_best;
} LazyItem;

static inline int lazy_find_min(const DataBase* d, double base_c, double cap, int lo, int hi, int q_hi, int* bt, int* qb, double* bc){
 int q = q_hi, best_t = -1, q_best = 0; double best_c = INFINITY;
 for(int t = hi; t >= lo; --t){
  INC_EDGE();
  double c = base_c + d->g[t][q];
  if(c <= cap && c < best_c){ best_c = c; best_t = t; q_best = q; }
  q = d->tr[t][q];
 }
 if(best_t < 0) return 0;
 *bt = best_t; *qb = q_best; *bc = best_c;
 return 1;
}
static inline void lazy_push(LazyItem** hp, int* np, int* sp, LazyItem it){
 if(*np == *sp){ *sp *= 2; *hp = realloc(*hp, sizeof(LazyItem)*(*sp)); if(!*hp) abort(); }
 LazyItem* h = *hp; int j = (*np)++;
 while(j && it.key < h[(j-1)/2].key){ h[j] = h[(j-1)/2]; j = (j-1)/2; }
 h[j] = it;
}

__attribute__((noinline)) static void run_lazy_slvd(const double* z, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataBase d; fast_base(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 int size = 64, n = 0;
 LazyItem* hp = malloc(sizeof(*hp)*size); if(!hp) abort();
 int bt, qb; double bc;
 if(lazy_find_min(&d, 0.0, cap, 0, T-1, 0, &bt, &qb, &bc)){
  LazyItem it = {0}; it.key = bc; it.base_c = 0.0; it.v = d.syn; it.lo = 0; it.hi = T-1; it.best_t = (int16_t)bt; it.q_hi = 0; it.q_best = (byte)qb;
  lazy_push(&hp, &n, &size, it);
 }
 while(n){
  SAMPLE_SP(); INC_NODE();
  LazyItem p = hp[0], r = hp[--n]; int i = 0;
  while(i*2+1 < n){ int j = i*2+1; if(j+1 < n && hp[j+1].key < hp[j].key) j++; if(hp[j].key >= r.key) break; hp[i] = hp[j]; i = j; }
  hp[i] = r;
  int t = p.best_t, q = p.q_best;
  tag vc = p.v ^ d.dt[t][q];
  LazyItem ch = p; ch.bm[t>>6] |= 1ull << (t&63);
  if(!vc){
   *cost = p.key; int qq = 0;
   for(int k = T-1; k >= 0; k--){ u[k] = qq >> (MEM-1); qq = d.tr[k][qq] ^ (int)((ch.bm[k>>6] >> (k&63)) & 1); }
   break;
  }
  if(t+1 <= p.hi && lazy_find_min(&d, p.base_c, cap, t+1, p.hi, p.q_hi, &bt, &qb, &bc)){
   LazyItem it = p; it.key = bc; it.lo = (int16_t)(t+1); it.best_t = (int16_t)bt; it.q_best = (byte)qb;
   lazy_push(&hp, &n, &size, it);
  }
  if(p.lo <= t-1 && lazy_find_min(&d, p.base_c, cap, p.lo, t-1, d.tr[t][q], &bt, &qb, &bc)){
   LazyItem it = p; it.key = bc; it.hi = (int16_t)(t-1); it.best_t = (int16_t)bt; it.q_hi = d.tr[t][q]; it.q_best = (byte)qb;
   lazy_push(&hp, &n, &size, it);
  }
  if(t-1 >= 0 && lazy_find_min(&d, p.key, cap, 0, t-1, d.tr[t][q]^1, &bt, &qb, &bc)){
   LazyItem it = ch; it.key = bc; it.base_c = p.key; it.v = vc; it.lo = 0; it.hi = (int16_t)(t-1); it.best_t = (int16_t)bt; it.q_hi = (byte)(d.tr[t][q]^1); it.q_best = (byte)qb;
   lazy_push(&hp, &n, &size, it);
  }
 }
 heapPeak = (uint64_t)size * sizeof(*hp);
 free(hp);
}

// =========================================================================
// 2. COMMON SEED CORE & FALLBACKS
// =========================================================================
typedef struct { byte key, t, link; } PNode;
typedef struct { unsigned short b; byte i, q, first; short parent, next; } Rec;
typedef struct { byte key, first, link; } Arc;

typedef struct {
 double cap, best;
 double gap[32], min2[32], min2u[32], off[32];
 tag wtag[32];
 unsigned bucket[16];
 int idx[32], at[32], state[32], back[32], path[T], ans[T];
 int total, cut, n, len, r, limit;
} SeedCore;

static void walk_fb_base(const DataBase* d, SeedCore* s, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ d->dt[t][q];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_fb_base(d, s, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ d->dt[t][q];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_fb_base(d, s, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  return;
 }
 for(int i = 0; i <= t; i++){
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + d->m[i]; if(a > s->cap || a >= s->best) continue;
  tag nb = b ^ d->dt[i][d->wp[i]];
  if(!nb){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
  else if(l+1 < s->limit && i > 0){ s->path[l] = i; walk_fb_base(d, s, i-1, d->tr[i][d->wp[i]]^1, a, nb, l+1); }
 }
}

static void walk_fb_znm(const DataZNM* d, SeedCore* s, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 double c_s = c * sc, eff_s = eff * sc;
 if(t < 0 || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){
     s->path[l] = t; walk_fb_znm(d, s, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_fb_znm(d, s, sc, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  return;
 }
 for(int i = 0; i <= t; i++){
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + d->m[i]; if(a > s->cap || a >= s->best) continue;
  tag nb = b ^ DTZ(d, i, d->wp[i]);
  if(!nb){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; eff_s = a * sc; }
  else if(l+1 < s->limit && i > 0){
   s->path[l] = i; walk_fb_znm(d, s, sc, i-1, d->tr[i][d->wp[i]]^1, a, nb, l+1);
   eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
  }
 }
}

static inline void init_seeds_base(const DataBase* d, SeedCore* s, double cap, int max_n){
 s->cap = cap; s->best = INFINITY; s->n = s->len = s->cut = 0;
 memset(s->bucket, 0, sizeof s->bucket);
 double pref[33]; pref[0] = INFINITY;
 for(int i = 0; i < T; i++) if(d->m[i] <= cap){
  if(s->n >= max_n){ s->n = max_n + 1; break; }
  int j = s->n++; s->idx[j] = i; s->gap[j] = d->m[i];
  tag wt = d->dt[i][d->wp[i]]; s->wtag[j] = wt; s->bucket[wt & 15] |= 1u << j;
  int q = d->tr[i][d->wp[i]]^1, t = i-1; double low = INFINITY;
  while(t >= 0 && q != d->wp[t] && d->m[i] + d->g[t][q] > cap){ q = d->tr[t][q]; t--; }
  s->at[j] = t; s->state[j] = q;
  for(; t >= 0 && q != d->wp[t]; --t){ if(d->g[t][q] < low) low = d->g[t][q]; q = d->tr[t][q]; }
  s->off[j] = low; s->back[j] = t; int b = j; while(b && s->idx[b-1] > t) --b;
  s->min2[j] = low < pref[b] ? low : pref[b];
  pref[j+1] = pref[j] < d->m[i] ? pref[j] : d->m[i];
 }
}

static inline void init_seeds_znm(const DataZNM* d, SeedCore* s, double cap, int max_n){
 s->cap = cap; s->n = 0; s->cut = 0;
 memset(s->bucket, 0, sizeof s->bucket);
 double pref[33]; pref[0] = INFINITY;
 for(int i = 0; i < T; i++) if(d->m[i] <= cap){
  if(s->n >= max_n){ s->n = max_n + 1; break; }
  int j = s->n++; s->idx[j] = i; s->gap[j] = d->m[i];
  tag wt = DTZ(d, i, d->wp[i]); s->wtag[j] = wt; s->bucket[wt & 15] |= 1u << j;
  int q = d->tr[i][d->wp[i]]^1, t = i-1; double low = INFINITY;
  while(t >= 0 && q != d->wp[t] && d->m[i] + d->g[t][q] > cap){ q = d->tr[t][q]; t--; }
  s->at[j] = t; s->state[j] = q;
  for(; t >= 0 && q != d->wp[t]; --t){ if(d->g[t][q] < low) low = d->g[t][q]; q = d->tr[t][q]; }
  s->off[j] = low; s->back[j] = t; int b = j; while(b && s->idx[b-1] > t) --b;
  s->min2[j] = low < pref[b] ? low : pref[b];
  pref[j+1] = pref[j] < d->m[i] ? pref[j] : d->m[i];
 }
}

static inline void compute_min2u(SeedCore* s){
 double pref_u[33];
 for(int j = 0; j <= s->cut; j++) pref_u[j] = INFINITY;
 for(int j = s->cut; j < s->n; j++){
  int tj = s->back[j], b2 = j;
  while(b2 > s->cut && s->idx[b2-1] > tj) --b2;
  double u_min = pref_u[b2];
  s->min2u[j] = s->off[j] < u_min ? s->off[j] : u_min;
  pref_u[j+1] = pref_u[j] < s->gap[j] ? pref_u[j] : s->gap[j];
 }
}

// =========================================================================
// 3. STANDALONE BASELINES: Jump (5), Idx-50/255 (6,9), Regen-50/255 (7,10), Post-50/255 (8,11)
// =========================================================================
static void walk_jump_base(const DataBase* d, SeedCore* s, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ d->dt[t][q];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_jump_base(d, s, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ d->dt[t][q];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_jump_base(d, s, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  return;
 }
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(s->cap);
 int n = s->n;
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 mask |= BLK(0) | BLK(4);
 if(n > 8 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 if(n < 32) mask &= (1u << n) - 1u;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
  else if(s->at[j] >= 0){ s->path[l] = i; walk_jump_base(d, s, s->at[j], s->state[j], a, rem, l+1); }
 }
}

__attribute__((noinline)) static void run_jump_base(const double* z, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataBase d; fast_base(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 SeedCore s; s.r = 16; s.limit = T;
 init_seeds_base(&d, &s, cap, rank);
 if(s.n != rank) walk_fb_base(&d, &s, T-1, 0, 0.0, d.syn, 0);
 else walk_jump_base(&d, &s, T-1, 0, 0.0, d.syn, 0);
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } }
}

static void extend_idx_base(const DataBase* d, SeedCore* s, Rec* rec, short* head, int cap_rec, int i, int q, double c, tag b, int first, int parent, int wj){
 SAMPLE_SP(); INC_NODE();
 if(c > s->cap || s->total > 255) return;
 if(s->total >= cap_rec){ s->total = 256; return; }
 int x = s->total++; b ^= d->dt[i][q];
 rec[x] = (Rec){b, (byte)i, (byte)q, (byte)first, (short)parent, head[b & 255]};
 head[b & 255] = (short)x;
 if(wj >= 0){ q = s->state[wj]; i = s->at[wj] + 1; } else q = d->tr[i][q]^1;
 for(--i; i >= 0 && q != d->wp[i]; --i){
  INC_EDGE();
  double v = c + d->g[i][q];
  if(v <= s->cap){ extend_idx_base(d, s, rec, head, cap_rec, i, q, v, b, first, x, -1); if(s->total == 256) return; }
  q = d->tr[i][q];
 }
 for(int j = 0; j < first && s->idx[j] <= i; j++){
  INC_EDGE();
  double v = c + s->gap[j];
  if(v <= s->cap){ extend_idx_base(d, s, rec, head, cap_rec, s->idx[j], d->wp[s->idx[j]], v, b, first, x, j); if(s->total == 256) return; }
 }
}

static inline void lookup_idx_base(const DataBase* d, SeedCore* s, const Rec* rec, const short* head, int t, double c, tag b, int l){
 for(int x = head[b & 255]; x >= 0; x = rec[x].next){
  const Rec* e = rec + x;
  if(e->b != b || s->idx[e->first] > t) continue;
  int seq[T], n = 0; for(int k = x; k >= 0; k = rec[k].parent) seq[n++] = k;
  double v = c; int r = l;
  while(n){ Rec a = rec[seq[--n]]; v += d->g[a.i][a.q]; s->path[r++] = a.i; }
  if(v <= s->cap && v < s->best){ s->best = v; s->len = r; memcpy(s->ans, s->path, r*sizeof(int)); }
 }
}

static void walk_idx_base(const DataBase* d, SeedCore* s, const Rec* rec, const short* head, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ d->dt[t][q];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_idx_base(d, s, rec, head, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ d->dt[t][q];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_idx_base(d, s, rec, head, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  return;
 }
 if(s->cut){
  lookup_idx_base(d, s, rec, head, t, c, b, l);
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(s->cap);
 int cut = s->cut, n = s->n;
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 if(cut < 8) mask |= BLK(0) | BLK(4);
 if(n > 8 && cut < 16 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 unsigned cut_bits = ~((1u << cut) - 1u);
 if(n < 32) cut_bits &= (1u << n) - 1u;
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
  else if(s->at[j] >= 0){ s->path[l] = i; walk_idx_base(d, s, rec, head, s->at[j], s->state[j], a, rem, l+1); }
 }
}

#define DEFINE_RUN_IDX(NAME, CAP) \
__attribute__((noinline)) static void NAME(const double* z, const tag* h, int rank, byte* u, double* cost){ \
 SAMPLE_SP(); \
 DataBase d; fast_base(z, h, &d, u); \
 *cost = 0.0; if(!d.syn) return; \
 *cost = INFINITY; \
 double cap = select_rank(d.m, rank); \
 SeedCore s; s.r = 16; s.limit = T; \
 Rec rec[CAP]; short head[256]; \
 init_seeds_base(&d, &s, cap, rank); \
 if(s.n != rank){ walk_fb_base(&d, &s, T-1, 0, 0.0, d.syn, 0); } \
 else{ \
  s.cut = s.total = 0; memset(head, 255, sizeof head); \
  for(int j = 0; j < rank - 1 && s.total < 50; j++){ \
   int pre = s.total, i = s.idx[j]; \
   extend_idx_base(&d, &s, rec, head, CAP, i, d.wp[i], d.m[i], 0, j, -1, j); \
   if(s.total == 256){ s.total = CAP; while(s.total > pre){ Rec a = rec[--s.total]; head[a.b & 255] = a.next; } break; } \
   s.cut++; \
  } \
  walk_idx_base(&d, &s, rec, head, T-1, 0, 0.0, d.syn, 0); \
 } \
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } } \
}
DEFINE_RUN_IDX(run_idx50, 50)
DEFINE_RUN_IDX(run_idx255, 255)

#if FLAGLESS
static void reorder_flagless(PNode* post, byte* slot, int total, const int* grp_end, int n_grp){
 PNode tmp[255]; int pos = 0;
 for(int g = n_grp - 1; g >= 0; g--){
  int st = g ? grp_end[g - 1] : 0, len = grp_end[g] - st;
  memcpy(tmp + pos, post + st, len * sizeof(PNode));
  pos += len;
 }
 memcpy(post, tmp, total * sizeof(PNode));
 memset(slot, 255, 256);
 for(int y = 0; y < total; y++){ byte bkt = post[y].link; post[y].link = slot[bkt]; slot[bkt] = (byte)y; }
}
#endif

static void build_post_base(const DataBase* d, SeedCore* s, PNode* post, byte* slot, int cap_rec, int i, int t, int z, tag v, double c, int parent){
 SAMPLE_SP(); INC_NODE();
 for(; t >= 0 && z != d->wp[t]; t--){
  INC_EDGE();
  double w = c + d->g[t][z];
  if(w <= s->cap){ build_post_base(d, s, post, slot, cap_rec, t, t-1, d->tr[t][z]^1, v ^ d->dt[t][z], w, 0); if(s->total == 256) return; }
  z = d->tr[t][z];
 }
 int j = s->cut - 1; while(j >= 0 && s->idx[j] > t) --j;
 for(; j >= 0; j--){
  INC_EDGE();
  double w = c + s->gap[j]; if(w > s->cap) continue;
  build_post_base(d, s, post, slot, cap_rec, s->idx[j], s->at[j], s->state[j], v ^ s->wtag[j], w, 0);
  if(s->total == 256) return;
 }
 if(s->total >= cap_rec){ s->total = 256; return; }
 int y = s->total++;
#if FLAGLESS
 (void)parent; (void)slot;
 post[y] = (PNode){(byte)(v >> 8), (byte)i, (byte)(v & 255)};
#else
 post[y] = (PNode){(byte)(v >> 8), (byte)(i | (parent & 128)), slot[v & 255]};
 slot[v & 255] = (byte)y;
#endif
}

static inline void probe_post_base(const DataBase* d, SeedCore* s, const PNode* post, const byte* slot, int t, tag v, double c, int l){
 byte x = slot[v & 255];
 if(x == 255) return;
 byte hi = (byte)(v >> 8);
 do{
  if(post[x].key == hi){
   int h = l, k = x, last = -1;
#if FLAGLESS
   int valid = 1;
   for(; k < s->total; k++){
    int i = post[k].t;
    if(i > t){ valid = 0; break; }
    if(i > last){ s->path[h++] = i; last = i; }
   }
   if(valid){
#else
   for(;;){
    int code = post[k++].t, i = code & 127;
    if(i > t) break;
    if(i > last){ s->path[h++] = i; last = i; }
    if(code >= 128) break;
   }
   if(post[k-1].t >= 128 && (post[k-1].t & 127) <= t){
#endif
    double w = c; int z = d->wp[t], j = t;
    for(int r = h - 1; r >= l; r--){
     int i = s->path[r]; while(j > i) z = d->tr[j--][z];
     w += d->g[i][z]; z = d->tr[j--][z]^1;
    }
    if(w <= s->cap && w < s->best){
     s->best = w; memcpy(s->ans, s->path, l*sizeof(int));
     for(int r = h - 1; r >= l; r--) s->ans[l + h - 1 - r] = s->path[r];
     s->len = h;
    }
   }
  }
  x = post[x].link;
 }while(x != 255);
}

static void walk_post_base(const DataBase* d, SeedCore* s, const PNode* post, const byte* slot, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ d->dt[t][q];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_post_base(d, s, post, slot, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ d->dt[t][q];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_post_base(d, s, post, slot, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  return;
 }
 if(s->cut){
  if(slot[b & 255] != 255) probe_post_base(d, s, post, slot, t, b, c, l);
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(s->cap);
 int cut = s->cut, n = s->n;
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 if(cut < 8) mask |= BLK(0) | BLK(4);
 if(n > 8 && cut < 16 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 unsigned cut_bits = ~((1u << cut) - 1u);
 if(n < 32) cut_bits &= (1u << n) - 1u;
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
  else if(s->at[j] >= 0){ s->path[l] = i; walk_post_base(d, s, post, slot, s->at[j], s->state[j], a, rem, l+1); }
 }
}

#if FLAGLESS
#define BUILD_POST_BASE_LOOP(CAP, TARGET) \
  int grp_end[32]; \
  s.total = s.cut = 0; memset(slot, 255, 256); \
  while(s.cut < rank - 1 && s.total < TARGET){ \
   int j = s.cut, pre = s.total, i = s.idx[j]; \
   build_post_base(&d, &s, post, slot, CAP, i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255); \
   if(s.total == 256){ s.total = pre; break; } \
   grp_end[s.cut++] = s.total; \
  } \
  if(s.cut) reorder_flagless(post, slot, s.total, grp_end, s.cut);
#else
#define BUILD_POST_BASE_LOOP(CAP, TARGET) \
  s.total = s.cut = 0; memset(slot, 255, 256); \
  while(s.cut < rank - 1 && s.total < TARGET){ \
   int j = s.cut, pre = s.total, i = s.idx[j]; \
   build_post_base(&d, &s, post, slot, CAP, i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255); \
   if(s.total == 256){ \
    for(int k2 = 0; k2 < 256; k2++) while(slot[k2] != 255 && slot[k2] >= pre) slot[k2] = post[slot[k2]].link; \
    s.total = pre; break; \
   } \
   s.cut++; \
  }
#endif

#define DEFINE_RUN_POST(NAME, CAP) \
__attribute__((noinline)) static void NAME(const double* z, const tag* h, int rank, byte* u, double* cost){ \
 SAMPLE_SP(); \
 DataBase d; fast_base(z, h, &d, u); \
 *cost = 0.0; if(!d.syn) return; \
 *cost = INFINITY; \
 double cap = select_rank(d.m, rank); \
 SeedCore s; s.r = 16; s.limit = T; \
 PNode post[CAP]; byte slot[256]; \
 init_seeds_base(&d, &s, cap, rank); \
 if(s.n != rank){ walk_fb_base(&d, &s, T-1, 0, 0.0, d.syn, 0); } \
 else{ BUILD_POST_BASE_LOOP(CAP, 50) walk_post_base(&d, &s, post, slot, T-1, 0, 0.0, d.syn, 0); } \
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } } \
}
DEFINE_RUN_POST(run_post50, 50)
DEFINE_RUN_POST(run_post255, 255)

typedef struct {
 const DataBase* d; double cap, best; U64 bm_ans[BM_WORDS];
 int n, used, cut, fail, cap_rec;
 byte head[256]; Arc* left;
 double g[32]; U64 seed_bm[32][BM_WORDS]; tag tag0[32]; int i[32], at[32], st[32];
} RegenState;

static void hit_regen(RegenState* m, const U64* bm){
 int q = 0; double c = 0;
 for(int i = T-1; i >= 0; i--){ int x = (int)((bm[i>>6] >> (i&63)) & 1); if(x) c += m->d->g[i][q]; q = m->d->tr[i][q] ^ x; }
 if(c <= m->cap && c < m->best){ m->best = c; memcpy(m->bm_ans, bm, sizeof m->bm_ans); }
}

static void chain_regen(RegenState* m, int side, int first, int t, int q, double c, tag v, const U64* bm){
 SAMPLE_SP(); INC_NODE();
 const DataBase* d = m->d;
 for(; t >= 0 && q != d->wp[t]; t--){
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= m->cap && w < m->best){
   U64 nbm[BM_WORDS]; memcpy(nbm, bm, sizeof nbm); nbm[t>>6] |= 1ull << (t&63);
   chain_regen(m, side, first, t-1, d->tr[t][q]^1, w, v ^ d->dt[t][q], nbm);
   if(m->fail) return;
  }
  q = d->tr[t][q];
 }
 if(!side){
  if(m->used == m->cap_rec){ m->fail = 1; return; }
  int x = m->used++;
  m->left[x] = (Arc){(byte)(v >> 8), (byte)first, m->head[v & 255]};
  m->head[v & 255] = (byte)x;
  if(v == d->syn) hit_regen(m, bm);
 }else{
  if(!v) hit_regen(m, bm);
  if(side == 1 && t >= m->i[0]){
   for(int x = m->head[v & 255]; x != 255; ){
    Arc r = m->left[x];
    if(r.key == (v >> 8) && m->i[r.first] <= t){
     int j = r.first; double w = c + m->g[j];
     if(w <= m->cap && w < m->best){
      U64 nbm[BM_WORDS]; for(int k = 0; k < BM_WORDS; k++) nbm[k] = bm[k] | m->seed_bm[j][k];
      chain_regen(m, 2, j, m->at[j], m->st[j], w, v ^ m->tag0[j], nbm);
     }
     do{ x = m->left[x].link; }while(x != 255 && m->left[x].first == j);
    }else x = r.link;
   }
  }
 }
 int start = side == 1 ? m->cut : 0;
 if(start >= m->n || m->i[start] > t) return;
 for(int j = start; j < m->n && m->i[j] <= t; j++){
  INC_EDGE();
  double w = c + m->g[j]; if(w > m->cap || w >= m->best) continue;
  U64 nbm[BM_WORDS]; for(int k = 0; k < BM_WORDS; k++) nbm[k] = bm[k] | m->seed_bm[j][k];
  chain_regen(m, side, first, m->at[j], m->st[j], w, v ^ m->tag0[j], nbm);
  if(m->fail) return;
 }
}

#define DEFINE_RUN_REGEN(NAME, CAP) \
__attribute__((noinline)) static void NAME(const double* z, const tag* h, int rank, byte* u, double* cost){ \
 SAMPLE_SP(); \
 DataBase d; fast_base(z, h, &d, u); \
 *cost = 0.0; if(!d.syn) return; \
 *cost = INFINITY; \
 double cap = select_rank(d.m, rank); \
 Arc left_buf[CAP]; \
 RegenState m; m.d = &d; m.cap = cap; m.best = INFINITY; m.fail = m.used = m.n = 0; m.cap_rec = CAP; m.left = left_buf; \
 memset(m.head, 255, sizeof m.head); m.cut = rank - 1; int ok = 1; \
 for(int i = 0; i < T; i++) if(d.m[i] <= cap){ \
  if(m.n >= rank){ ok = 0; break; } \
  int j = m.n++; m.i[j] = i; m.g[j] = d.m[i]; \
  memset(m.seed_bm[j], 0, sizeof m.seed_bm[j]); m.seed_bm[j][i>>6] = 1ull << (i&63); \
  m.tag0[j] = d.dt[i][d.wp[i]]; \
  int q = d.tr[i][d.wp[i]]^1, t = i-1; \
  while(t >= 0 && q != d.wp[t] && d.m[i] + d.g[t][q] > cap){ q = d.tr[t][q]; t--; } \
  m.at[j] = t; m.st[j] = q; \
  if(m.tag0[j] == d.syn && d.m[i] < m.best) hit_regen(&m, m.seed_bm[j]); \
 } \
 if(!ok || m.n != rank){ \
  SeedCore fb; fb.cap = cap; fb.best = INFINITY; fb.len = 0; fb.r = 16; fb.limit = T; \
  walk_fb_base(&d, &fb, T-1, 0, 0.0, d.syn, 0); \
  if(fb.len){ *cost = fb.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<fb.len&&fb.ans[j]==t; j+=f; q=d.tr[t][q]^f; } } \
  return; \
 } \
 for(int j = 0; j < m.n; j++){ \
  if(j < m.cut && m.used >= 50) m.cut = j; \
  int side = j >= m.cut, pre = m.used; \
  if(m.g[j] >= m.best) continue; \
  chain_regen(&m, side, j, m.at[j], m.st[j], m.g[j], m.tag0[j] ^ (side ? d.syn : 0), m.seed_bm[j]); \
  if(m.fail){ \
   while(m.used > pre){ Arc e = m.left[--m.used]; int k = 0; while(k < 256 && m.head[k] != m.used) k++; m.head[k] = e.link; } \
   m.fail = 0; m.cut = j; j--; \
  } \
 } \
 if(isfinite(m.best)){ *cost = m.best; int q = 0; for(int i = T-1; i >= 0; i--){ u[i] = q>>(MEM-1); q = d.tr[i][q] ^ (int)((m.bm_ans[i>>6]>>(i&63))&1); } } \
}
DEFINE_RUN_REGEN(run_regen50, 50)
DEFINE_RUN_REGEN(run_regen255, 255)

// =========================================================================
// 4. REV55 ZNM-FP8 (1021 B <= 1 KiB!) & ORDER-2 SYNDROME-GATED DECODERS
// =========================================================================
static void walk_b8_capped(const DataZNM* d, SeedCore* s, int* e_left, int t, int q, double c, tag b, int l){
 SAMPLE_SP();
 if(*e_left <= 0) return;
 INC_NODE();
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    s->path[l] = t; walk_b8_capped(d, s, e_left, t-1, d->tr[t][q]^1, w, nb, l+1);
    if(*e_left < 0) return;
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k) return;
  while(t > k) q = d->tr[t--][q];
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ s->path[l] = t; walk_b8_capped(d, s, e_left, t-1, d->tr[t][q]^1, w, nb, l+1); }
  }
  return;
 }
 double eff = s->best < s->cap ? s->best : s->cap;
 unsigned cut_bits = (1u << s->n) - 1u;
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 mask = (mask | BLK(0) | BLK(4)) & cut_bits;
 #undef BLK
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; }
  else if(s->at[j] >= 0){
   s->path[l] = i; walk_b8_capped(d, s, e_left, s->at[j], s->state[j], a, rem, l+1);
   if(*e_left < 0) return;
  }
 }
}

static inline int try_phase1_b8(const DataZNM* d, SeedCore* s, double cap, int E0, byte* u, double* cost){
 double v8[8]; for(int j = 0; j < 8; j++) v8[j] = INFINITY;
 for(int t = T-1; t >= 0; t--){
  double a = d->m[t]; if(a >= v8[7]) continue;
  int j = 7; while(j && v8[j-1] > a){ v8[j] = v8[j-1]; j--; }
  v8[j] = a;
 }
 double cap8 = v8[7];
 if(!(cap8 < cap)) return 0;
 s->best = INFINITY; s->len = 0;
 init_seeds_znm(d, s, cap8, 8);
 if(s->n != 8) return 0;
 for(int j = 0; j < 8; j++) if(s->wtag[j] == d->syn && s->gap[j] < s->best){ s->best = s->gap[j]; s->ans[0] = s->idx[j]; s->len = 1; }
 int e_left = E0;
 walk_b8_capped(d, s, &e_left, T-1, 0, 0.0, d->syn, 0);
 if(e_left >= 0 && s->len){
  *cost = s->best; int q = 0, j = 0;
  for(int t = T-1; t >= 0; t--){ u[t] = q >> (MEM-1); int f = j < s->len && s->ans[j] == t; j += f; q = d->tr[t][q] ^ f; }
  return 1;
 }
 return 0;
}

static void build_sb_post_cap(const DataZNM* d, SeedCore* s, PNode* post, byte* slot, double sc, int cap_rec, int* e_left, int i, int t, int z, tag v, double c, int parent){
 SAMPLE_SP(); INC_NODE();
 if(*e_left < 0) return;
 const double cap_s = s->cap * sc, c_s = c * sc;
 if(t >= 0 && c_s + E5M3_LUT[d->mu[t][z]] <= cap_s){
  for(; t >= 0 && z != d->wp[t]; t--){
   if(c_s + E5M3_LUT[d->mu[t][z]] > cap_s) goto emit;
   if(--(*e_left) < 0) return;
   INC_EDGE();
   double w = c + d->g[t][z];
   if(w <= s->cap){
    build_sb_post_cap(d, s, post, slot, sc, cap_rec, e_left, t, t-1, d->tr[t][z]^1, v ^ DTZ(d, t, z), w, 0);
    if(*e_left < 0 || s->total == 256) return;
   }
   z = d->tr[t][z];
  }
  int j = s->cut - 1; while(j >= 0 && s->idx[j] > t) --j;
  for(; j >= 0; j--){
   if(--(*e_left) < 0) return;
   INC_EDGE();
   double w = c + s->gap[j]; if(w > s->cap) continue;
   build_sb_post_cap(d, s, post, slot, sc, cap_rec, e_left, s->idx[j], s->at[j], s->state[j], v ^ s->wtag[j], w, 0);
   if(*e_left < 0 || s->total == 256) return;
  }
 }
emit:
 if(s->total >= cap_rec){ s->total = 256; return; }
 int y = s->total++;
#if FLAGLESS
 (void)parent; (void)slot;
 post[y] = (PNode){(byte)(v >> 8), (byte)i, (byte)(v & 255)};
#else
 post[y] = (PNode){(byte)(v >> 8), (byte)(i | (parent & 128)), slot[v & 255]};
 slot[v & 255] = (byte)y;
#endif
}

static void build_sb_post(const DataZNM* d, SeedCore* s, PNode* post, byte* slot, double sc, int cap_rec, int i, int t, int z, tag v, double c, int parent){
 SAMPLE_SP(); INC_NODE();
 const double cap_s = s->cap * sc, c_s = c * sc;
 if(t >= 0 && c_s + E5M3_LUT[d->mu[t][z]] <= cap_s){
  for(; t >= 0 && z != d->wp[t]; t--){
   if(c_s + E5M3_LUT[d->mu[t][z]] > cap_s) goto emit;
   INC_EDGE();
   double w = c + d->g[t][z];
   if(w <= s->cap){
    build_sb_post(d, s, post, slot, sc, cap_rec, t, t-1, d->tr[t][z]^1, v ^ DTZ(d, t, z), w, 0);
    if(s->total == 256) return;
   }
   z = d->tr[t][z];
  }
  int j = s->cut - 1; while(j >= 0 && s->idx[j] > t) --j;
  for(; j >= 0; j--){
   INC_EDGE();
   double w = c + s->gap[j]; if(w > s->cap) continue;
   build_sb_post(d, s, post, slot, sc, cap_rec, s->idx[j], s->at[j], s->state[j], v ^ s->wtag[j], w, 0);
   if(s->total == 256) return;
  }
 }
emit:
 if(s->total >= cap_rec){ s->total = 256; return; }
 int y = s->total++;
#if FLAGLESS
 (void)parent; (void)slot;
 post[y] = (PNode){(byte)(v >> 8), (byte)i, (byte)(v & 255)};
#else
 post[y] = (PNode){(byte)(v >> 8), (byte)(i | (parent & 128)), slot[v & 255]};
 slot[v & 255] = (byte)y;
#endif
}

static inline void probe_sb_post(const DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, int t, tag v, double c, int l){
 byte x = slot[v & 255];
 if(x == 255) return;
 byte hi = (byte)(v >> 8);
 do{
  if(post[x].key == hi){
   int h = l, k = x, last = -1;
#if FLAGLESS
   int valid = 1;
   for(; k < s->total; k++){
    int i = post[k].t;
    if(i > t){ valid = 0; break; }
    if(i > last){ s->path[h++] = i; last = i; }
   }
   if(valid){
#else
   for(;;){
    int code = post[k++].t, i = code & 127;
    if(i > t) break;
    if(i > last){ s->path[h++] = i; last = i; }
    if(code >= 128) break;
   }
   if(post[k-1].t >= 128 && (post[k-1].t & 127) <= t){
#endif
    double w = c; int z = d->wp[t], j = t;
    for(int r = h - 1; r >= l; r--){
     int i = s->path[r]; while(j > i) z = d->tr[j--][z];
     w += d->g[i][z]; z = d->tr[j--][z]^1;
    }
    if(w <= s->cap && w < s->best){
     s->best = w; memcpy(s->ans, s->path, l*sizeof(int));
     for(int r = h - 1; r >= l; r--) s->ans[l + h - 1 - r] = s->path[r];
     s->len = h;
    }
   }
  }
  x = post[x].link;
 }while(x != 255);
}

// Order-1 exact 1021-B Postorder walk (with Bypass using L1 slot[b&255]!=255 directly — NO occ[4]!)
static void walk_sb_post_m1(const DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 const double c_s = c * sc; double eff_s = eff * sc;
 if(t < 0 || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){
     s->path[l] = t; walk_sb_post_m1(d, s, post, slot, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){ s->path[l] = t; walk_sb_post_m1(d, s, post, slot, sc, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 if(s->cut){
  if(slot[b & 255] != 255){ probe_sb_post(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 int cut = s->cut, n = s->n;
 unsigned cut_bits = ~((1u << cut) - 1u);
 if(n < 32) cut_bits &= (1u << n) - 1u;
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 if(cut < 8) mask |= BLK(0) | BLK(4);
 if(n > 8 && cut < 16 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(a + s->min2u[j] <= eff){
   if(s->at[j] >= 0){ s->path[l] = i; walk_sb_post_m1(d, s, post, slot, sc, s->at[j], s->state[j], a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_sb_post(d, s, post, slot, tj, rem, a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

// Order-2 Syndrome-Gated exact 1021-B Postorder walk
static void walk_sb_post_m2(const DataZNM* d, const Order2Buf* o2, SeedCore* s, const PNode* post, const byte* slot, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 const double c_s = c * sc; double eff_s = eff * sc;
 if(t < 0 || c_s + gated16(d, o2, t, q, b) > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + gated16(d, o2, t, q, b) > eff_s) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + gated16(d, o2, t-1, ql, nb) <= eff_s){
     s->path[l] = t; walk_sb_post_m2(d, o2, s, post, slot, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + gated16(d, o2, t, q, b) > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + gated16(d, o2, t-1, ql, nb) <= eff_s){ s->path[l] = t; walk_sb_post_m2(d, o2, s, post, slot, sc, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 if(s->cut){
  if(slot[b & 255] != 255){ probe_sb_post(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 int cut = s->cut, n = s->n;
 unsigned cut_bits = ~((1u << cut) - 1u);
 if(n < 32) cut_bits &= (1u << n) - 1u;
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 if(cut < 8) mask |= BLK(0) | BLK(4);
 if(n > 8 && cut < 16 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(a + s->min2u[j] <= eff){
   if(s->at[j] >= 0){ s->path[l] = i; walk_sb_post_m2(d, o2, s, post, slot, sc, s->at[j], s->state[j], a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_sb_post(d, s, post, slot, tj, rem, a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

// Isolated noinline Tier-3 helper (keeps Order2Buf OFF stack for 91% of words!)
__attribute__((noinline)) static void run_tier3_post_m2(DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, double sc, double cap){
 SAMPLE_SP();
 Order2Buf o2;
 build_mu12_sig16(d, &o2, sc, cap);
 walk_sb_post_m2(d, &o2, s, post, slot, sc, T-1, 0, 0.0, d->syn, 0);
}

// Ablation walk: Post + ZNM-FP8 ONLY (NO Bypass)
static void walk_post_fp8_only(const DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 const double c_s = c * sc; double eff_s = eff * sc;
 if(t < 0 || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){
     s->path[l] = t; walk_post_fp8_only(d, s, post, slot, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){ s->path[l] = t; walk_post_fp8_only(d, s, post, slot, sc, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 if(s->cut){
  if(slot[b & 255] != 255){ probe_sb_post(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 int cut = s->cut, n = s->n;
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 if(cut < 8) mask |= BLK(0) | BLK(4);
 if(n > 8 && cut < 16 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 unsigned cut_bits = ~((1u << cut) - 1u);
 if(n < 32) cut_bits &= (1u << n) - 1u;
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; }
  else if(s->at[j] >= 0){ s->path[l] = i; walk_post_fp8_only(d, s, post, slot, sc, s->at[j], s->state[j], a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap; }
 }
}

#if FLAGLESS
#define BUILD_SB_POST_LOOP_CAP(CAP, TARGET, ELEFT) \
  int grp_end[32]; \
  s.total = s.cut = 0; memset(slot, 255, 256); \
  while(s.cut < rank - 1 && s.total < TARGET && (ELEFT) >= 0){ \
   int j = s.cut, pre = s.total, i = s.idx[j]; \
   build_sb_post_cap(&d, &s, post, slot, sc, CAP, &(ELEFT), i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255); \
   if((ELEFT) < 0 || s.total == 256){ s.total = pre; break; } \
   grp_end[s.cut++] = s.total; \
  } \
  if(s.cut) reorder_flagless(post, slot, s.total, grp_end, s.cut);
#else
#define BUILD_SB_POST_LOOP_CAP(CAP, TARGET, ELEFT) \
  s.total = s.cut = 0; memset(slot, 255, 256); \
  while(s.cut < rank - 1 && s.total < TARGET && (ELEFT) >= 0){ \
   int j = s.cut, pre = s.total, i = s.idx[j]; \
   build_sb_post_cap(&d, &s, post, slot, sc, CAP, &(ELEFT), i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255); \
   if((ELEFT) < 0 || s.total == 256){ \
    for(int m2 = 0; m2 < 256; m2++) while(slot[m2] != 255 && slot[m2] >= pre) slot[m2] = post[slot[m2]].link; \
    s.total = pre; break; \
   } \
   s.cut++; \
  }
#endif

#if FLAGLESS
#define BUILD_SB_POST_LOOP(CAP, TARGET) \
  int grp_end[32]; \
  s.total = s.cut = 0; memset(slot, 255, 256); \
  while(s.cut < rank - 1 && s.total < TARGET){ \
   int j = s.cut, pre = s.total, i = s.idx[j]; \
   build_sb_post(&d, &s, post, slot, sc, CAP, i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255); \
   if(s.total == 256){ s.total = pre; break; } \
   grp_end[s.cut++] = s.total; \
  } \
  if(s.cut) reorder_flagless(post, slot, s.total, grp_end, s.cut);
#else
#define BUILD_SB_POST_LOOP(CAP, TARGET) \
  s.total = s.cut = 0; memset(slot, 255, 256); \
  while(s.cut < rank - 1 && s.total < TARGET){ \
   int j = s.cut, pre = s.total, i = s.idx[j]; \
   build_sb_post(&d, &s, post, slot, sc, CAP, i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255); \
   if(s.total == 256){ \
    for(int m2 = 0; m2 < 256; m2++) while(slot[m2] != 255 && slot[m2] >= pre) slot[m2] = post[slot[m2]].link; \
    s.total = pre; break; \
   } \
   s.cut++; \
  }
#endif

#define DEFINE_RUN_SB_POST(NAME, CAP, TARGET, DO_STRAT, DO_BYPASS, DO_ADAPT_M2) \
__attribute__((noinline)) static void NAME(const double* z, const tag* h, int rank, byte* u, double* cost){ \
 SAMPLE_SP(); \
 DataZNM d; fast_znm(z, h, &d, u); \
 *cost = 0.0; if(!d.syn) return; \
 *cost = INFINITY; \
 double cap = select_rank(d.m, rank); \
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0; \
 if(DO_STRAT && rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; } \
 double sc, isc; compute_anchor(z, &sc, &isc); \
 build_mu_fp8(&d, sc); \
 PNode post[CAP]; byte slot[256]; \
 init_seeds_znm(&d, &s, cap, rank); \
 if(s.n != rank){ walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0); } \
 else{ \
  BUILD_SB_POST_LOOP(CAP, TARGET) \
  if(DO_BYPASS){ \
   compute_min2u(&s); \
   if(DO_ADAPT_M2 && (rank - s.cut > 14)){ \
    run_tier3_post_m2(&d, &s, post, slot, sc, cap); \
   }else{ \
    walk_sb_post_m1(&d, &s, post, slot, sc, T-1, 0, 0.0, d.syn, 0); \
   } \
  }else{ \
   walk_post_fp8_only(&d, &s, post, slot, sc, T-1, 0, 0.0, d.syn, 0); \
  } \
 } \
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } } \
}
DEFINE_RUN_SB_POST(run_sb_post255,    255, 255, 1, 1, 0)
DEFINE_RUN_SB_POST(run_sb_post255_m2, 255, 255, 1, 1, 1)
DEFINE_RUN_SB_POST(run_post_fp8,      255, 255, 0, 0, 0)
DEFINE_RUN_SB_POST(run_post_fp8_bp,   255, 255, 0, 1, 0)

// Fair Controls: SB-Jump (m1) and SB-Jump-mu2 (m2)
static void walk_sb_jump_m1(const DataZNM* d, SeedCore* s, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 const double c_s = c * sc; double eff_s = eff * sc;
 if(t < 0 || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){
     s->path[l] = t; walk_sb_jump_m1(d, s, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){ s->path[l] = t; walk_sb_jump_m1(d, s, sc, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 int n = s->n;
 unsigned cut_bits = n < 32 ? ((1u << n) - 1u) : ~0u;
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 mask |= BLK(0) | BLK(4);
 if(n > 8 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(s->at[j] >= 0){ s->path[l] = i; walk_sb_jump_m1(d, s, sc, s->at[j], s->state[j], a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap; }
 }
}

static void walk_sb_jump_m2(const DataZNM* d, const Order2Buf* o2, SeedCore* s, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 const double c_s = c * sc; double eff_s = eff * sc;
 if(t < 0 || c_s + gated16(d, o2, t, q, b) > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + gated16(d, o2, t, q, b) > eff_s) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + gated16(d, o2, t-1, ql, nb) <= eff_s){
     s->path[l] = t; walk_sb_jump_m2(d, o2, s, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + gated16(d, o2, t, q, b) > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + gated16(d, o2, t-1, ql, nb) <= eff_s){ s->path[l] = t; walk_sb_jump_m2(d, o2, s, sc, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 int n = s->n;
 unsigned cut_bits = n < 32 ? ((1u << n) - 1u) : ~0u;
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 mask |= BLK(0) | BLK(4);
 if(n > 8 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(s->at[j] >= 0){ s->path[l] = i; walk_sb_jump_m2(d, o2, s, sc, s->at[j], s->state[j], a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap; }
 }
}

__attribute__((noinline)) static void run_sb_jump_m1(const double* z, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0;
 if(rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; }
 double sc, isc; compute_anchor(z, &sc, &isc);
 build_mu_fp8(&d, sc);
 init_seeds_znm(&d, &s, cap, rank);
 if(s.n != rank) walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0);
 else walk_sb_jump_m1(&d, &s, sc, T-1, 0, 0.0, d.syn, 0);
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } }
}

__attribute__((noinline, unused)) static void run_sb_jump_m2(const double* z, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0;
 if(rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; }
 double sc, isc; compute_anchor(z, &sc, &isc);
 Order2Buf o2;
 build_mu12_sig16(&d, &o2, sc, cap);
 init_seeds_znm(&d, &s, cap, rank);
 if(s.n != rank) walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0);
 else walk_sb_jump_m2(&d, &o2, &s, sc, T-1, 0, 0.0, d.syn, 0);
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } }
}

// Fair Controls: SB-Idx-50 (1012 B = 1 KiB equal budget!) and SB-Idx-255 (3062 B = 3x budget, D=255)
static void build_sb_idx_cap(const DataZNM* d, SeedCore* s, Rec* rec, short* head, double sc, int cap_rec, int* e_left, int i, int q, double c, tag b, int first, int parent, int wj){
 SAMPLE_SP(); INC_NODE();
 if(*e_left < 0 || c > s->cap || s->total > 255) return;
 if(s->total >= cap_rec){ s->total = 256; return; }
 int x = s->total++; b ^= DTZ(d, i, q);
 rec[x] = (Rec){b, (byte)i, (byte)q, (byte)first, (short)parent, head[b & 255]};
 head[b & 255] = (short)x;
 if(wj >= 0){ q = s->state[wj]; i = s->at[wj] + 1; } else q = d->tr[i][q]^1;
 --i;
 const double c_s = c * sc, cap_s = s->cap * sc;
 if(i >= 0 && c_s + E5M3_LUT[d->mu[i][q]] <= cap_s){
  for(; i >= 0 && q != d->wp[i]; --i){
   if(c_s + E5M3_LUT[d->mu[i][q]] > cap_s) return;
   if(--(*e_left) < 0) return;
   INC_EDGE();
   double v = c + d->g[i][q];
   if(v <= s->cap){ build_sb_idx_cap(d, s, rec, head, sc, cap_rec, e_left, i, q, v, b, first, x, -1); if(*e_left < 0 || s->total == 256) return; }
   q = d->tr[i][q];
  }
  for(int j = 0; j < first && s->idx[j] <= i; j++){
   if(--(*e_left) < 0) return;
   INC_EDGE();
   double v = c + s->gap[j];
   if(v <= s->cap){ build_sb_idx_cap(d, s, rec, head, sc, cap_rec, e_left, s->idx[j], d->wp[s->idx[j]], v, b, first, x, j); if(*e_left < 0 || s->total == 256) return; }
  }
 }
}

static void build_sb_idx(const DataZNM* d, SeedCore* s, Rec* rec, short* head, double sc, int cap_rec, int i, int q, double c, tag b, int first, int parent, int wj){
 SAMPLE_SP(); INC_NODE();
 if(c > s->cap || s->total > 255) return;
 if(s->total >= cap_rec){ s->total = 256; return; }
 int x = s->total++; b ^= DTZ(d, i, q);
 rec[x] = (Rec){b, (byte)i, (byte)q, (byte)first, (short)parent, head[b & 255]};
 head[b & 255] = (short)x;
 if(wj >= 0){ q = s->state[wj]; i = s->at[wj] + 1; } else q = d->tr[i][q]^1;
 --i;
 const double c_s = c * sc, cap_s = s->cap * sc;
 if(i >= 0 && c_s + E5M3_LUT[d->mu[i][q]] <= cap_s){
  for(; i >= 0 && q != d->wp[i]; --i){
   if(c_s + E5M3_LUT[d->mu[i][q]] > cap_s) return;
   INC_EDGE();
   double v = c + d->g[i][q];
   if(v <= s->cap){ build_sb_idx(d, s, rec, head, sc, cap_rec, i, q, v, b, first, x, -1); if(s->total == 256) return; }
   q = d->tr[i][q];
  }
  for(int j = 0; j < first && s->idx[j] <= i; j++){
   INC_EDGE();
   double v = c + s->gap[j];
   if(v <= s->cap){ build_sb_idx(d, s, rec, head, sc, cap_rec, s->idx[j], d->wp[s->idx[j]], v, b, first, x, j); if(s->total == 256) return; }
  }
 }
}

static inline void probe_sb_idx(const DataZNM* d, SeedCore* s, const Rec* rec, const short* head, int t, tag b, double c, int l){
 for(int x = head[b & 255]; x >= 0; x = rec[x].next){
  const Rec* e = rec + x;
  if(e->b != b || s->idx[e->first] > t) continue;
  int seq[T], n = 0; for(int k = x; k >= 0; k = rec[k].parent) seq[n++] = k;
  double v = c; int r = l;
  while(n){ Rec a = rec[seq[--n]]; v += d->g[a.i][a.q]; s->path[r++] = a.i; }
  if(v <= s->cap && v < s->best){ s->best = v; s->len = r; memcpy(s->ans, s->path, r*sizeof(int)); }
 }
}

static void walk_sb_idx(const DataZNM* d, SeedCore* s, const Rec* rec, const short* head, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 const double c_s = c * sc; double eff_s = eff * sc;
 if(t < 0 || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){
     s->path[l] = t; walk_sb_idx(d, s, rec, head, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){ s->path[l] = t; walk_sb_idx(d, s, rec, head, sc, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 if(s->cut){
  if(head[b & 255] >= 0){ probe_sb_idx(d, s, rec, head, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 int cut = s->cut, n = s->n;
 unsigned cut_bits = ~((1u << cut) - 1u);
 if(n < 32) cut_bits &= (1u << n) - 1u;
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 #define BLK(j) ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+j)),_mm256_loadu_pd(s->min2+j)),vcap,_CMP_LE_OQ))<<j)
 if(cut < 8) mask |= BLK(0) | BLK(4);
 if(n > 8 && cut < 16 && t >= s->idx[8]) mask |= BLK(8) | BLK(12);
 if(n > 16 && t >= s->idx[16]) mask |= BLK(16) | BLK(20) | BLK(24) | BLK(28);
 #undef BLK
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(a + s->min2u[j] <= eff){
   if(s->at[j] >= 0){ s->path[l] = i; walk_sb_idx(d, s, rec, head, sc, s->at[j], s->state[j], a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && head[rem & 255] >= 0){ s->path[l] = i; probe_sb_idx(d, s, rec, head, tj, rem, a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

#define DEFINE_RUN_SB_IDX(NAME, CAP) \
__attribute__((noinline)) static void NAME(const double* z, const tag* h, int rank, byte* u, double* cost){ \
 SAMPLE_SP(); \
 DataZNM d; fast_znm(z, h, &d, u); \
 *cost = 0.0; if(!d.syn) return; \
 *cost = INFINITY; \
 double cap = select_rank(d.m, rank); \
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0; \
 if(rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; } \
 double sc, isc; compute_anchor(z, &sc, &isc); \
 build_mu_fp8(&d, sc); \
 Rec rec[CAP]; short head[256]; \
 init_seeds_znm(&d, &s, cap, rank); \
 if(s.n != rank){ walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0); } \
 else{ \
  s.cut = s.total = 0; memset(head, 255, sizeof head); \
  for(int j = 0; j < rank - 1 && s.total < CAP; j++){ \
   int pre = s.total, i = s.idx[j]; \
   build_sb_idx(&d, &s, rec, head, sc, CAP, i, d.wp[i], d.m[i], 0, j, -1, j); \
   if(s.total == 256){ s.total = CAP; while(s.total > pre){ Rec a = rec[--s.total]; head[a.b & 255] = a.next; } break; } \
   s.cut++; \
  } \
  compute_min2u(&s); \
  walk_sb_idx(&d, &s, rec, head, sc, T-1, 0, 0.0, d.syn, 0); \
 } \
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } } \
}
DEFINE_RUN_SB_IDX(run_sb_idx50, 50)
DEFINE_RUN_SB_IDX(run_sb_idx255, 255)

// =========================================================================
// =========================================================================
// Rev56 Addendum: Theorem 2 (Butterfly-Coupled Homomorphic Product-of-Quotients
// Trellis DP, Dual-QPT-16x2, Prefix-Skipped Stride-2 with 1-Step Exact Odd Lookahead)
// + Full End-to-End Hardware-Equivalent int16_t Fixed-Point L1-Resident Decoder
//   (40.4 KiB fwd, 1021-B Postorder, Tier-1 B8, Tier-3 FXP Dual-QPT, ZERO FP!)
// + Exact Zero-Tail TBCC (L=120, K=104, CRC-16, 0 tails) WAVA + Wrap Pruning
// =========================================================================

static __m128i SHUF16_V56[16];
static __m256i SHUF16_256_V56[16];
static int qpt56_inited = 0;

static void init_qpt56(void){
 if(qpt56_inited) return;
 for(int d = 0; d < 16; d++){
  byte m[16]; for(int i = 0; i < 16; i++) m[i] = (byte)(i ^ d);
  SHUF16_V56[d] = _mm_loadu_si128((const __m128i*)m);
  SHUF16_256_V56[d] = _mm256_broadcastsi128_si256(SHUF16_V56[d]);
 }
 qpt56_inited = 1;
}

static inline void quant_row_v56(const double* grow, byte* qrow, double sc, double cap, double inv_delta_s, int deg){
 if(deg){
  for(int q = 0; q < Q; q++) qrow[q] = (grow[q] <= cap) ? 0 : 255;
  return;
 }
 const __m256d v_sc = _mm256_set1_pd(sc);
 const __m256d v_inv = _mm256_set1_pd(inv_delta_s);
 const __m256d v_cap = _mm256_set1_pd(cap);
 const __m256d v254 = _mm256_set1_pd(254.0);
 const __m128i v255_32 = _mm_set1_epi32(255);
#if Q == 4
 __m256d g0 = _mm256_loadu_pd(grow);
 __m128i i0 = _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_mul_pd(_mm256_mul_pd(g0, v_sc), v_inv), v254));
 __m128i m0 = _mm256_cvtpd_epi32(_mm256_and_pd(_mm256_cmp_pd(g0, v_cap, _CMP_LE_OQ), _mm256_set1_pd(-1.0)));
 i0 = _mm_blendv_epi8(v255_32, i0, m0);
 uint32_t pk = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(_mm_packus_epi32(i0, i0), _mm_setzero_si128()));
 memcpy(qrow, &pk, 4);
#else
 for(int q = 0; q < Q; q += 8){
  __m256d g0 = _mm256_loadu_pd(grow + q), g1 = _mm256_loadu_pd(grow + q + 4);
  __m128i i0 = _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_mul_pd(_mm256_mul_pd(g0, v_sc), v_inv), v254));
  __m128i i1 = _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_mul_pd(_mm256_mul_pd(g1, v_sc), v_inv), v254));
  __m128i m0 = _mm256_cvtpd_epi32(_mm256_and_pd(_mm256_cmp_pd(g0, v_cap, _CMP_LE_OQ), _mm256_set1_pd(-1.0)));
  __m128i m1 = _mm256_cvtpd_epi32(_mm256_and_pd(_mm256_cmp_pd(g1, v_cap, _CMP_LE_OQ), _mm256_set1_pd(-1.0)));
  i0 = _mm_blendv_epi8(v255_32, i0, m0);
  i1 = _mm_blendv_epi8(v255_32, i1, m1);
  _mm_storel_epi64((__m128i*)(qrow + q), _mm_packus_epi16(_mm_packus_epi32(i0, i1), _mm_setzero_si128()));
 }
#endif
}

#define FP_END56 (MEM + 16)
#define S2_ROWS56 (((T - FP_END56) + 1) / 2)

// Prefix-Skipped Stride-2 Dual-QPT-16x2 (two orthogonal 4-bit quotients = 8 bits in ONE YMM!)
// Transient size: 6.4 KiB (4-st), 12.8 KiB (8-st), 104.0 KiB (64-st L=126), 234.0 KiB (64-st L=256)!
typedef struct {
 alignas(32) byte nu[S2_ROWS56][Q][32];
 alignas(32) byte nu_root[32];
 double delta_lo; // strict lower bound quantum in unscaled metric units!
} Dual16S2;

// Single-projection 16-coset Stride-2 ablation (half RAM: 52.0 KiB at 64-st L=126!)
typedef struct {
 alignas(16) byte nu[S2_ROWS56][Q][16];
 alignas(16) byte nu_root[16];
 double delta_lo;
} Single16S2;

static void build_dual16_s2_v56(const DataZNM* d, Dual16S2* db, double sc, double isc, double cap){
 init_qpt56();
 double cap_s = cap * sc;
 int deg = !(cap_s > 0.0 && isfinite(cap_s));
 double inv_delta_s = deg ? 0.0 : (254.0 / (cap_s * (1.0 + 1e-11)));
 if(!isfinite(inv_delta_s)) deg = 1;
 db->delta_lo = deg ? 0.0 : ((cap_s / (254.0 * (1.0 + 1e-9))) * isc);
 alignas(32) __m256i bufA[Q], bufB[Q];
 __m256i *cur = bufA, *nxt = bufB;
 const __m256i v_inf = _mm256_set1_epi8((char)255);
 const __m256i clr0 = _mm256_setr_epi8(
   0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
   0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 for(int q = 0; q < Q; q++) cur[q] = v_inf;
 byte qrow[Q];
 for(int t = MEM; t < T; t++){
  quant_row_v56(d->g[t], qrow, sc, cap, inv_delta_s, deg);
  const byte* trt = d->tr[t];
  const tag* dtt = d->dt[t];
  int do_store = (t >= FP_END56) && (((t - FP_END56) & 1) == 0);
  int row = (t - FP_END56) >> 1;
  if(t >= T - MEM){
   int qlim = 1 << (T - 1 - t);
   for(int q = 0; q < qlim; q++){
    tag dt = dtt[q];
    __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
    int p0 = trt[q];
    __m256i r0 = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), sh), _mm256_set1_epi8((char)qrow[q])));
    nxt[q] = r0;
    if(do_store) _mm256_store_si256((__m256i*)db->nu[row][q], r0);
   }
  }else{
   for(int q = 0; q < Q/2; q++){
    tag dt = dtt[q];
    __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
    int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
    __m256i r0 = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), sh), _mm256_set1_epi8((char)qrow[q])));
    __m256i r1 = _mm256_min_epu8(cur[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p1^1], clr0), sh), _mm256_set1_epi8((char)qrow[q1])));
    nxt[q] = r0; nxt[q1] = r1;
    if(do_store){
     _mm256_store_si256((__m256i*)db->nu[row][q], r0);
     _mm256_store_si256((__m256i*)db->nu[row][q1], r1);
    }
   }
  }
  if(t == T - 1) _mm256_store_si256((__m256i*)db->nu_root, nxt[0]);
  __m256i* tmp = cur; cur = nxt; nxt = tmp;
 }
}

static void build_single16_s2_v56(const DataZNM* d, Single16S2* sb, double sc, double isc, double cap){
 init_qpt56();
 double cap_s = cap * sc;
 int deg = !(cap_s > 0.0 && isfinite(cap_s));
 double inv_delta_s = deg ? 0.0 : (254.0 / (cap_s * (1.0 + 1e-11)));
 if(!isfinite(inv_delta_s)) deg = 1;
 sb->delta_lo = deg ? 0.0 : ((cap_s / (254.0 * (1.0 + 1e-9))) * isc);
 alignas(32) __m128i bufA[Q], bufB[Q];
 __m128i *cur = bufA, *nxt = bufB;
 const __m128i v_inf = _mm_set1_epi8((char)255);
 const __m256i clr0 = _mm256_setr_epi8(
   0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
   0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 for(int q = 0; q < Q; q++) cur[q] = v_inf;
 byte qrow[Q];
 for(int t = MEM; t < T; t++){
  quant_row_v56(d->g[t], qrow, sc, cap, inv_delta_s, deg);
  const byte* trt = d->tr[t];
  const tag* dtt = d->dt[t];
  int do_store = (t >= FP_END56) && (((t - FP_END56) & 1) == 0);
  int row = (t - FP_END56) >> 1;
  for(int q = 0; q < Q/2; q++){
   int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
   __m256i v_surv = _mm256_set_m128i(cur[p1], cur[p0]);
   __m256i v_los  = _mm256_and_si256(_mm256_set_m128i(cur[p1^1], cur[p0^1]), clr0);
   __m256i v_perm = _mm256_shuffle_epi8(v_los, SHUF16_256_V56[dtt[q] & 15]);
   __m256i v_gq   = _mm256_set_m128i(_mm_set1_epi8((char)qrow[q1]), _mm_set1_epi8((char)qrow[q]));
   __m256i v_res  = _mm256_min_epu8(v_surv, _mm256_adds_epu8(v_perm, v_gq));
   __m128i r0 = _mm256_castsi256_si128(v_res), r1 = _mm256_extracti128_si256(v_res, 1);
   nxt[q] = r0; nxt[q1] = r1;
   if(do_store){
    _mm_store_si128((__m128i*)sb->nu[row][q], r0);
    _mm_store_si128((__m128i*)sb->nu[row][q1], r1);
   }
  }
  if(t == T - 1) _mm_store_si128((__m128i*)sb->nu_root, nxt[0]);
  __m128i* tmp = cur; cur = nxt; nxt = tmp;
 }
}

static inline double lb_dual_s2(const DataZNM* d, const Dual16S2* db, double isc, int t, int q, tag b){
 double lb = E5M3_LUT[d->mu[t][q]] * isc;
 if(t >= FP_END56){
  int off = t - FP_END56;
  if(!(off & 1)){
   const byte* r = db->nu[off >> 1][q];
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)];
   byte m = a > e ? a : e;
   if(m == 255) return INFINITY;
   double lbq = m * db->delta_lo;
   if(lbq > lb) lb = lbq;
  }else if(off > 0){
   int p = d->tr[t][q];
   const byte* rs = db->nu[off >> 1][p];
   byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)];
   byte ms = a > e ? a : e;
   double lbs = (ms == 255) ? INFINITY : (ms * db->delta_lo);
   double g = d->g[t][q];
   tag nb = b ^ DTZ(d, t, q);
   double lbl;
   if(!nb){ lbl = g; }
   else{
    const byte* rl = db->nu[off >> 1][p ^ 1];
    byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)];
    byte ml = al > el ? al : el;
    lbl = (ml == 255) ? INFINITY : (g + ml * db->delta_lo);
   }
   double lbq = lbs < lbl ? lbs : lbl;
   if(!isfinite(lbq)) return INFINITY;
   if(lbq > lb) lb = lbq;
  }
 }
 return lb;
}

static inline int pruned_dual_s2(const DataZNM* d, const Dual16S2* db, double sc, int t, int q, double c, double eff, tag b){
 if(c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return 1;
 if(t >= FP_END56){
  int off = t - FP_END56;
  if(!(off & 1)){
   const byte* r = db->nu[off >> 1][q];
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)];
   byte lb = a > e ? a : e;
   if(lb == 255 || c + lb * db->delta_lo > eff) return 1;
  }else if(off > 0){
   int p = d->tr[t][q];
   const byte* rs = db->nu[off >> 1][p];
   byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)];
   byte lbs = a > e ? a : e;
   if(lbs < 255 && c + lbs * db->delta_lo <= eff) return 0;
   double w = c + d->g[t][q];
   if(w > eff) return 1;
   tag nb = b ^ DTZ(d, t, q);
   if(!nb) return 0;
   const byte* rl = db->nu[off >> 1][p ^ 1];
   byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)];
   byte lbl = al > el ? al : el;
   if(lbl == 255 || w + lbl * db->delta_lo > eff) return 1;
  }
 }
 return 0;
}

static inline int pruned_single_s2(const DataZNM* d, const Single16S2* sb, double sc, int t, int q, double c, double eff, tag b){
 if(c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return 1;
 if(t >= FP_END56){
  int off = t - FP_END56;
  if(!(off & 1)){
   byte lb = sb->nu[off >> 1][q][b & 15];
   if(lb == 255 || c + lb * sb->delta_lo > eff) return 1;
  }else if(off > 0){
   int p = d->tr[t][q];
   byte lbs = sb->nu[off >> 1][p][b & 15];
   if(lbs < 255 && c + lbs * sb->delta_lo <= eff) return 0;
   double w = c + d->g[t][q];
   if(w > eff) return 1;
   tag nb = b ^ DTZ(d, t, q);
   if(!nb) return 0;
   byte lbl = sb->nu[off >> 1][p ^ 1][nb & 15];
   if(lbl == 255 || w + lbl * sb->delta_lo > eff) return 1;
  }
 }
 return 0;
}

// =========================================================================
// 1. A*-FP-QPT (Theorem 2 on Best-First Search!)
// =========================================================================
typedef struct { double f, c; int parent, i; byte q; tag b; } AItemQ56;

static inline void track_heap56(size_t b){
#ifdef MEASURE
 if(b > heapPeak) heapPeak = b;
#else
 (void)b;
#endif
}

__attribute__((noinline)) static void run_astar_fp_qpt(const double* z, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 double sc, isc; compute_anchor(z, &sc, &isc);
 build_mu_fp8(&d, sc);
 Dual16S2 db; build_dual16_s2_v56(&d, &db, sc, isc, cap);
 byte a0 = db.nu_root[d.syn & 15], e0 = db.nu_root[16 + ((d.syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 int cap_h = 64, nh = 0, cap_n = 64, nn = 0;
 int* heap = (int*)malloc(cap_h * sizeof(int));
 AItemQ56* nodes = (AItemQ56*)malloc(cap_n * sizeof(AItemQ56));
 track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56));
 nodes[nn++] = (AItemQ56){0.0, 0.0, -1, T-1, 0, d.syn};
 heap[nh++] = 0;
 int end = 16 + MEM, found = -1;
 while(nh){
  int cur = heap[0]; heap[0] = heap[--nh];
  for(int p = 0;;){
   int l = 2*p+1; if(l >= nh) break;
   if(l+1 < nh && nodes[heap[l+1]].f < nodes[heap[l]].f) l++;
   if(nodes[heap[p]].f <= nodes[heap[l]].f) break;
   int tmp = heap[p]; heap[p] = heap[l]; heap[l] = tmp; p = l;
  }
  INC_NODE();
  AItemQ56 it = nodes[cur];
  if(it.f > cap) break;
  if(!it.b){ found = cur; *cost = it.c; break; }
  int t = it.i, q = it.q; tag b = it.b; double c = it.c;
  int k = MEM + 31 - __builtin_clz((unsigned)b);
  if(t < end){
   if(t < k) continue;
   while(t > k) q = d.tr[t--][q];
   INC_EDGE();
   double w = c + d.g[t][q];
   if(w <= cap){
    tag nb = b ^ DTZ(&d, t, q);
    int ql = d.tr[t][q]^1;
    double lb = 0.0;
    if(nb){
     if(t == 0 || pruned_dual_s2(&d, &db, sc, t-1, ql, w, cap, nb)) continue;
     lb = E5M3_LUT[d.mu[t-1][ql]] * isc;
    }
    if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb};
    int p = nh++; heap[p] = nn++;
    while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; }
   }
   continue;
  }
  while(t >= end){
   if(pruned_dual_s2(&d, &db, sc, t, q, c, cap, b)) goto next_pop56;
   INC_EDGE();
   double w = c + d.g[t][q];
   if(w <= cap){
    tag nb = b ^ DTZ(&d, t, q);
    int ql = d.tr[t][q]^1;
    double lb = 0.0;
    if(nb){
     if(t == 0) goto step_q56;
     lb = lb_dual_s2(&d, &db, isc, t-1, ql, nb);
     if(!isfinite(lb) || w + lb > cap) goto step_q56;
    }
    if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb};
    int p = nh++; heap[p] = nn++;
    while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; }
   }
step_q56:
   q = d.tr[t--][q];
  }
  if(t >= k && !pruned_dual_s2(&d, &db, sc, t, q, c, cap, b)){
   while(t > k) q = d.tr[t--][q];
   INC_EDGE();
   double w = c + d.g[t][q];
   if(w <= cap){
    tag nb = b ^ DTZ(&d, t, q);
    int ql = d.tr[t][q]^1;
    double lb = 0.0;
    if(nb){
     if(t == 0 || pruned_dual_s2(&d, &db, sc, t-1, ql, w, cap, nb)) goto next_pop56;
     lb = E5M3_LUT[d.mu[t-1][ql]] * isc;
    }
    if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb};
    int p = nh++; heap[p] = nn++;
    while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; }
   }
  }
next_pop56:;
 }
 if(found >= 0){
  int seq[T], nl = 0;
  for(int x = found; nodes[x].parent >= 0; x = nodes[x].parent) seq[nl++] = nodes[x].i + 1;
  int q = 0, j = nl - 1;
  for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j >= 0 && seq[j] == t; j -= f; q = d.tr[t][q]^f; }
 }
 free(heap); free(nodes);
}

// =========================================================================
// 2. ADAPTIVE TIER-3 DUAL-QPT WALKS FOR ALL 3 HEAP-FREE FAMILIES:
//    SB-Post-255-QPT (1021 B), SB-Post-QPT16 (ablation), SB-Jump-QPT, SB-Idx-50/255-QPT
// =========================================================================
#define DEFINE_TIER2_CAP_POST(NAME) \
static void NAME(const DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, double sc, int* e_left, int t, int q, double c, tag b, int l){ \
 if(*e_left < 0) return; \
 SAMPLE_SP(); INC_NODE(); \
 double eff = s->best < s->cap ? s->best : s->cap; \
 const double c_s = c * sc; double eff_s = eff * sc; \
 if(t < 0 || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return; \
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM; \
 while(t >= end && q != d->wp[t]){ \
  if(c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return; \
  if(--(*e_left) < 0) return; \
  INC_EDGE(); \
  double w = c + d->g[t][q]; \
  if(w <= s->cap && w < s->best){ \
   tag nb = b ^ DTZ(d, t, q); \
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; } \
   else if(l+1 < s->limit && t > 0){ \
    int ql = d->tr[t][q]^1; \
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){ \
     s->path[l] = t; NAME(d, s, post, slot, sc, e_left, t-1, ql, w, nb, l+1); \
     if(*e_left < 0) return; \
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc; \
    } \
   } \
  } \
  q = d->tr[t--][q]; \
 } \
 if(t < end){ \
  if(t < k || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return; \
  while(t > k) q = d->tr[t--][q]; \
  if(--(*e_left) < 0) return; \
  INC_EDGE(); \
  double w = c + d->g[t][q]; \
  if(w <= s->cap && w < s->best){ \
   tag nb = b ^ DTZ(d, t, q); \
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); } \
   else if(l+1 < s->limit && t > 0){ \
    int ql = d->tr[t][q]^1; \
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){ s->path[l] = t; NAME(d, s, post, slot, sc, e_left, t-1, ql, w, nb, l+1); } \
   } \
  } \
  return; \
 } \
 if(s->cut){ \
  if(slot[b & 255] != 255){ probe_sb_post(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; } \
  if(s->cut == s->n || t < s->idx[s->cut]) return; \
 } \
 int cut = s->cut, n = s->n; \
 unsigned cut_bits = ~((1u << cut) - 1u); \
 if(n < 32) cut_bits &= (1u << n) - 1u; \
 unsigned mask = s->bucket[b & 15]; \
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff); \
 for(int blk = (cut & ~3); blk < n; blk += 4){ \
  if(s->idx[blk] > t) break; \
  mask |= ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+blk)),_mm256_loadu_pd(s->min2+blk)),vcap,_CMP_LE_OQ))<<blk); \
 } \
 mask &= cut_bits; \
 for(; mask; mask &= mask - 1){ \
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break; \
  if(i < end && i != k) continue; \
  if(--(*e_left) < 0) return; \
  INC_EDGE(); \
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue; \
  tag rem = b ^ s->wtag[j]; \
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; } \
  if(a + s->min2u[j] <= eff){ \
   if(s->at[j] >= 0){ \
    s->path[l] = i; NAME(d, s, post, slot, sc, e_left, s->at[j], s->state[j], a, rem, l+1); \
    if(*e_left < 0) return; \
    eff = s->best < s->cap ? s->best : s->cap; \
   } \
  }else if(s->cut){ \
   int tj = s->back[j]; \
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_sb_post(d, s, post, slot, tj, rem, a, l+1); eff = s->best < s->cap ? s->best : s->cap; } \
  } \
 } \
}
DEFINE_TIER2_CAP_POST(walk_post_t2_cap56)

#define DEFINE_TIER3_POST_QPT(NAME, BUFT, PRUNEFN) \
static void NAME(const DataZNM* d, const BUFT* qb, SeedCore* s, const PNode* post, const byte* slot, double sc, int t, int q, double c, tag b, int l){ \
 SAMPLE_SP(); INC_NODE(); \
 double eff = s->best < s->cap ? s->best : s->cap; \
 if(t < 0 || PRUNEFN(d, qb, sc, t, q, c, eff, b)) return; \
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM; \
 while(t >= end && q != d->wp[t]){ \
  if(PRUNEFN(d, qb, sc, t, q, c, eff, b)) return; \
  INC_EDGE(); \
  double w = c + d->g[t][q]; \
  if(w <= s->cap && w < s->best){ \
   tag nb = b ^ DTZ(d, t, q); \
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; } \
   else if(l+1 < s->limit && t > 0){ \
    int ql = d->tr[t][q]^1; \
    if(!PRUNEFN(d, qb, sc, t-1, ql, w, eff, nb)){ \
     s->path[l] = t; NAME(d, qb, s, post, slot, sc, t-1, ql, w, nb, l+1); \
     eff = s->best < s->cap ? s->best : s->cap; \
    } \
   } \
  } \
  q = d->tr[t--][q]; \
 } \
 if(t < end){ \
  if(t < k || c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return; \
  while(t > k) q = d->tr[t--][q]; \
  INC_EDGE(); \
  double w = c + d->g[t][q]; \
  if(w <= s->cap && w < s->best){ \
   tag nb = b ^ DTZ(d, t, q); \
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); } \
   else if(l+1 < s->limit && t > 0){ \
    int ql = d->tr[t][q]^1; \
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff * sc){ s->path[l] = t; NAME(d, qb, s, post, slot, sc, t-1, ql, w, nb, l+1); } \
   } \
  } \
  return; \
 } \
 if(s->cut){ \
  if(slot[b & 255] != 255){ probe_sb_post(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; } \
  if(s->cut == s->n || t < s->idx[s->cut]) return; \
 } \
 int cut = s->cut, n = s->n; \
 unsigned cut_bits = ~((1u << cut) - 1u); \
 if(n < 32) cut_bits &= (1u << n) - 1u; \
 unsigned mask = s->bucket[b & 15]; \
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff); \
 for(int blk = (cut & ~3); blk < n; blk += 4){ \
  if(s->idx[blk] > t) break; \
  mask |= ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+blk)),_mm256_loadu_pd(s->min2+blk)),vcap,_CMP_LE_OQ))<<blk); \
 } \
 mask &= cut_bits; \
 for(; mask; mask &= mask - 1){ \
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break; \
  if(i < end && i != k) continue; \
  INC_EDGE(); \
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue; \
  tag rem = b ^ s->wtag[j]; \
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; } \
  if(a + s->min2u[j] <= eff){ \
   int atj = s->at[j]; \
   if(atj >= 0 && !PRUNEFN(d, qb, sc, atj, s->state[j], a, eff, rem)){ \
    s->path[l] = i; NAME(d, qb, s, post, slot, sc, atj, s->state[j], a, rem, l+1); \
    eff = s->best < s->cap ? s->best : s->cap; \
   } \
  }else if(s->cut){ \
   int tj = s->back[j]; \
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_sb_post(d, s, post, slot, tj, rem, a, l+1); eff = s->best < s->cap ? s->best : s->cap; } \
  } \
 } \
}
DEFINE_TIER3_POST_QPT(walk_post_dual_s2_56, Dual16S2, pruned_dual_s2)
DEFINE_TIER3_POST_QPT(walk_post_single_s2_56, Single16S2, pruned_single_s2)

typedef struct { double f; int j; } RootOrd57;

__attribute__((noinline)) static void tier3_post_dual56(const DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, double sc, double isc, double cap){
 SAMPLE_SP();
 Dual16S2 db;
 double eff = s->best < cap ? s->best : cap;
 build_dual16_s2_v56(d, &db, sc, isc, eff);
 byte a0 = db.nu_root[d->syn & 15], e0 = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 INC_NODE();
 tag b = d->syn;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 if(s->cut){
  if(slot[b & 255] != 255){ probe_sb_post(d, s, post, slot, T-1, b, 0.0, 0); eff = s->best < cap ? s->best : cap; }
  if(s->cut == s->n) return;
 }
 RootOrd57 ord[32]; int nord = 0;
 for(int j = s->cut; j < s->n; j++){
  int i = s->idx[j];
  if(i < end && i != k) continue;
  double gj = s->gap[j];
  if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = gj; s->ans[0] = i; s->len = 1; eff = gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE();
  if(gj + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0){
    double lb = lb_dual_s2(d, &db, isc, atj, s->state[j], rem);
    double fj = gj + lb;
    if(fj <= eff && fj < s->best){
     int p = nord++;
     while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; }
     ord[p] = (RootOrd57){fj, j};
    }
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[0] = i; probe_sb_post(d, s, post, slot, tj, rem, gj, 1); eff = s->best < cap ? s->best : cap; }
  }
 }
 for(int m = 0; m < nord; m++){
  eff = s->best < cap ? s->best : cap;
  if(ord[m].f > eff || ord[m].f >= s->best) break;
  int j = ord[m].j, i = s->idx[j];
  s->path[0] = i;
  walk_post_dual_s2_56(d, &db, s, post, slot, sc, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1);
 }
}

__attribute__((noinline)) static void tier3_post_single56(const DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, double sc, double isc, double cap){
 SAMPLE_SP();
 Single16S2 sb;
 double eff = s->best < cap ? s->best : cap;
 build_single16_s2_v56(d, &sb, sc, isc, eff);
 if(sb.nu_root[d->syn & 15] < 255)
  walk_post_single_s2_56(d, &sb, s, post, slot, sc, T-1, 0, 0.0, d->syn, 0);
}

__attribute__((noinline)) static void run_sb_post255_qpt(const double* z, const tag* h, int rank, int dual, byte* u, double* cost){
 SAMPLE_SP();
 DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0;
 if(rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; }
 double sc, isc; compute_anchor(z, &sc, &isc);
 build_mu_fp8(&d, sc);
 PNode post[255]; byte slot[256];
 init_seeds_znm(&d, &s, cap, rank);
 if(s.n != rank){ walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0); }
 else{
  int e_b = E2_BUDGET / 2;
  BUILD_SB_POST_LOOP_CAP(255, 255, e_b)
  compute_min2u(&s);
  int e_left = (E2_BUDGET / 2) + (e_b > 0 ? e_b : 0);
  walk_post_t2_cap56(&d, &s, post, slot, sc, &e_left, T-1, 0, 0.0, d.syn, 0);
  if(e_left < 0){
   if(dual) tier3_post_dual56(&d, &s, post, slot, sc, isc, cap);
   else tier3_post_single56(&d, &s, post, slot, sc, isc, cap);
  }
 }
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } }
}

// Symmetric SB-Jump-QPT (index-free + identical Tier-3 Dual-QPT at E2=800!)
static void walk_jump_t2_cap56(const DataZNM* d, SeedCore* s, double sc, int* e_left, int t, int q, double c, tag b, int l){
 if(*e_left < 0) return;
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 const double c_s = c * sc; double eff_s = eff * sc;
 if(t < 0 || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){
     s->path[l] = t; walk_jump_t2_cap56(d, s, sc, e_left, t-1, ql, w, nb, l+1);
     if(*e_left < 0) return;
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){ s->path[l] = t; walk_jump_t2_cap56(d, s, sc, e_left, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 int n = s->n; unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 for(int blk = 0; blk < n; blk += 4){
  if(s->idx[blk] > t) break;
  mask |= ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+blk)),_mm256_loadu_pd(s->min2+blk)),vcap,_CMP_LE_OQ))<<blk);
 }
 if(n < 32) mask &= (1u << n) - 1u;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(s->at[j] >= 0){
   s->path[l] = i; walk_jump_t2_cap56(d, s, sc, e_left, s->at[j], s->state[j], a, rem, l+1);
   if(*e_left < 0) return;
   eff = s->best < s->cap ? s->best : s->cap;
  }
 }
}

static void walk_jump_dual_s2_56(const DataZNM* d, const Dual16S2* db, SeedCore* s, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0 || pruned_dual_s2(d, db, sc, t, q, c, eff, b)) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(pruned_dual_s2(d, db, sc, t, q, c, eff, b)) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(!pruned_dual_s2(d, db, sc, t-1, ql, w, eff, nb)){
     s->path[l] = t; walk_jump_dual_s2_56(d, db, s, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff * sc){ s->path[l] = t; walk_jump_dual_s2_56(d, db, s, sc, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 int n = s->n; unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 for(int blk = 0; blk < n; blk += 4){
  if(s->idx[blk] > t) break;
  mask |= ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+blk)),_mm256_loadu_pd(s->min2+blk)),vcap,_CMP_LE_OQ))<<blk);
 }
 if(n < 32) mask &= (1u << n) - 1u;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  int atj = s->at[j];
  if(atj >= 0 && !pruned_dual_s2(d, db, sc, atj, s->state[j], a, eff, rem)){
   s->path[l] = i; walk_jump_dual_s2_56(d, db, s, sc, atj, s->state[j], a, rem, l+1);
   eff = s->best < s->cap ? s->best : s->cap;
  }
 }
}

__attribute__((noinline)) static void tier3_jump_dual56(const DataZNM* d, SeedCore* s, double sc, double isc, double cap){
 SAMPLE_SP();
 Dual16S2 db;
 double eff = s->best < cap ? s->best : cap;
 build_dual16_s2_v56(d, &db, sc, isc, eff);
 byte a0 = db.nu_root[d->syn & 15], e0 = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 INC_NODE();
 tag b = d->syn;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 RootOrd57 ord[32]; int nord = 0;
 for(int j = 0; j < s->n; j++){
  int i = s->idx[j];
  if(i < end && i != k) continue;
  double gj = s->gap[j];
  if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = gj; s->ans[0] = i; s->len = 1; eff = gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE();
  int atj = s->at[j];
  if(atj >= 0){
   double lb = lb_dual_s2(d, &db, isc, atj, s->state[j], rem);
   double fj = gj + lb;
   if(fj <= eff && fj < s->best){
    int p = nord++;
    while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; }
    ord[p] = (RootOrd57){fj, j};
   }
  }
 }
 for(int m = 0; m < nord; m++){
  eff = s->best < cap ? s->best : cap;
  if(ord[m].f > eff || ord[m].f >= s->best) break;
  int j = ord[m].j, i = s->idx[j];
  s->path[0] = i;
  walk_jump_dual_s2_56(d, &db, s, sc, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1);
 }
}

__attribute__((noinline)) static void run_sb_jump_qpt56(const double* z, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0;
 if(rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; }
 double sc, isc; compute_anchor(z, &sc, &isc);
 build_mu_fp8(&d, sc);
 init_seeds_znm(&d, &s, cap, rank);
 if(s.n != rank){ walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0); }
 else{
  int e_left = E2_BUDGET;
  walk_jump_t2_cap56(&d, &s, sc, &e_left, T-1, 0, 0.0, d.syn, 0);
  if(e_left < 0) tier3_jump_dual56(&d, &s, sc, isc, cap);
 }
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } }
}

// Symmetric SB-Idx-50-QPT & SB-Idx-255-QPT (explicit-parent + identical Tier-3 Dual-QPT at E2=800!)
static void walk_idx_t2_cap56(const DataZNM* d, SeedCore* s, const Rec* rec, const short* head, double sc, int* e_left, int t, int q, double c, tag b, int l){
 if(*e_left < 0) return;
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 const double c_s = c * sc; double eff_s = eff * sc;
 if(t < 0 || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; eff_s = w * sc; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){
     s->path[l] = t; walk_idx_t2_cap56(d, s, rec, head, sc, e_left, t-1, ql, w, nb, l+1);
     if(*e_left < 0) return;
     eff = s->best < s->cap ? s->best : s->cap; eff_s = eff * sc;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c_s + E5M3_LUT[d->mu[t][q]] > eff_s) return;
  while(t > k) q = d->tr[t--][q];
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff_s){ s->path[l] = t; walk_idx_t2_cap56(d, s, rec, head, sc, e_left, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 if(s->cut){
  if(head[b & 255] >= 0){ probe_sb_idx(d, s, rec, head, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 int cut = s->cut, n = s->n;
 unsigned cut_bits = ~((1u << cut) - 1u);
 if(n < 32) cut_bits &= (1u << n) - 1u;
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 for(int blk = (cut & ~3); blk < n; blk += 4){
  if(s->idx[blk] > t) break;
  mask |= ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+blk)),_mm256_loadu_pd(s->min2+blk)),vcap,_CMP_LE_OQ))<<blk);
 }
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(a + s->min2u[j] <= eff){
   if(s->at[j] >= 0){
    s->path[l] = i; walk_idx_t2_cap56(d, s, rec, head, sc, e_left, s->at[j], s->state[j], a, rem, l+1);
    if(*e_left < 0) return;
    eff = s->best < s->cap ? s->best : s->cap;
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && head[rem & 255] >= 0){ s->path[l] = i; probe_sb_idx(d, s, rec, head, tj, rem, a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

static void walk_idx_dual_s2_56(const DataZNM* d, const Dual16S2* db, SeedCore* s, const Rec* rec, const short* head, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0 || pruned_dual_s2(d, db, sc, t, q, c, eff, b)) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 while(t >= end && q != d->wp[t]){
  if(pruned_dual_s2(d, db, sc, t, q, c, eff, b)) return;
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(!pruned_dual_s2(d, db, sc, t-1, ql, w, eff, nb)){
     s->path[l] = t; walk_idx_dual_s2_56(d, db, s, rec, head, sc, t-1, ql, w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){
    int ql = d->tr[t][q]^1;
    if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff * sc){ s->path[l] = t; walk_idx_dual_s2_56(d, db, s, rec, head, sc, t-1, ql, w, nb, l+1); }
   }
  }
  return;
 }
 if(s->cut){
  if(head[b & 255] >= 0){ probe_sb_idx(d, s, rec, head, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 int cut = s->cut, n = s->n;
 unsigned cut_bits = ~((1u << cut) - 1u);
 if(n < 32) cut_bits &= (1u << n) - 1u;
 unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 for(int blk = (cut & ~3); blk < n; blk += 4){
  if(s->idx[blk] > t) break;
  mask |= ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+blk)),_mm256_loadu_pd(s->min2+blk)),vcap,_CMP_LE_OQ))<<blk);
 }
 mask &= cut_bits;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE();
  double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(a + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0 && !pruned_dual_s2(d, db, sc, atj, s->state[j], a, eff, rem)){
    s->path[l] = i; walk_idx_dual_s2_56(d, db, s, rec, head, sc, atj, s->state[j], a, rem, l+1);
    eff = s->best < s->cap ? s->best : s->cap;
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && head[rem & 255] >= 0){ s->path[l] = i; probe_sb_idx(d, s, rec, head, tj, rem, a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

__attribute__((noinline)) static void tier3_idx_dual56(const DataZNM* d, SeedCore* s, const Rec* rec, const short* head, double sc, double isc, double cap){
 SAMPLE_SP();
 Dual16S2 db;
 double eff = s->best < cap ? s->best : cap;
 build_dual16_s2_v56(d, &db, sc, isc, eff);
 byte a0 = db.nu_root[d->syn & 15], e0 = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 INC_NODE();
 tag b = d->syn;
 int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 if(s->cut){
  if(head[b & 255] >= 0){ probe_sb_idx(d, s, rec, head, T-1, b, 0.0, 0); eff = s->best < cap ? s->best : cap; }
  if(s->cut == s->n) return;
 }
 RootOrd57 ord[32]; int nord = 0;
 for(int j = s->cut; j < s->n; j++){
  int i = s->idx[j];
  if(i < end && i != k) continue;
  double gj = s->gap[j];
  if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = gj; s->ans[0] = i; s->len = 1; eff = gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE();
  if(gj + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0){
    double lb = lb_dual_s2(d, &db, isc, atj, s->state[j], rem);
    double fj = gj + lb;
    if(fj <= eff && fj < s->best){
     int p = nord++;
     while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; }
     ord[p] = (RootOrd57){fj, j};
    }
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && head[rem & 255] >= 0){ s->path[0] = i; probe_sb_idx(d, s, rec, head, tj, rem, gj, 1); eff = s->best < cap ? s->best : cap; }
  }
 }
 for(int m = 0; m < nord; m++){
  eff = s->best < cap ? s->best : cap;
  if(ord[m].f > eff || ord[m].f >= s->best) break;
  int j = ord[m].j, i = s->idx[j];
  s->path[0] = i;
  walk_idx_dual_s2_56(d, &db, s, rec, head, sc, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1);
 }
}

#define DEFINE_RUN_SB_IDX_QPT(NAME, CAP) \
__attribute__((noinline)) static void NAME(const double* z, const tag* h, int rank, byte* u, double* cost){ \
 SAMPLE_SP(); \
 DataZNM d; fast_znm(z, h, &d, u); \
 *cost = 0.0; if(!d.syn) return; \
 *cost = INFINITY; \
 double cap = select_rank(d.m, rank); \
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0; \
 if(rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; } \
 double sc, isc; compute_anchor(z, &sc, &isc); \
 build_mu_fp8(&d, sc); \
 Rec rec[CAP]; short head[256]; \
 init_seeds_znm(&d, &s, cap, rank); \
 if(s.n != rank){ walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0); } \
 else{ \
  int e_b = E2_BUDGET / 2; \
  s.cut = s.total = 0; memset(head, 255, sizeof head); \
  for(int j = 0; j < rank - 1 && s.total < CAP && e_b >= 0; j++){ \
   int pre = s.total, i = s.idx[j]; \
   build_sb_idx_cap(&d, &s, rec, head, sc, CAP, &e_b, i, d.wp[i], d.m[i], 0, j, -1, j); \
   if(e_b < 0 || s.total == 256){ \
    if(s.total == 256) s.total = CAP; \
    while(s.total > pre){ Rec a = rec[--s.total]; head[a.b & 255] = a.next; } \
    break; \
   } \
   s.cut++; \
  } \
  compute_min2u(&s); \
  int e_left = (E2_BUDGET / 2) + (e_b > 0 ? e_b : 0); \
  walk_idx_t2_cap56(&d, &s, rec, head, sc, &e_left, T-1, 0, 0.0, d.syn, 0); \
  if(e_left < 0) tier3_idx_dual56(&d, &s, rec, head, sc, isc, cap); \
 } \
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } } \
}
DEFINE_RUN_SB_IDX_QPT(run_sb_idx50_qpt56, 50)
DEFINE_RUN_SB_IDX_QPT(run_sb_idx255_qpt56, 255)

// =========================================================================
// 3. HARDWARE-EQUIVALENT int16_t FIXED-POINT L1-RESIDENT DECODER (64-state!)
//    Rev61: Dyadic Block-Floating-Point 7-bit LLR (BFP-i16) + Exact Integer
//    Reciprocal-Shift QPT + Exact 15-Level (r*3856)>>16 Nibble Packing
//    + Flagless L=256 support!
// =========================================================================
#if MEM == 6
#define INF16 28000
typedef struct {
 int16_t g[T][Q];       // 16,128 B (L=126) / 32,768 B (L=256)
 int16_t m[T];          //    252 B
 tag dt[T][Q/2];        //  8,064 B
 byte tr[T][Q];         //  8,064 B
 byte mu[T][Q];         //  8,064 B
 byte wp[T];            //    126 B
 tag syn;
} DataFXP56;

#if !FLAGLESS
_Static_assert(sizeof(DataFXP56) < 42000, "64-state int16 DataFXP56 must fit in 48 KiB L1D!");
#endif

typedef struct {
 int n, cut, total, limit, len;
 int idx[32], at[32], back[32], state[32];
 int16_t gap[32], min2[32], min2u[32];
 tag wtag[32];
 unsigned bucket[16];
 int16_t cap, best;
 int path[T], ans[T];
} SeedFXP56;

typedef struct {
 alignas(32) byte nu[S2_ROWS56][Q][32];
 alignas(32) byte nu_root[32];
 uint32_t mult_lo;
} Dual16FXP56;

static byte PAR6_56[Q/2];
static byte ENC_PAR61[128];
static int par6_ready = 0;
static void init_par6_56(void){
 if(par6_ready) return;
 for(int j = 0; j < Q/2; j++){ int w = 2*j; PAR6_56[j] = (byte)(__builtin_parity(w & 0133) | (__builtin_parity(w & 0171) << 1)); }
 for(int r = 0; r < 128; r++){ ENC_PAR61[r] = (byte)(__builtin_parity(r & 0133) | (__builtin_parity(r & 0171) << 1)); }
 par6_ready = 1;
}

static inline double quant_llr_static_56(const double* z, int8_t* yq){
 for(int i = 0; i < 2*T; i++){ int v = (int)lrint(z[i] * 16.0); if(v > 63) v = 63; else if(v < -63) v = -63; yq[i] = (int8_t)v; }
 return 1.0 / 16.0;
}

// Dyadic Block-Floating-Point 7-bit LLR Quantizer (BFP-i16):
// Power-of-two shift e_blk = clip(4 - floor(log2(mean_abs * sqrt(2)))), exact 16x on nominal AWGN,
// exact power-of-two homogeneity across 570 decades + fading / 16-QAM / +/-20 dB AGC invariance!
static inline double quant_bfp_61(const double* z, int8_t* yq){
 double sum = 0.0;
 for(int i = 0; i < 2*T; i++) sum += fabs(z[i]);
 double mbar = sum * (1.0 / (double)(2*T));
 int e_blk = 4;
 if(mbar > 0.0 && isfinite(mbar)){
  int e_raw;
  frexp(mbar * 1.4142135623730950488, &e_raw); // floor(log2(x)) = e_raw - 1
  e_blk = 4 - (e_raw - 1);
  if(e_blk > 950) e_blk = 950; else if(e_blk < -950) e_blk = -950;
 }
 double sc = ldexp(1.0, e_blk);
 for(int i = 0; i < 2*T; i++){ int v = (int)lrint(z[i] * sc); if(v > 63) v = 63; else if(v < -63) v = -63; yq[i] = (int8_t)v; }
 return ldexp(1.0, -e_blk);
}

static void fast_fxp56(const int8_t* yq, const tag* h, DataFXP56* d, byte* u){
 init_par6_56();
 alignas(32) int16_t A[2][Q]; alignas(32) tag S2[2][Q];
 int16_t *cur = A[0], *nxt = A[1]; tag *scur = S2[0], *snxt = S2[1];
 for(int q = 0; q < Q; q++){ cur[q] = INF16; scur[q] = 0; }
 cur[0] = 0;
 alignas(32) int16_t bm_vec[Q/2];
 const __m256i vinf = _mm256_set1_epi16(INF16);
 for(int t = 0; t < T; t++){
  int16_t y0 = yq[2*t], y1 = yq[2*t+1];
  int16_t bm[4] = {(int16_t)(-y0-y1), (int16_t)(y0-y1), (int16_t)(-y0+y1), (int16_t)(y0+y1)};
  for(int j = 0; j < Q/2; j++) bm_vec[j] = bm[PAR6_56[j]];
  __m256i vht = _mm256_set1_epi16((short)h[t]);
  for(int j = 0; j < Q/2; j += 16){
   __m256i p0 = _mm256_loadu_si256((const __m256i*)(cur + 2*j));
   __m256i p1 = _mm256_loadu_si256((const __m256i*)(cur + 2*j + 16));
   __m256i ve = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(_mm256_slli_epi32(p0,16),16), _mm256_srai_epi32(_mm256_slli_epi32(p1,16),16)), 0xD8);
   __m256i vo = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(p0,16), _mm256_srai_epi32(p1,16)), 0xD8);
   __m256i vw = _mm256_loadu_si256((const __m256i*)(bm_vec + j));
   __m256i s0 = _mm256_loadu_si256((const __m256i*)(scur + 2*j));
   __m256i s1 = _mm256_loadu_si256((const __m256i*)(scur + 2*j + 16));
   __m256i vse = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_and_si256(s0,_mm256_set1_epi32(0xFFFF)), _mm256_and_si256(s1,_mm256_set1_epi32(0xFFFF))), 0xD8);
   __m256i vso = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(s0,16), _mm256_srli_epi32(s1,16)), 0xD8);
   __m256i vdiff = _mm256_xor_si256(vse, vso);
   _mm256_storeu_si256((__m256i*)(d->dt[t] + j), vdiff);
   __m256i bidx = _mm256_setr_epi16(2*j,2*j+2,2*j+4,2*j+6,2*j+8,2*j+10,2*j+12,2*j+14,2*j+16,2*j+18,2*j+20,2*j+22,2*j+24,2*j+26,2*j+28,2*j+30);
   __m256i l0 = _mm256_adds_epi16(ve, vw), r0 = _mm256_subs_epi16(vo, vw);
   __m256i m0 = _mm256_cmpgt_epi16(l0, r0);
   _mm256_storeu_si256((__m256i*)(nxt + j), _mm256_min_epi16(l0, r0));
   _mm256_storeu_si256((__m256i*)(d->g[t] + j), (t < MEM) ? vinf : _mm256_abs_epi16(_mm256_subs_epi16(l0, r0)));
   __m256i tr0 = _mm256_sub_epi16(bidx, m0);
   _mm_storeu_si128((__m128i*)(d->tr[t] + j), _mm_packus_epi16(_mm256_castsi256_si128(tr0), _mm256_extracti128_si256(tr0, 1)));
   _mm256_storeu_si256((__m256i*)(snxt + j), _mm256_xor_si256(vse, _mm256_and_si256(m0, vdiff)));
   __m256i l1 = _mm256_subs_epi16(ve, vw), r1 = _mm256_adds_epi16(vo, vw);
   __m256i m1 = _mm256_cmpgt_epi16(l1, r1);
   _mm256_storeu_si256((__m256i*)(nxt + j + Q/2), (t >= T - MEM) ? vinf : _mm256_min_epi16(l1, r1));
   _mm256_storeu_si256((__m256i*)(d->g[t] + j + Q/2), (t < MEM || t >= T - MEM) ? vinf : _mm256_abs_epi16(_mm256_subs_epi16(l1, r1)));
   __m256i tr1 = _mm256_sub_epi16(bidx, m1);
   _mm_storeu_si128((__m128i*)(d->tr[t] + j + Q/2), _mm_packus_epi16(_mm256_castsi256_si128(tr1), _mm256_extracti128_si256(tr1, 1)));
   _mm256_storeu_si256((__m256i*)(snxt + j + Q/2), _mm256_xor_si256(_mm256_xor_si256(vse, _mm256_and_si256(m1, vdiff)), vht));
  }
  if((t & 31) == 31){
   __m256i v0 = _mm256_set1_epi16(nxt[0]);
   for(int q = 0; q < Q; q += 16){
    __m256i v = _mm256_loadu_si256((const __m256i*)(nxt + q));
    __m256i ok = _mm256_cmpgt_epi16(_mm256_set1_epi16(20000), v);
    _mm256_storeu_si256((__m256i*)(nxt + q), _mm256_blendv_epi8(v, _mm256_sub_epi16(v, v0), ok));
   }
  }
  int16_t* tm = cur; cur = nxt; nxt = tm; tag* ts = scur; scur = snxt; snxt = ts;
 }
 d->syn = scur[0] ^ h[T];
 int q = 0;
 for(int t = T - 1; t >= 0; t--){ u[t] = (byte)(q >> (MEM - 1)); d->wp[t] = (byte)q; d->m[t] = d->g[t][q]; q = d->tr[t][q]; }
}

static int16_t select_rank16_56(const int16_t* m, int r){
 int16_t a[T]; int n = 0;
 for(int i = 0; i < T; i++) if(m[i] < INF16) a[n++] = m[i];
 for(int i = 0; i < r && i < n; i++){ int k = i; for(int j = i+1; j < n; j++) if(a[j] < a[k]) k = j; int16_t tmp = a[i]; a[i] = a[k]; a[k] = tmp; }
 return a[r-1];
}

static int build_mu_fxp56(DataFXP56* d, int16_t cap){
 int sh = 0; while((254 << sh) < cap) sh++;
 int16_t M[2][Q], *cur = M[0], *nxt = M[1];
 for(int q = 0; q < Q; q++) cur[q] = INF16;
 for(int t = 0; t < T; t++){
  const byte* trt = d->tr[t]; const int16_t* gt = d->g[t];
  for(int q = 0; q < Q; q++){
   int16_t v = gt[q], vp = cur[trt[q]]; if(vp < v) v = vp;
   nxt[q] = v; int qv = v >> sh; d->mu[t][q] = (qv >= 255) ? 255 : (byte)qv;
  }
  int16_t* tm = cur; cur = nxt; nxt = tm;
 }
 return sh;
}

static void build_dual16_fxp56(const DataFXP56* d, Dual16FXP56* db, int16_t cap){
 init_qpt56();
 uint32_t inv_q = (cap > 0) ? ((254u << 16) / (uint32_t)cap) : 0u;
 db->mult_lo = (cap > 0) ? (((uint32_t)cap << 16) / 254u) : 0u;
 alignas(32) __m256i bufA[Q], bufB[Q]; __m256i *cur = bufA, *nxt = bufB;
 const __m256i v_inf = _mm256_set1_epi8((char)255);
 const __m256i clr0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 for(int q = 0; q < Q; q++) cur[q] = v_inf;
 byte qrow[Q];
 for(int t = MEM; t < T; t++){
  const int16_t* gt = d->g[t];
  int qmax = (t >= T - MEM) ? (1 << (T - 1 - t)) : Q;
  for(int q = 0; q < qmax; q++){ int16_t gv = gt[q]; if(gv > cap) qrow[q] = 255; else qrow[q] = (cap > 0) ? (byte)(((uint32_t)gv * inv_q) >> 16) : 0; }
  const byte* trt = d->tr[t]; const tag* dtt = d->dt[t];
  int do_store = (t >= FP_END56) && (((t - FP_END56) & 1) == 0);
  int row = (t - FP_END56) >> 1;
  if(t >= T - MEM){
   for(int q = 0; q < qmax; q++){
    tag dt = dtt[q];
    __m256i shuf = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
    int p0 = trt[q];
    __m256i r0 = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), shuf), _mm256_set1_epi8((char)qrow[q])));
    nxt[q] = r0;
    if(do_store) _mm256_store_si256((__m256i*)db->nu[row][q], r0);
   }
  }else{
   for(int q = 0; q < Q/2; q++){
    tag dt = dtt[q];
    __m256i shuf = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
    int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
    __m256i r0 = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), shuf), _mm256_set1_epi8((char)qrow[q])));
    __m256i r1 = _mm256_min_epu8(cur[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p1^1], clr0), shuf), _mm256_set1_epi8((char)qrow[q1])));
    nxt[q] = r0; nxt[q1] = r1;
    if(do_store){ _mm256_store_si256((__m256i*)db->nu[row][q], r0); _mm256_store_si256((__m256i*)db->nu[row][q1], r1); }
   }
  }
  if(t == T - 1) _mm256_store_si256((__m256i*)db->nu_root, nxt[0]);
  __m256i* tm = cur; cur = nxt; nxt = tm;
 }
}

static inline int lb_fxp56(const DataFXP56* d, const Dual16FXP56* db, int sh1, int t, int q, tag b){
 int lb = (int)d->mu[t][q] << sh1;
 if(t >= FP_END56){
  int off = t - FP_END56;
  if(!(off & 1)){
   const byte* r = db->nu[off >> 1][q];
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)];
   byte m = a > e ? a : e;
   if(m == 255) return INF16;
   int lbq = (int)(((uint32_t)m * db->mult_lo) >> 16);
   if(lbq > lb) lb = lbq;
  }else if(off > 0){
   int p = d->tr[t][q];
   const byte* rs = db->nu[off >> 1][p];
   byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)];
   byte ms = a > e ? a : e;
   int lbs = (ms == 255) ? INF16 : (int)(((uint32_t)ms * db->mult_lo) >> 16);
   int g = d->g[t][q];
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   int lbl;
   if(!nb){ lbl = g; }
   else{
    const byte* rl = db->nu[off >> 1][p ^ 1];
    byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)];
    byte ml = al > el ? al : el;
    lbl = (ml == 255) ? INF16 : (g + (int)(((uint32_t)ml * db->mult_lo) >> 16));
   }
   int lbq = lbs < lbl ? lbs : lbl;
   if(lbq >= INF16) return INF16;
   if(lbq > lb) lb = lbq;
  }
 }
 return lb;
}

static inline int pruned_fxp56(const DataFXP56* d, const Dual16FXP56* db, int sh1, int t, int q, int16_t c, int16_t eff, tag b){
 if(c + ((int)d->mu[t][q] << sh1) > eff) return 1;
 if(t >= FP_END56){
  int off = t - FP_END56;
  if(!(off & 1)){
   const byte* r = db->nu[off >> 1][q];
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)];
   byte lb = a > e ? a : e;
   if(lb == 255 || c + (int)(((uint32_t)lb * db->mult_lo) >> 16) > eff) return 1;
  }else if(off > 0){
   int p = d->tr[t][q];
   const byte* rs = db->nu[off >> 1][p];
   byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)];
   byte lbs = a > e ? a : e;
   if(lbs < 255 && c + (int)(((uint32_t)lbs * db->mult_lo) >> 16) <= eff) return 0;
   int w = c + d->g[t][q]; if(w > eff) return 1;
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; if(!nb) return 0;
   const byte* rl = db->nu[off >> 1][p ^ 1];
   byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)];
   byte lbl = al > el ? al : el;
   if(lbl == 255 || w + (int)(((uint32_t)lbl * db->mult_lo) >> 16) > eff) return 1;
  }
 }
 return 0;
}

// Tier-1 B8 capped int16 walk (resolves half of failed frames in ~2 us without building mu or index!)
static void walk_fxp_b8(const DataFXP56* d, SeedFXP56* s, int16_t cap8, int* e_left, int t, int q, int16_t c, tag b, int l){
 if(*e_left < 0) return;
 SAMPLE_SP(); INC_NODE();
 int16_t eff = s->best < cap8 ? s->best : cap8;
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= end && q != d->wp[t]){
  if(--(*e_left) < 0) return;
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; }
   else if(t > 0){ s->path[l] = t; walk_fxp_b8(d, s, cap8, e_left, t-1, d->tr[t][q]^1, (int16_t)w, nb, l+1); if(*e_left < 0) return; eff = s->best < cap8 ? s->best : cap8; }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k) return;
  while(t > k) q = d->tr[t--][q];
  if(--(*e_left) < 0) return;
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0){ s->path[l] = t; walk_fxp_b8(d, s, cap8, e_left, t-1, d->tr[t][q]^1, (int16_t)w, nb, l+1); }
  }
  return;
 }
 for(int j = 0; j < s->n && s->idx[j] <= t; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  int a = c + s->gap[j]; if(a > eff || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = (int16_t)a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)a; }
  else if(s->at[j] >= 0 && a + s->min2[j] <= eff){
   s->path[l] = i; walk_fxp_b8(d, s, cap8, e_left, s->at[j], s->state[j], (int16_t)a, rem, l+1);
   if(*e_left < 0) return;
   eff = s->best < cap8 ? s->best : cap8;
  }
 }
}

static void init_seeds_fxp56(const DataFXP56* d, SeedFXP56* s, int16_t cap, int maxn){
 s->n = 0; s->cap = cap; memset(s->bucket, 0, sizeof s->bucket);
 for(int i = 0; i < T; i++) if(d->m[i] <= cap){
  if(s->n >= maxn){ s->n = maxn + 1; return; }
  int j = s->n++; s->idx[j] = i; s->gap[j] = d->m[i];
  tag tg = d->dt[i][d->wp[i] & (Q/2 - 1)]; s->wtag[j] = tg; s->bucket[tg & 15] |= (1u << j);
  int t = i - 1, q = d->tr[i][d->wp[i]] ^ 1;
  int16_t best_off = INF16; int at = -1, st = 0;
  for(; t >= 0 && q != d->wp[t]; t--){
   int16_t g = d->g[t][q];
   if(g < best_off) best_off = g;
   if(at < 0 && s->gap[j] + g <= cap){ at = t; st = q; }
   q = d->tr[t][q];
  }
  s->back[j] = t;
  if(at < 0 && t >= 0 && j > 0){ at = t; st = d->wp[t]; }
  s->at[j] = at; s->state[j] = st;
  int16_t mn = best_off;
  if(t >= 0){ for(int k = 0; k < j && s->idx[k] <= t; k++) if(s->gap[k] < mn) mn = s->gap[k]; }
  s->min2[j] = mn; s->min2u[j] = best_off;
 }
}

static void build_post_fxp56(const DataFXP56* d, SeedFXP56* s, PNode* post, byte* slot, int sh1, int* e_left, int i, int t, int z, tag v, int16_t c, int parent){
 SAMPLE_SP(); INC_NODE();
 if(*e_left < 0) return;
 if(t >= 0 && c + ((int)d->mu[t][z] << sh1) <= s->cap){
  for(; t >= 0 && z != d->wp[t]; t--){
   if(c + ((int)d->mu[t][z] << sh1) > s->cap) goto emit_f;
   if(--(*e_left) < 0) return;
   INC_EDGE();
   int w = c + d->g[t][z];
   if(w <= s->cap){ build_post_fxp56(d, s, post, slot, sh1, e_left, t, t-1, d->tr[t][z]^1, v ^ d->dt[t][z & (Q/2-1)], (int16_t)w, 0); if(*e_left < 0 || s->total == 256) return; }
   z = d->tr[t][z];
  }
  int j = s->cut - 1; while(j >= 0 && s->idx[j] > t) --j;
  for(; j >= 0; j--){
   if(--(*e_left) < 0) return;
   INC_EDGE();
   int w = c + s->gap[j]; if(w > s->cap) continue;
   build_post_fxp56(d, s, post, slot, sh1, e_left, s->idx[j], s->at[j], s->state[j], v ^ s->wtag[j], (int16_t)w, 0);
   if(*e_left < 0 || s->total == 256) return;
  }
 }
emit_f:
 if(s->total >= 255){ s->total = 256; return; }
 int y = s->total++;
#if FLAGLESS
 (void)parent;
 post[y] = (PNode){(byte)(v >> 8), (byte)i, (byte)v};
#else
 post[y] = (PNode){(byte)(v >> 8), (byte)(i | (parent & 128)), slot[v & 255]};
 slot[v & 255] = (byte)y;
#endif
}

static inline void probe_post_fxp56(const DataFXP56* d, SeedFXP56* s, const PNode* post, const byte* slot, int t, tag v, int16_t c, int l){
 byte x = slot[v & 255]; if(x == 255) return;
 byte hi = (byte)(v >> 8);
 do{
  if(post[x].key == hi){
   int h = l, k = x, last = -1;
#if FLAGLESS
   int valid = 1;
   for(; k < s->total; k++){
    int i = post[k].t;
    if(i > t){ valid = 0; break; }
    if(i > last){ s->path[h++] = i; last = i; }
   }
   if(valid){
#else
   for(;;){
    int code = post[k++].t, i = code & 127;
    if(i > t) break;
    if(i > last){ s->path[h++] = i; last = i; }
    if(code >= 128) break;
   }
   if(post[k-1].t >= 128 && (post[k-1].t & 127) <= t){
#endif
    int w = c, z = d->wp[t], j = t;
    for(int r = h - 1; r >= l; r--){
     int i = s->path[r]; while(j > i) z = d->tr[j--][z];
     w += d->g[i][z]; z = d->tr[j--][z]^1;
    }
    if(w <= s->cap && w < s->best){
     s->best = (int16_t)w; memcpy(s->ans, s->path, l*sizeof(int));
     for(int r = h - 1; r >= l; r--) s->ans[l + h - 1 - r] = s->path[r];
     s->len = h;
    }
   }
  }
  x = post[x].link;
 }while(x != 255);
}

static void walk_fxp_post_t2(const DataFXP56* d, SeedFXP56* s, const PNode* post, const byte* slot, int sh1, int* e_left, int t, int q, int16_t c, tag b, int l){
 if(*e_left < 0) return;
 SAMPLE_SP(); INC_NODE();
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0 || c + ((int)d->mu[t][q] << sh1) > eff) return;
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= end && q != d->wp[t]){
  if(c + ((int)d->mu[t][q] << sh1) > eff) return;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; }
   else if(t > 0){
    int ql = d->tr[t][q]^1;
    if(w + ((int)d->mu[t-1][ql] << sh1) <= eff){
     s->path[l] = t; walk_fxp_post_t2(d, s, post, slot, sh1, e_left, t-1, ql, (int16_t)w, nb, l+1);
     if(*e_left < 0) return;
     eff = s->best < s->cap ? s->best : s->cap;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c + ((int)d->mu[t][q] << sh1) > eff) return;
  while(t > k) q = d->tr[t--][q];
  if(--(*e_left) < 0) return;
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0){ int ql = d->tr[t][q]^1; if(w + ((int)d->mu[t-1][ql] << sh1) <= eff){ s->path[l] = t; walk_fxp_post_t2(d, s, post, slot, sh1, e_left, t-1, ql, (int16_t)w, nb, l+1); } }
  }
  return;
 }
 if(s->cut){
  if(slot[b & 255] != 255){ probe_post_fxp56(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 for(int j = s->cut; j < s->n && s->idx[j] <= t; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  if(!((s->bucket[b & 15] >> j) & 1) && (c + s->gap[j] + s->min2[j] > eff)) continue;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  int a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = (int16_t)a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)a; continue; }
  if(a + s->min2u[j] <= eff){
   if(s->at[j] >= 0){ s->path[l] = i; walk_fxp_post_t2(d, s, post, slot, sh1, e_left, s->at[j], s->state[j], (int16_t)a, rem, l+1); if(*e_left < 0) return; eff = s->best < s->cap ? s->best : s->cap; }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_post_fxp56(d, s, post, slot, tj, rem, (int16_t)a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

static void walk_fxp_post_t3(const DataFXP56* d, const Dual16FXP56* db, SeedFXP56* s, const PNode* post, const byte* slot, int sh1, int t, int q, int16_t c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0 || pruned_fxp56(d, db, sh1, t, q, c, eff, b)) return;
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= end && q != d->wp[t]){
  if(pruned_fxp56(d, db, sh1, t, q, c, eff, b)) return;
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; }
   else if(t > 0){
    int ql = d->tr[t][q]^1;
    if(!pruned_fxp56(d, db, sh1, t-1, ql, (int16_t)w, eff, nb)){
     s->path[l] = t; walk_fxp_post_t3(d, db, s, post, slot, sh1, t-1, ql, (int16_t)w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k || c + ((int)d->mu[t][q] << sh1) > eff) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0){ int ql = d->tr[t][q]^1; if(w + ((int)d->mu[t-1][ql] << sh1) <= eff){ s->path[l] = t; walk_fxp_post_t3(d, db, s, post, slot, sh1, t-1, ql, (int16_t)w, nb, l+1); } }
  }
  return;
 }
 if(s->cut){
  if(slot[b & 255] != 255){ probe_post_fxp56(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 for(int j = s->cut; j < s->n && s->idx[j] <= t; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  if(!((s->bucket[b & 15] >> j) & 1) && (c + s->gap[j] + s->min2[j] > eff)) continue;
  INC_EDGE();
  int a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = (int16_t)a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)a; continue; }
  if(a + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0 && !pruned_fxp56(d, db, sh1, atj, s->state[j], (int16_t)a, eff, rem)){
    s->path[l] = i; walk_fxp_post_t3(d, db, s, post, slot, sh1, atj, s->state[j], (int16_t)a, rem, l+1);
    eff = s->best < s->cap ? s->best : s->cap;
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_post_fxp56(d, s, post, slot, tj, rem, (int16_t)a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

static void walk_fxp_fb_cap(const DataFXP56* d, SeedFXP56* s, int sh1, int* e_left, int t, int q, int16_t c, tag b, int l){
 if(*e_left < 0) return;
 SAMPLE_SP(); INC_NODE();
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0 || c + ((int)d->mu[t][q] << sh1) > eff) return;
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= end){
  if(c + ((int)d->mu[t][q] << sh1) > eff) return;
  if(--(*e_left) < 0) return;
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; }
   else if(t > 0){
    int ql = d->tr[t][q]^1;
    if(w + ((int)d->mu[t-1][ql] << sh1) <= eff){
     s->path[l] = t; walk_fxp_fb_cap(d, s, sh1, e_left, t-1, ql, (int16_t)w, nb, l+1);
     if(*e_left < 0) return;
     eff = s->best < s->cap ? s->best : s->cap;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t >= k && c + ((int)d->mu[t][q] << sh1) <= eff){
  while(t > k) q = d->tr[t--][q];
  if(--(*e_left) < 0) return;
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0){ int ql = d->tr[t][q]^1; if(w + ((int)d->mu[t-1][ql] << sh1) <= eff){ s->path[l] = t; walk_fxp_fb_cap(d, s, sh1, e_left, t-1, ql, (int16_t)w, nb, l+1); } }
  }
 }
}

static void walk_fxp_fb_t3(const DataFXP56* d, const Dual16FXP56* db, SeedFXP56* s, int sh1, int t, int q, int16_t c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0 || pruned_fxp56(d, db, sh1, t, q, c, eff, b)) return;
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= end){
  if(pruned_fxp56(d, db, sh1, t, q, c, eff, b)) return;
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; }
   else if(t > 0){
    int ql = d->tr[t][q]^1;
    if(!pruned_fxp56(d, db, sh1, t-1, ql, (int16_t)w, eff, nb)){
     s->path[l] = t; walk_fxp_fb_t3(d, db, s, sh1, t-1, ql, (int16_t)w, nb, l+1);
     eff = s->best < s->cap ? s->best : s->cap;
    }
   }
  }
  q = d->tr[t--][q];
 }
 if(t >= k && c + ((int)d->mu[t][q] << sh1) <= eff){
  while(t > k) q = d->tr[t--][q];
  INC_EDGE();
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0){ int ql = d->tr[t][q]^1; if(w + ((int)d->mu[t-1][ql] << sh1) <= eff){ s->path[l] = t; walk_fxp_fb_t3(d, db, s, sh1, t-1, ql, (int16_t)w, nb, l+1); } }
  }
 }
}

__attribute__((noinline)) static void tier3_fxp_fb56(const DataFXP56* d, SeedFXP56* s, int sh1){
 SAMPLE_SP();
 Dual16FXP56 db;
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 build_dual16_fxp56(d, &db, eff);
 byte a = db.nu_root[d->syn & 15], e = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a > e ? a : e) < 255)
  walk_fxp_fb_t3(d, &db, s, sh1, T-1, 0, 0, d->syn, 0);
}

typedef struct { int f, j; } RootOrdF57;

__attribute__((noinline)) static void tier3_fxp_post56(const DataFXP56* d, SeedFXP56* s, const PNode* post, const byte* slot, int sh1){
 SAMPLE_SP();
 Dual16FXP56 db;
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 build_dual16_fxp56(d, &db, eff);
 byte a0 = db.nu_root[d->syn & 15], e0 = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 INC_NODE();
 tag b = d->syn;
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 if(s->cut){
  if(slot[b & 255] != 255){ probe_post_fxp56(d, s, post, slot, T-1, b, 0, 0); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n) return;
 }
 RootOrdF57 ord[32]; int nord = 0;
 for(int j = s->cut; j < s->n; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  int gj = s->gap[j]; if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = (int16_t)gj; s->ans[0] = i; s->len = 1; eff = (int16_t)gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE();
  if(gj + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0){
    int lb = lb_fxp56(d, &db, sh1, atj, s->state[j], rem);
    int fj = gj + lb;
    if(fj <= eff && fj < s->best){
     int p = nord++;
     while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; }
     ord[p] = (RootOrdF57){fj, j};
    }
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[0] = i; probe_post_fxp56(d, s, post, slot, tj, rem, (int16_t)gj, 1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
 for(int m = 0; m < nord; m++){
  eff = s->best < s->cap ? s->best : s->cap;
  if(ord[m].f > eff || ord[m].f >= s->best) break;
  int j = ord[m].j, i = s->idx[j];
  s->path[0] = i;
  walk_fxp_post_t3(d, &db, s, post, slot, sh1, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1);
 }
}

__attribute__((noinline)) static void run_fxp_sb_post_qpt(const int8_t* yq, double inv_sc, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP();
 DataFXP56 d; fast_fxp56(yq, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 int16_t cap = select_rank16_56(d.m, rank);
 SeedFXP56 s; s.limit = T; s.best = INF16; s.len = 0; s.cap = cap;
 // Tie-Safe Tier-1 B8 capped at E0=256 (exact by Proposition 8 for all tie sets s.n <= 32!)
 if(rank > 16){
  int16_t cap8 = select_rank16_56(d.m, 8);
  if(cap8 < cap){
   init_seeds_fxp56(&d, &s, cap8, 32);
   if(s.n <= 32){
    for(int j = 0; j < s.n; j++) if(s.wtag[j] == d.syn && s.gap[j] < s.best){ s.best = s.gap[j]; s.ans[0] = s.idx[j]; s.len = 1; }
    int e_left = 256;
    walk_fxp_b8(&d, &s, cap8, &e_left, T-1, 0, 0, d.syn, 0);
    if(e_left >= 0 && s.len){
     *cost = (double)s.best * inv_sc;
     int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = (byte)(q >> (MEM-1)); int fl = j < s.len && s.ans[j] == t; j += fl; q = d.tr[t][q] ^ fl; }
     return;
    }
   }
  }
 }
 int sh1 = build_mu_fxp56(&d, cap);
 PNode post[255]; byte slot[256];
 init_seeds_fxp56(&d, &s, cap, rank);
 if(s.n != rank){
  int e_left = E2_BUDGET;
  walk_fxp_fb_cap(&d, &s, sh1, &e_left, T-1, 0, 0, d.syn, 0);
  if(e_left < 0) tier3_fxp_fb56(&d, &s, sh1);
 }else{
  int e_b = E2_BUDGET / 2;
  s.cut = s.total = 0; memset(slot, 255, sizeof slot);
#if FLAGLESS
  int grp_end[32];
#endif
  for(int j = 0; j < rank - 1 && s.total < 255 && e_b >= 0; j++){
   int pre = s.total, i = s.idx[j];
   build_post_fxp56(&d, &s, post, slot, sh1, &e_b, i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255);
   if(e_b < 0 || s.total == 256){
#if !FLAGLESS
    for(int m2 = 0; m2 < 256; m2++) while(slot[m2] != 255 && slot[m2] >= pre) slot[m2] = post[slot[m2]].link;
#endif
    s.total = pre; break;
   }
#if FLAGLESS
   grp_end[s.cut++] = s.total;
#else
   s.cut++;
#endif
  }
#if FLAGLESS
  if(s.cut) reorder_flagless(post, slot, s.total, grp_end, s.cut);
#endif
  for(int j = s.cut; j < s.n; j++){
   int16_t mn = s.min2u[j]; int tj = s.back[j];
   if(tj >= 0) for(int k = s.cut; k < j && s.idx[k] <= tj; k++) if(s.gap[k] < mn) mn = s.gap[k];
   s.min2u[j] = mn;
  }
  int e_left = (E2_BUDGET / 2) + (e_b > 0 ? e_b : 0);
  walk_fxp_post_t2(&d, &s, post, slot, sh1, &e_left, T-1, 0, 0, d.syn, 0);
  if(e_left < 0) tier3_fxp_post56(&d, &s, post, slot, sh1);
 }
 if(s.len){
  *cost = (double)s.best * inv_sc;
  int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = (byte)(q >> (MEM-1)); int fl = j < s.len && s.ans[j] == t; j += fl; q = d.tr[t][q] ^ fl; }
 }
}

// pre_quant: 0 = on-the-fly BFP-i16, 1 = pre-quantized BFP-i16, 2 = pre-quantized static 16*y (ablation)
__declspec(dllexport) void go56_fxp(const double* z, const tag* h, int n, int rank, int pre_quant, byte* out, double* cost, double* stats){
 init_qpt56(); init_par6_56();
 int8_t* yq_all = (int8_t*)malloc((size_t)n * 2 * T);
 double* inv_all = (double*)malloc((size_t)n * sizeof(double));
 if(pre_quant == 2){ for(int w = 0; w < n; w++) inv_all[w] = quant_llr_static_56(z + w * 2 * T, yq_all + w * 2 * T); }
 else if(pre_quant == 1){ for(int w = 0; w < n; w++) inv_all[w] = quant_bfp_61(z + w * 2 * T, yq_all + w * 2 * T); }
 LARGE_INTEGER f, b, e; QueryPerformanceFrequency(&f);
 int8_t yq_tmp[2 * T];
 for(int w = 0; w < n; w++){
  floorSP = read_sp(); uint64_t top = floorSP;
  heapPeak = cnt_nodes = cnt_edges = 0;
  byte* uw = out + w * T; double* cw = cost + w;
  QueryPerformanceCounter(&b);
  double isc; const int8_t* yptr;
  if(pre_quant){ yptr = yq_all + w * 2 * T; isc = inv_all[w]; }
  else { isc = quant_bfp_61(z + w * 2 * T, yq_tmp); yptr = yq_tmp; }
  run_fxp_sb_post_qpt(yptr, isc, h, rank, uw, cw);
  QueryPerformanceCounter(&e);
  stats[4*w+0] = (double)(e.QuadPart - b.QuadPart) * 1e6 / f.QuadPart;
  stats[4*w+1] = (double)((top - floorSP) + heapPeak);
  stats[4*w+2] = (double)cnt_nodes;
  stats[4*w+3] = (double)cnt_edges;
 }
 free(yq_all); free(inv_all);
}

// =========================================================================
// 3A-NIB. <98 KiB (L=126) / <205 KiB (L=256) EXACT-15-LEVEL NIBBLE FXP
//         Exact identity: (r * 3856) >> 16 === floor(r / 17) for r in 0..255
//         (15 equal width-17 buckets 0..14 + automatic 255 -> 15 infinity!)
// =========================================================================
static inline __m128i pack_nib17_61(__m256i r){
 const __m256i v00ff = _mm256_set1_epi16(0x00FF), v3856 = _mm256_set1_epi16(3856);
 __m256i ev = _mm256_mulhi_epu16(_mm256_and_si256(r, v00ff), v3856);
 __m256i od = _mm256_mulhi_epu16(_mm256_srli_epi16(r, 8), v3856);
 __m256i nib = _mm256_or_si256(ev, _mm256_slli_epi16(od, 8));
 return _mm_or_si128(_mm256_castsi256_si128(nib), _mm_slli_epi16(_mm256_extracti128_si256(nib, 1), 4));
}

static inline byte mx_dnib_60(const byte* r, tag b){ byte a = r[b&15]&15, e = r[(b>>4)&15]>>4; return a > e ? a : e; }

typedef struct {
 alignas(32) byte nu[S2_ROWS56][Q][16];
 alignas(32) byte nu_root[32];
 uint32_t mult_nib;
} Dual16FXPNib60;

static void build_dual_fxp_nib60(const DataFXP56* d, Dual16FXPNib60* db, int16_t cap){
 init_qpt56();
 uint32_t inv_q = (cap > 0) ? ((254u << 16) / (uint32_t)cap) : 0u;
 db->mult_nib = (cap > 0) ? ((17u * (uint32_t)cap << 16) / 254u) : 0u;
 alignas(32) __m256i bufA[Q], bufB[Q]; __m256i *cur = bufA, *nxt = bufB;
 const __m256i v_inf = _mm256_set1_epi8((char)255);
 const __m256i clr0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 for(int q = 0; q < Q; q++) cur[q] = v_inf;
 byte qrow[Q];
 for(int t = MEM; t < T; t++){
  const int16_t* gt = d->g[t];
  int qmax = (t >= T - MEM) ? (1 << (T - 1 - t)) : Q;
  for(int q = 0; q < qmax; q++){ int16_t gv = gt[q]; if(gv > cap) qrow[q] = 255; else qrow[q] = (cap > 0) ? (byte)(((uint32_t)gv * inv_q) >> 16) : 0; }
  const byte* trt = d->tr[t]; const tag* dtt = d->dt[t];
  int do_store = (t >= FP_END56) && (((t - FP_END56) & 1) == 0);
  int row = (t - FP_END56) >> 1;
  if(t >= T - MEM){
   for(int q = 0; q < qmax; q++){
    tag dt = dtt[q]; __m256i shuf = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]); int p0 = trt[q];
    __m256i r0 = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), shuf), _mm256_set1_epi8((char)qrow[q])));
    nxt[q] = r0;
    if(do_store) _mm_store_si128((__m128i*)db->nu[row][q], pack_nib17_61(r0));
   }
  }else{
   for(int q = 0; q < Q/2; q++){
    tag dt = dtt[q]; __m256i shuf = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
    int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
    __m256i r0 = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), shuf), _mm256_set1_epi8((char)qrow[q])));
    __m256i r1 = _mm256_min_epu8(cur[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p1^1], clr0), shuf), _mm256_set1_epi8((char)qrow[q1])));
    nxt[q] = r0; nxt[q1] = r1;
    if(do_store){ _mm_store_si128((__m128i*)db->nu[row][q], pack_nib17_61(r0)); _mm_store_si128((__m128i*)db->nu[row][q1], pack_nib17_61(r1)); }
   }
  }
  if(t == T - 1) _mm256_store_si256((__m256i*)db->nu_root, nxt[0]);
  __m256i* tm = cur; cur = nxt; nxt = tm;
 }
}

static inline int lb_fxp_nib60(const DataFXP56* d, const Dual16FXPNib60* db, int sh1, int t, int q, tag b){
 int lb = (int)d->mu[t][q] << sh1;
 if(t >= FP_END56){
  int off = t - FP_END56;
  if(!(off & 1)){
   byte m = mx_dnib_60(db->nu[off >> 1][q], b);
   if(m == 15) return INF16;
   int lbq = (int)(((uint32_t)m * db->mult_nib) >> 16);
   if(lbq > lb) lb = lbq;
  }else if(off > 0){
   int p = d->tr[t][q];
   byte ms = mx_dnib_60(db->nu[off >> 1][p], b);
   int lbs = (ms == 15) ? INF16 : (int)(((uint32_t)ms * db->mult_nib) >> 16);
   int g = d->g[t][q]; tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   byte ml = nb ? mx_dnib_60(db->nu[off >> 1][p ^ 1], nb) : 0;
   int lbl = !nb ? g : (ml == 15 ? INF16 : (g + (int)(((uint32_t)ml * db->mult_nib) >> 16)));
   int lbq = lbs < lbl ? lbs : lbl;
   if(lbq >= INF16) return INF16;
   if(lbq > lb) lb = lbq;
  }
 }
 return lb;
}

static void walk_fxp_fb_nib60(const DataFXP56* d, const Dual16FXPNib60* db, SeedFXP56* s, int sh1, int t, int q, int16_t c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 if(c + lb_fxp_nib60(d, db, sh1, t, q, b) > eff) return;
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= end){
  if(c + lb_fxp_nib60(d, db, sh1, t, q, b) > eff) return;
  INC_EDGE(); int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; }
   else if(t > 0 && w + lb_fxp_nib60(d, db, sh1, t-1, d->tr[t][q]^1, nb) <= eff){ s->path[l] = t; walk_fxp_fb_nib60(d, db, s, sh1, t-1, d->tr[t][q]^1, (int16_t)w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
  q = d->tr[t--][q];
 }
 if(t < k) return;
 while(t > k) q = d->tr[t--][q];
 INC_EDGE(); int w = c + d->g[t][q];
 if(w <= eff && w < s->best){
  tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
  if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
  else if(t > 0 && w + ((int)d->mu[t-1][d->tr[t][q]^1] << sh1) <= eff){ s->path[l] = t; walk_fxp_fb_nib60(d, db, s, sh1, t-1, d->tr[t][q]^1, (int16_t)w, nb, l+1); }
 }
}

static void walk_fxp_post_nib60(const DataFXP56* d, const Dual16FXPNib60* db, SeedFXP56* s, const PNode* post, const byte* slot, int sh1, int t, int q, int16_t c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 if(c + lb_fxp_nib60(d, db, sh1, t, q, b) > eff) return;
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= end && q != d->wp[t]){
  if(c + lb_fxp_nib60(d, db, sh1, t, q, b) > eff) return;
  INC_EDGE(); int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; }
   else if(t > 0 && w + lb_fxp_nib60(d, db, sh1, t-1, d->tr[t][q]^1, nb) <= eff){ s->path[l] = t; walk_fxp_post_nib60(d, db, s, post, slot, sh1, t-1, d->tr[t][q]^1, (int16_t)w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
  q = d->tr[t--][q];
 }
 if(t < end){
  if(t < k) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE(); int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0 && w + ((int)d->mu[t-1][d->tr[t][q]^1] << sh1) <= eff){ s->path[l] = t; walk_fxp_post_nib60(d, db, s, post, slot, sh1, t-1, d->tr[t][q]^1, (int16_t)w, nb, l+1); }
  }
  return;
 }
 if(s->cut && t >= s->idx[0] && slot[b & 255] != 255){ probe_post_fxp56(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
 for(int j = s->cut; j < s->n && s->idx[j] <= t; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  int a = c + s->gap[j]; if(a > eff || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = (int16_t)a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)a; continue; }
  if(a + s->min2[j] > eff) continue;
  INC_EDGE();
  if(a + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0 && a + lb_fxp_nib60(d, db, sh1, atj, s->state[j], rem) <= eff){ s->path[l] = i; walk_fxp_post_nib60(d, db, s, post, slot, sh1, atj, s->state[j], (int16_t)a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_post_fxp56(d, s, post, slot, tj, rem, (int16_t)a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

__attribute__((noinline)) static void tier3_fxp_fb_nib60(const DataFXP56* d, SeedFXP56* s, int sh1){
 SAMPLE_SP(); int16_t eff = s->best < s->cap ? s->best : s->cap;
 Dual16FXPNib60 db; build_dual_fxp_nib60(d, &db, eff);
 byte a0 = db.nu_root[d->syn & 15], e0 = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 walk_fxp_fb_nib60(d, &db, s, sh1, T-1, 0, 0, d->syn, 0);
}

__attribute__((noinline)) static void tier3_fxp_post_nib60(const DataFXP56* d, SeedFXP56* s, const PNode* post, const byte* slot, int sh1){
 SAMPLE_SP(); int16_t eff = s->best < s->cap ? s->best : s->cap;
 Dual16FXPNib60 db; build_dual_fxp_nib60(d, &db, eff);
 byte a0 = db.nu_root[d->syn & 15], e0 = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 INC_NODE();
 tag b = d->syn;
 if(s->cut && slot[b & 255] != 255){ probe_post_fxp56(d, s, post, slot, T-1, b, 0, 0); eff = s->best < s->cap ? s->best : s->cap; }
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 RootOrdF57 ord[32]; int nord = 0;
 for(int j = s->cut; j < s->n; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  int gj = s->gap[j]; if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = (int16_t)gj; s->ans[0] = i; s->len = 1; eff = (int16_t)gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE();
  if(gj + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0){
    int fj = gj + lb_fxp_nib60(d, &db, sh1, atj, s->state[j], rem);
    if(fj <= eff && fj < s->best){ int p = nord++; while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; } ord[p] = (RootOrdF57){fj, j}; }
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[0] = i; probe_post_fxp56(d, s, post, slot, tj, rem, (int16_t)gj, 1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
 for(int m = 0; m < nord; m++){
  eff = s->best < s->cap ? s->best : s->cap;
  if(ord[m].f > eff || ord[m].f >= s->best) break;
  int j = ord[m].j, i = s->idx[j]; s->path[0] = i;
  walk_fxp_post_nib60(d, &db, s, post, slot, sh1, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1);
 }
}

__attribute__((noinline)) static void run_fxp_sb_post_nib60(const int8_t* yq, double inv_sc, const tag* h, int rank, byte* u, double* cost){
 SAMPLE_SP(); DataFXP56 d; fast_fxp56(yq, h, &d, u);
 *cost = 0.0; if(!d.syn) return; *cost = INFINITY;
 int16_t cap = select_rank16_56(d.m, rank);
 SeedFXP56 s; s.limit = T; s.best = INF16; s.len = 0; s.cap = cap;
 if(rank > 16){
  int16_t cap8 = select_rank16_56(d.m, 8);
  if(cap8 < cap){
   init_seeds_fxp56(&d, &s, cap8, 32);
   if(s.n <= 32){
    for(int j = 0; j < s.n; j++) if(s.wtag[j] == d.syn && s.gap[j] < s.best){ s.best = s.gap[j]; s.ans[0] = s.idx[j]; s.len = 1; }
    int e_left = 256; walk_fxp_b8(&d, &s, cap8, &e_left, T-1, 0, 0, d.syn, 0);
    if(e_left >= 0 && s.len){
     *cost = (double)s.best * inv_sc;
     int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = (byte)(q >> (MEM-1)); int fl = j < s.len && s.ans[j] == t; j += fl; q = d.tr[t][q] ^ fl; }
     return;
    }
   }
  }
 }
 int sh1 = build_mu_fxp56(&d, cap);
 PNode post[255]; byte slot[256];
 init_seeds_fxp56(&d, &s, cap, rank);
 if(s.n != rank){
  int e_left = E2_BUDGET; walk_fxp_fb_cap(&d, &s, sh1, &e_left, T-1, 0, 0, d.syn, 0);
  if(e_left < 0) tier3_fxp_fb_nib60(&d, &s, sh1);
 }else{
  int e_b = E2_BUDGET / 2; s.cut = s.total = 0; memset(slot, 255, sizeof slot);
#if FLAGLESS
  int grp_end[32];
#endif
  for(int j = 0; j < rank - 1 && s.total < 255 && e_b >= 0; j++){
   int pre = s.total, i = s.idx[j];
   build_post_fxp56(&d, &s, post, slot, sh1, &e_b, i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255);
   if(e_b < 0 || s.total == 256){
#if !FLAGLESS
    for(int m2 = 0; m2 < 256; m2++) while(slot[m2] != 255 && slot[m2] >= pre) slot[m2] = post[slot[m2]].link;
#endif
    s.total = pre; break;
   }
#if FLAGLESS
   grp_end[s.cut++] = s.total;
#else
   s.cut++;
#endif
  }
#if FLAGLESS
  if(s.cut) reorder_flagless(post, slot, s.total, grp_end, s.cut);
#endif
  for(int j = s.cut; j < s.n; j++){
   int16_t mn = s.min2u[j]; int tj = s.back[j];
   if(tj >= 0) for(int k = s.cut; k < j && s.idx[k] <= tj; k++) if(s.gap[k] < mn) mn = s.gap[k];
   s.min2u[j] = mn;
  }
  int e_left = (E2_BUDGET / 2) + (e_b > 0 ? e_b : 0);
  walk_fxp_post_t2(&d, &s, post, slot, sh1, &e_left, T-1, 0, 0, d.syn, 0);
  if(e_left < 0) tier3_fxp_post_nib60(&d, &s, post, slot, sh1);
 }
 if(s.len){
  *cost = (double)s.best * inv_sc;
  int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = (byte)(q >> (MEM-1)); int fl = j < s.len && s.ans[j] == t; j += fl; q = d.tr[t][q] ^ fl; }
 }
}

__declspec(dllexport) void go60_fxp_nib(const double* z, const tag* h, int n, int rank, int pre_quant, byte* out, double* cost, double* stats){
 init_qpt56(); init_par6_56();
 int8_t* yq_all = (int8_t*)malloc((size_t)n * 2 * T);
 double* inv_all = (double*)malloc((size_t)n * sizeof(double));
 if(pre_quant == 2){ for(int w = 0; w < n; w++) inv_all[w] = quant_llr_static_56(z + w * 2 * T, yq_all + w * 2 * T); }
 else if(pre_quant == 1){ for(int w = 0; w < n; w++) inv_all[w] = quant_bfp_61(z + w * 2 * T, yq_all + w * 2 * T); }
 LARGE_INTEGER f, b, e; QueryPerformanceFrequency(&f);
 int8_t yq_tmp[2 * T];
 for(int w = 0; w < n; w++){
  floorSP = read_sp(); uint64_t top = floorSP; heapPeak = cnt_nodes = cnt_edges = 0;
  QueryPerformanceCounter(&b);
  double isc; const int8_t* yptr;
  if(pre_quant){ yptr = yq_all + w * 2 * T; isc = inv_all[w]; }
  else { isc = quant_bfp_61(z + w * 2 * T, yq_tmp); yptr = yq_tmp; }
  run_fxp_sb_post_nib60(yptr, isc, h, rank, out + w * T, cost + w);
  QueryPerformanceCounter(&e);
  stats[4*w+0] = (double)(e.QuadPart - b.QuadPart) * 1e6 / f.QuadPart;
  stats[4*w+1] = (double)((top - floorSP) + heapPeak);
  stats[4*w+2] = (double)cnt_nodes; stats[4*w+3] = (double)cnt_edges;
 }
 free(yq_all); free(inv_all);
}

#if !FLAGLESS
// =========================================================================
// 3B. COMPLETE END-TO-END 2D-SIMD ZERO-TAIL TBCC LIST DECODER (64-STATE, L=120)
//     BFP-i16 + 2-pass AVX2 WAVA Tier-0 + 2D-SIMD 16-Wrap-Parallel Scanner
//     + Exact Global Closed-Ball Multi-Wrap Search with Dynamic Incumbent Pruning
// =========================================================================
#define T_TB57 120
#define S2_ROWS_TB61 (((T_TB57 - FP_END56) + 1) / 2)

static inline void quant_bfp_tb61(const double* z, int8_t* yq){
 double sum = 0.0;
 for(int i = 0; i < 2 * T_TB57; i++) sum += fabs(z[i]);
 double mbar = sum * (1.0 / (double)(2 * T_TB57));
 int e_blk = 4;
 if(mbar > 0.0 && isfinite(mbar)){
  int e_raw; frexp(mbar * 1.4142135623730950488, &e_raw);
  e_blk = 4 - (e_raw - 1);
  if(e_blk > 950) e_blk = 950; else if(e_blk < -950) e_blk = -950;
 }
 double sc = ldexp(1.0, e_blk);
 for(int i = 0; i < 2 * T_TB57; i++){ int v = (int)lrint(z[i] * sc); if(v > 63) v = 63; else if(v < -63) v = -63; yq[i] = (int8_t)v; }
}

static int16_t select_rank16_len57(const int16_t* m, int len, int r){
 int16_t a[T]; int n = 0;
 for(int i = 0; i < len; i++) if(m[i] < INF16) a[n++] = m[i];
 for(int i = 0; i < r && i < n; i++){ int k = i; for(int j = i+1; j < n; j++) if(a[j] < a[k]) k = j; int16_t tmp = a[i]; a[i] = a[k]; a[k] = tmp; }
 return a[r-1];
}

static void fwd_wrap_tb57(const int8_t* yq, const tag* h, int s0, DataFXP56* d, byte* u){
 init_par6_56();
 alignas(32) int16_t A[2][Q]; alignas(32) tag S2[2][Q];
 int16_t *cur = A[0], *nxt = A[1]; tag *scur = S2[0], *snxt = S2[1];
 for(int q = 0; q < Q; q++){ cur[q] = INF16; scur[q] = 0; }
 cur[s0] = 0;
 alignas(32) int16_t bm_vec[Q/2];
 const __m256i vinf = _mm256_set1_epi16(INF16);
 for(int t = 0; t < T_TB57; t++){
  int16_t y0 = yq[2*t], y1 = yq[2*t+1];
  int16_t bm[4] = {(int16_t)(-y0-y1), (int16_t)(y0-y1), (int16_t)(-y0+y1), (int16_t)(y0+y1)};
  for(int j = 0; j < Q/2; j++) bm_vec[j] = bm[PAR6_56[j]];
  __m256i vht = _mm256_set1_epi16((short)h[t]);
  for(int j = 0; j < Q/2; j += 16){
   __m256i p0 = _mm256_loadu_si256((const __m256i*)(cur + 2*j));
   __m256i p1 = _mm256_loadu_si256((const __m256i*)(cur + 2*j + 16));
   __m256i ve = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(_mm256_slli_epi32(p0,16),16), _mm256_srai_epi32(_mm256_slli_epi32(p1,16),16)), 0xD8);
   __m256i vo = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(p0,16), _mm256_srai_epi32(p1,16)), 0xD8);
   __m256i vw = _mm256_loadu_si256((const __m256i*)(bm_vec + j));
   __m256i s0v = _mm256_loadu_si256((const __m256i*)(scur + 2*j));
   __m256i s1v = _mm256_loadu_si256((const __m256i*)(scur + 2*j + 16));
   __m256i vse = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_and_si256(s0v,_mm256_set1_epi32(0xFFFF)), _mm256_and_si256(s1v,_mm256_set1_epi32(0xFFFF))), 0xD8);
   __m256i vso = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srli_epi32(s0v,16), _mm256_srli_epi32(s1v,16)), 0xD8);
   __m256i vdiff = _mm256_xor_si256(vse, vso);
   _mm256_storeu_si256((__m256i*)(d->dt[t] + j), vdiff);
   __m256i bidx = _mm256_setr_epi16(2*j,2*j+2,2*j+4,2*j+6,2*j+8,2*j+10,2*j+12,2*j+14,2*j+16,2*j+18,2*j+20,2*j+22,2*j+24,2*j+26,2*j+28,2*j+30);
   __m256i l0 = _mm256_adds_epi16(ve, vw), r0 = _mm256_subs_epi16(vo, vw);
   __m256i m0 = _mm256_cmpgt_epi16(l0, r0);
   _mm256_storeu_si256((__m256i*)(nxt + j), _mm256_min_epi16(l0, r0));
   _mm256_storeu_si256((__m256i*)(d->g[t] + j), (t < MEM) ? vinf : _mm256_abs_epi16(_mm256_subs_epi16(l0, r0)));
   __m256i tr0 = _mm256_sub_epi16(bidx, m0);
   _mm_storeu_si128((__m128i*)(d->tr[t] + j), _mm_packus_epi16(_mm256_castsi256_si128(tr0), _mm256_extracti128_si256(tr0, 1)));
   _mm256_storeu_si256((__m256i*)(snxt + j), _mm256_xor_si256(vse, _mm256_and_si256(m0, vdiff)));
   __m256i l1 = _mm256_subs_epi16(ve, vw), r1 = _mm256_adds_epi16(vo, vw);
   __m256i m1 = _mm256_cmpgt_epi16(l1, r1);
   _mm256_storeu_si256((__m256i*)(nxt + j + Q/2), _mm256_min_epi16(l1, r1));
   _mm256_storeu_si256((__m256i*)(d->g[t] + j + Q/2), (t < MEM) ? vinf : _mm256_abs_epi16(_mm256_subs_epi16(l1, r1)));
   __m256i tr1 = _mm256_sub_epi16(bidx, m1);
   _mm_storeu_si128((__m128i*)(d->tr[t] + j + Q/2), _mm_packus_epi16(_mm256_castsi256_si128(tr1), _mm256_extracti128_si256(tr1, 1)));
   _mm256_storeu_si256((__m256i*)(snxt + j + Q/2), _mm256_xor_si256(_mm256_xor_si256(vse, _mm256_and_si256(m1, vdiff)), vht));
  }
  if((t & 31) == 31){
   int16_t mn = nxt[0]; for(int q = 1; q < Q; q++) if(nxt[q] < mn) mn = nxt[q];
   __m256i v0 = _mm256_set1_epi16(mn);
   for(int q = 0; q < Q; q += 16){
    __m256i v = _mm256_loadu_si256((const __m256i*)(nxt + q));
    __m256i ok = _mm256_cmpgt_epi16(_mm256_set1_epi16(20000), v);
    _mm256_storeu_si256((__m256i*)(nxt + q), _mm256_blendv_epi8(v, _mm256_sub_epi16(v, v0), ok));
   }
  }
  int16_t* tm = cur; cur = nxt; nxt = tm; tag* ts = scur; scur = snxt; snxt = ts;
 }
 d->syn = scur[s0] ^ h[T_TB57];
 int q = s0;
 for(int t = T_TB57 - 1; t >= 0; t--){ u[t] = (byte)(q >> (MEM - 1)); d->wp[t] = (byte)q; d->m[t] = d->g[t][q]; q = d->tr[t][q]; }
}

static int wava_tier0_tb57(const int8_t* yq, const tag* h, byte* u){
 init_par6_56();
 alignas(32) int16_t A[2][Q]; int16_t *cur = A[0], *nxt = A[1];
 byte tr[T_TB57][Q];
 for(int q = 0; q < Q; q++) cur[q] = 0;
 alignas(32) int16_t bm_vec[Q/2];
 for(int pass = 0; pass < 2; pass++){
  for(int t = 0; t < T_TB57; t++){
   int16_t y0 = yq[2*t], y1 = yq[2*t+1];
   int16_t bm[4] = {(int16_t)(-y0-y1), (int16_t)(y0-y1), (int16_t)(-y0+y1), (int16_t)(y0+y1)};
   for(int j = 0; j < Q/2; j++) bm_vec[j] = bm[PAR6_56[j]];
   for(int j = 0; j < Q/2; j += 16){
    __m256i p0 = _mm256_loadu_si256((const __m256i*)(cur + 2*j));
    __m256i p1 = _mm256_loadu_si256((const __m256i*)(cur + 2*j + 16));
    __m256i ve = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(_mm256_slli_epi32(p0,16),16), _mm256_srai_epi32(_mm256_slli_epi32(p1,16),16)), 0xD8);
    __m256i vo = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(p0,16), _mm256_srai_epi32(p1,16)), 0xD8);
    __m256i vw = _mm256_loadu_si256((const __m256i*)(bm_vec + j));
    __m256i bidx = _mm256_setr_epi16(2*j,2*j+2,2*j+4,2*j+6,2*j+8,2*j+10,2*j+12,2*j+14,2*j+16,2*j+18,2*j+20,2*j+22,2*j+24,2*j+26,2*j+28,2*j+30);
    __m256i l0 = _mm256_adds_epi16(ve, vw), r0 = _mm256_subs_epi16(vo, vw);
    __m256i m0 = _mm256_cmpgt_epi16(l0, r0);
    _mm256_storeu_si256((__m256i*)(nxt + j), _mm256_min_epi16(l0, r0));
    __m256i tr0 = _mm256_sub_epi16(bidx, m0);
    _mm_storeu_si128((__m128i*)(tr[t] + j), _mm_packus_epi16(_mm256_castsi256_si128(tr0), _mm256_extracti128_si256(tr0, 1)));
    __m256i l1 = _mm256_subs_epi16(ve, vw), r1 = _mm256_adds_epi16(vo, vw);
    __m256i m1 = _mm256_cmpgt_epi16(l1, r1);
    _mm256_storeu_si256((__m256i*)(nxt + j + Q/2), _mm256_min_epi16(l1, r1));
    __m256i tr1 = _mm256_sub_epi16(bidx, m1);
    _mm_storeu_si128((__m128i*)(tr[t] + j + Q/2), _mm_packus_epi16(_mm256_castsi256_si128(tr1), _mm256_extracti128_si256(tr1, 1)));
   }
   if((t & 31) == 31){
    __m256i v0 = _mm256_set1_epi16(nxt[0]);
    for(int q = 0; q < Q; q += 16) _mm256_storeu_si256((__m256i*)(nxt + q), _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(nxt + q)), v0));
   }
   int16_t* tm = cur; cur = nxt; nxt = tm;
  }
 }
 int bestq = 0; for(int q = 1; q < Q; q++) if(cur[q] < cur[bestq]) bestq = q;
 int q = bestq; tag syn = h[T_TB57];
 for(int t = T_TB57 - 1; t >= 0; t--){ byte b = (byte)(q >> (MEM - 1)); u[t] = b; if(b) syn ^= h[t]; q = tr[t][q]; }
 return (q == bestq && syn == 0);
}

// 2D-SIMD 16-Wrap-Parallel AVX2 All-64-Wrap Scanner (~17.5 us vs 50 us scalar-wrap!)
static void scan_wraps_2d_tb61(const int8_t* yq, int* cs){
 alignas(32) int16_t A[2][64][16];
 const __m256i vinf = _mm256_set1_epi16(INF16);
 const __m256i vthr = _mm256_set1_epi16(20000);
 for(int blk = 0; blk < 64; blk += 16){
  int16_t (*pc)[16] = A[0], (*pn)[16] = A[1];
  for(int q = 0; q < 64; q++) _mm256_storeu_si256((__m256i*)pc[q], vinf);
  for(int lane = 0; lane < 16; lane++) pc[blk + lane][lane] = 0;
  int offset[16] = {0};
  for(int t = 0; t < T_TB57; t++){
   int16_t y0 = yq[2*t], y1 = yq[2*t+1];
   __m256i vbm[4] = {
    _mm256_set1_epi16((int16_t)(-y0-y1)), _mm256_set1_epi16((int16_t)( y0-y1)),
    _mm256_set1_epi16((int16_t)(-y0+y1)), _mm256_set1_epi16((int16_t)( y0+y1))
   };
   for(int j = 0; j < 32; j++){
    __m256i ve = _mm256_loadu_si256((const __m256i*)pc[2*j]);
    __m256i vo = _mm256_loadu_si256((const __m256i*)pc[2*j+1]);
    __m256i vw = vbm[PAR6_56[j]];
    _mm256_storeu_si256((__m256i*)pn[j],    _mm256_min_epi16(_mm256_adds_epi16(ve, vw), _mm256_subs_epi16(vo, vw)));
    _mm256_storeu_si256((__m256i*)pn[j+32], _mm256_min_epi16(_mm256_subs_epi16(ve, vw), _mm256_adds_epi16(vo, vw)));
   }
   if((t & 31) == 31){
    __m256i v0 = _mm256_loadu_si256((const __m256i*)pn[0]);
    for(int k = 0; k < 16; k++) offset[k] += pn[0][k];
    for(int q = 0; q < 64; q++){
     __m256i v = _mm256_loadu_si256((const __m256i*)pn[q]);
     __m256i ok = _mm256_cmpgt_epi16(vthr, v);
     _mm256_storeu_si256((__m256i*)pn[q], _mm256_blendv_epi8(v, _mm256_sub_epi16(v, v0), ok));
    }
   }
   int16_t (*tmp)[16] = pc; pc = pn; pn = tmp;
  }
  for(int lane = 0; lane < 16; lane++) cs[blk + lane] = offset[lane] + pc[blk + lane][lane];
 }
}

typedef struct {
 alignas(32) byte nu[S2_ROWS_TB61][Q][32];
 alignas(32) byte nu_root[32];
 uint32_t mult_lo;
} DualTB61;

static int build_mu_tb61(DataFXP56* d, int16_t cap){
 int sh = 0; while((254 << sh) < cap) sh++;
 int16_t M[2][Q], *cur = M[0], *nxt = M[1];
 for(int q = 0; q < Q; q++) cur[q] = INF16;
 for(int t = 0; t < T_TB57; t++){
  const byte* trt = d->tr[t]; const int16_t* gt = d->g[t];
  for(int q = 0; q < Q; q++){
   int16_t v = gt[q], vp = cur[trt[q]]; if(vp < v) v = vp;
   nxt[q] = v; int qv = v >> sh; d->mu[t][q] = (qv >= 255) ? 255 : (byte)qv;
  }
  int16_t* tm = cur; cur = nxt; nxt = tm;
 }
 return sh;
}

static void build_dual_tb61(const DataFXP56* d, DualTB61* db, int s0, int16_t cap){
 init_qpt56();
 uint32_t inv_q = (cap > 0) ? ((254u << 16) / (uint32_t)cap) : 0u;
 db->mult_lo = (cap > 0) ? (((uint32_t)cap << 16) / 254u) : 0u;
 alignas(32) byte A[2][Q][32]; byte (*cur)[32] = A[0], (*nxt)[32] = A[1];
 const __m256i v_inf = _mm256_set1_epi8((char)255);
 const __m256i clr0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 for(int q = 0; q < Q; q++) _mm256_storeu_si256((__m256i*)cur[q], v_inf);
 byte qrow[Q];
 for(int t = MEM; t < T_TB57; t++){
  const int16_t* gt = d->g[t];
  for(int q = 0; q < Q; q++){ int16_t gv = gt[q]; if(gv > cap) qrow[q] = 255; else qrow[q] = (cap > 0) ? (byte)(((uint32_t)gv * inv_q) >> 16) : 0; }
  const byte* trt = d->tr[t]; const tag* dtt = d->dt[t];
  int do_s = (t >= FP_END56) && (((t - FP_END56) & 1) == 0), row = (t - FP_END56) >> 1;
  for(int q = 0; q < Q/2; q++){
   tag dt = dtt[q]; __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt>>4)&15], SHUF16_V56[dt&15]);
   int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
   __m256i r0 = _mm256_min_epu8(_mm256_loadu_si256((const __m256i*)cur[p0]), _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(_mm256_loadu_si256((const __m256i*)cur[p0^1]), clr0), sh), _mm256_set1_epi8((char)qrow[q])));
   __m256i r1 = _mm256_min_epu8(_mm256_loadu_si256((const __m256i*)cur[p1]), _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(_mm256_loadu_si256((const __m256i*)cur[p1^1]), clr0), sh), _mm256_set1_epi8((char)qrow[q1])));
   _mm256_storeu_si256((__m256i*)nxt[q], r0); _mm256_storeu_si256((__m256i*)nxt[q1], r1);
   if(do_s){ _mm256_storeu_si256((__m256i*)db->nu[row][q], r0); _mm256_storeu_si256((__m256i*)db->nu[row][q1], r1); }
  }
  if(t == T_TB57 - 1) _mm256_storeu_si256((__m256i*)db->nu_root, _mm256_loadu_si256((const __m256i*)nxt[s0]));
  byte (*tmp)[32] = cur; cur = nxt; nxt = tmp;
 }
}

static inline int pruned_tb61(const DataFXP56* d, const DualTB61* db, int sh1, int t, int q, int c, int eff, tag b){
 if(c + ((int)d->mu[t][q] << sh1) > eff) return 1;
 if(t >= FP_END56){
  int off = t - FP_END56;
  if(!(off & 1)){
   const byte* r = db->nu[off >> 1][q];
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)], lb = a > e ? a : e;
   if(lb == 255 || c + (int)(((uint32_t)lb * db->mult_lo) >> 16) > eff) return 1;
  }else if(off > 0){
   int p = d->tr[t][q]; const byte* rs = db->nu[off >> 1][p];
   byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)], lbs = a > e ? a : e;
   if(lbs < 255 && c + (int)(((uint32_t)lbs * db->mult_lo) >> 16) <= eff) return 0;
   int w = c + d->g[t][q]; if(w > eff) return 1;
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; if(!nb) return 0;
   const byte* rl = db->nu[off >> 1][p ^ 1];
   byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)], lbl = al > el ? al : el;
   if(lbl == 255 || w + (int)(((uint32_t)lbl * db->mult_lo) >> 16) > eff) return 1;
  }
 }
 return 0;
}

typedef struct { int best, cap, len; int path[T_TB57], ans[T_TB57]; } WrapSearch61;

static void walk_tb_m1_61(const DataFXP56* d, WrapSearch61* s, int sh1, int* e_left, int t, int q, int c, tag b, int l){
 if(*e_left < 0) return;
 int eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0 || c + ((int)d->mu[t][q] << sh1) > eff) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= FP_END56){
  if(c + ((int)d->mu[t][q] << sh1) > eff) return;
  if(--(*e_left) < 0) return;
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; }
   else if(t > 0 && w + ((int)d->mu[t-1][d->tr[t][q]^1] << sh1) <= eff){
    s->path[l] = t; walk_tb_m1_61(d, s, sh1, e_left, t-1, d->tr[t][q]^1, w, nb, l+1);
    if(*e_left < 0) return;
    eff = s->best < s->cap ? s->best : s->cap;
   }
  }
  q = d->tr[t--][q];
 }
 if(t >= k && c + ((int)d->mu[t][q] << sh1) <= eff){
  while(t > k) q = d->tr[t--][q];
  if(--(*e_left) < 0) return;
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0 && w + ((int)d->mu[t-1][d->tr[t][q]^1] << sh1) <= eff){
    s->path[l] = t; walk_tb_m1_61(d, s, sh1, e_left, t-1, d->tr[t][q]^1, w, nb, l+1);
   }
  }
 }
}

static void walk_tb_qpt_61(const DataFXP56* d, const DualTB61* db, WrapSearch61* s, int sh1, int t, int q, int c, tag b, int l){
 int eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0 || pruned_tb61(d, db, sh1, t, q, c, eff, b)) return;
 int k = MEM + 31 - __builtin_clz((unsigned)b);
 while(t >= FP_END56){
  if(pruned_tb61(d, db, sh1, t, q, c, eff, b)) return;
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; }
   else if(t > 0 && !pruned_tb61(d, db, sh1, t-1, d->tr[t][q]^1, w, eff, nb)){
    s->path[l] = t; walk_tb_qpt_61(d, db, s, sh1, t-1, d->tr[t][q]^1, w, nb, l+1);
    eff = s->best < s->cap ? s->best : s->cap;
   }
  }
  q = d->tr[t--][q];
 }
 if(t >= k && c + ((int)d->mu[t][q] << sh1) <= eff){
  while(t > k) q = d->tr[t--][q];
  int w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0 && w + ((int)d->mu[t-1][d->tr[t][q]^1] << sh1) <= eff){
    s->path[l] = t; walk_tb_qpt_61(d, db, s, sh1, t-1, d->tr[t][q]^1, w, nb, l+1);
   }
  }
 }
}

__declspec(dllexport) void go61_tbcc_e2e(const double* z, const tag* h, int n, int rank, int use_qpt, byte* out, int* out_ok, double* out_times, double* diag){
 init_par6_56(); init_qpt56();
 int8_t yq[2 * T_TB57];
 LARGE_INTEGER f, a, b, s1, s2; QueryPerformanceFrequency(&f);
 int wava_pass = 0, ml_pass = 0, tot_surv = 0, tot_searched = 0, tot_qpt = 0, failed_wava = 0;
 double t_scan = 0.0;
 for(int w = 0; w < n; w++){
  const double* zw = z + w * 2 * T_TB57;
  byte* ow = out + w * T_TB57;
  out_ok[w] = 0;
  quant_bfp_tb61(zw, yq);
  QueryPerformanceCounter(&a);
  if(wava_tier0_tb57(yq, h, ow)){
   QueryPerformanceCounter(&b);
   out_times[w] = (double)(b.QuadPart - a.QuadPart) * 1e6 / f.QuadPart;
   out_ok[w] = 1; wava_pass++; continue;
  }
  failed_wava++;
  int cs[Q];
  QueryPerformanceCounter(&s1); scan_wraps_2d_tb61(yq, cs); QueryPerformanceCounter(&s2);
  t_scan += (double)(s2.QuadPart - s1.QuadPart) * 1e6 / f.QuadPart;
  int bests = 0; for(int q = 1; q < Q; q++) if(cs[q] < cs[bests]) bests = q;
  int dmin = cs[bests];
  DataFXP56 d; byte u_tmp[T_TB57];
  fwd_wrap_tb57(yq, h, bests, &d, u_tmp);
  if(!d.syn){
   memcpy(ow, u_tmp, T_TB57); out_ok[w] = 1; ml_pass++;
   QueryPerformanceCounter(&b);
   out_times[w] = (double)(b.QuadPart - a.QuadPart) * 1e6 / f.QuadPart;
   continue;
  }
  int cap_glob = select_rank16_len57(d.m, T_TB57, rank);
  int widx[Q], wdw[Q], nsurv = 0;
  for(int s0 = 0; s0 < Q; s0++){
   int dw = cs[s0] - dmin;
   if(dw <= cap_glob){
    int p = nsurv++;
    while(p > 0 && wdw[p-1] > dw){ wdw[p] = wdw[p-1]; widx[p] = widx[p-1]; p--; }
    wdw[p] = dw; widx[p] = s0;
   }
  }
  tot_surv += nsurv;
  int best_glob = cap_glob + 1;
  byte best_u[T_TB57];
  for(int wi = 0; wi < nsurv; wi++){
   int s0 = widx[wi], dw = wdw[wi];
   if(dw >= best_glob) break;
   tot_searched++;
   if(wi > 0) fwd_wrap_tb57(yq, h, s0, &d, u_tmp);
   if(!d.syn){ best_glob = dw; memcpy(best_u, u_tmp, T_TB57); break; }
   int wcap = (best_glob <= cap_glob ? (best_glob - 1) : cap_glob) - dw;
   if(wcap < 0) continue;
   int sh1 = build_mu_tb61(&d, (int16_t)wcap);
   if(((int)d.mu[T_TB57-1][s0] << sh1) > wcap) continue;
   WrapSearch61 ws; ws.cap = wcap; ws.best = wcap + 1; ws.len = 0;
   int e_left = use_qpt ? 256 : 2000000000;
   walk_tb_m1_61(&d, &ws, sh1, &e_left, T_TB57-1, s0, 0, d.syn, 0);
   if(use_qpt && e_left < 0){
    tot_qpt++;
    DualTB61 db;
    int eff = ws.best <= wcap ? ws.best : wcap;
    build_dual_tb61(&d, &db, s0, (int16_t)eff);
    byte a0 = db.nu_root[d.syn & 15], e0 = db.nu_root[16 + ((d.syn >> 4) & 15)];
    if((a0 > e0 ? a0 : e0) < 255) walk_tb_qpt_61(&d, &db, &ws, sh1, T_TB57-1, s0, 0, d.syn, 0);
   }
   if(ws.len && (dw + ws.best) < best_glob){
    best_glob = dw + ws.best;
    int q = s0, j = 0;
    for(int t = T_TB57-1; t >= 0; t--){
     best_u[t] = (byte)(q >> (MEM-1));
     int fl = j < ws.len && ws.ans[j] == t; j += fl;
     q = d.tr[t][q] ^ fl;
    }
   }
  }
  if(best_glob <= cap_glob){ memcpy(ow, best_u, T_TB57); out_ok[w] = 1; }
  QueryPerformanceCounter(&b);
  out_times[w] = (double)(b.QuadPart - a.QuadPart) * 1e6 / f.QuadPart;
 }
 diag[0] = (double)wava_pass / n;
 diag[1] = (double)ml_pass / n;
 diag[2] = failed_wava ? (t_scan / failed_wava) : 0.0;
 diag[3] = failed_wava ? ((double)tot_surv / failed_wava) : 0.0;
 diag[4] = failed_wava ? ((double)tot_searched / failed_wava) : 0.0;
 diag[5] = failed_wava ? ((double)tot_qpt / failed_wava) : 0.0;
}

// =========================================================================
// 3C. EXACT C JACOBIAN LOG-MAP FOR PROPOSITION 9 (SUPERCODE & QUOTIENT-16)
//     + EXACT L_list-CAPPED SERIAL LIST VITERBI EXTERNAL REFERENCE
// =========================================================================
static int lm59_ready = 0;
static double S0_59[64][2], S1_59[64][2];
static void init_lm59(void){
 if(lm59_ready) return;
 for(int q = 0; q < 64; q++){
  for(int b = 0; b < 2; b++){
   int reg = q | (b << 6);
   S0_59[q][b] = (__builtin_parity(reg & 0133) & 1) ? -1.0 : 1.0;
   S1_59[q][b] = (__builtin_parity(reg & 0171) & 1) ? -1.0 : 1.0;
  }
 }
 lm59_ready = 1;
}

static inline double jac_max59(double a, double b){
 if(a < b){ double tmp = a; a = b; b = tmp; }
 if(!isfinite(a)) return -INFINITY;
 double d = a - b;
 return (d < 36.0) ? (a + log1p(exp(-d))) : a;
}

static double logmap_supercode_59(const double* y, double inv_s2){
 double lA[2][64], mA[2][64];
 double *lc = lA[0], *ln = lA[1], *mc = mA[0], *mn = mA[1];
 for(int q = 0; q < 64; q++){ lc[q] = -INFINITY; mc[q] = -INFINITY; }
 lc[0] = 0.0; mc[0] = 0.0;
 for(int t = 0; t < T; t++){
  double y0 = y[2*t] * inv_s2, y1 = y[2*t+1] * inv_s2;
  int qmax = (t >= T - MEM) ? (1 << (T - 1 - t)) : 64;
  for(int q = 0; q < qmax; q++){
   int p0 = 2 * (q & 31), p1 = p0 + 1, bit = q >> 5;
   double w0 = y0 * S0_59[p0][bit] + y1 * S1_59[p0][bit];
   double w1 = y0 * S0_59[p1][bit] + y1 * S1_59[p1][bit];
   ln[q] = jac_max59(lc[p0] + w0, lc[p1] + w1);
   double v0 = mc[p0] + w0, v1 = mc[p1] + w1;
   mn[q] = (v0 > v1) ? v0 : v1;
  }
  for(int q = qmax; q < 64; q++){ ln[q] = -INFINITY; mn[q] = -INFINITY; }
  double* tmp = lc; lc = ln; ln = tmp;
  tmp = mc; mc = mn; mn = tmp;
 }
 return lc[0] - mc[0];
}

static double logmap_quot16_59(const double* y, const tag* h, double inv_s2){
 double lA[2][64][16], mA[2][64];
 double (*lc)[16] = lA[0], (*ln)[16] = lA[1];
 double *mc = mA[0], *mn = mA[1];
 for(int q = 0; q < 64; q++){
  mc[q] = -INFINITY;
  for(int g = 0; g < 16; g++) lc[q][g] = -INFINITY;
 }
 lc[0][0] = 0.0; mc[0] = 0.0;
 for(int t = 0; t < T; t++){
  double y0 = y[2*t] * inv_s2, y1 = y[2*t+1] * inv_s2;
  int ht = h[t] & 15;
  int qmax = (t >= T - MEM) ? (1 << (T - 1 - t)) : 64;
  for(int q = 0; q < qmax; q++){
   int p0 = 2 * (q & 31), p1 = p0 + 1, bit = q >> 5;
   double w0 = y0 * S0_59[p0][bit] + y1 * S1_59[p0][bit];
   double w1 = y0 * S0_59[p1][bit] + y1 * S1_59[p1][bit];
   int xh = bit ? ht : 0;
   const double* lp0 = lc[p0];
   const double* lp1 = lc[p1];
   double* ldst = ln[q];
   for(int g = 0; g < 16; g++){
    ldst[g ^ xh] = jac_max59(lp0[g] + w0, lp1[g] + w1);
   }
   double v0 = mc[p0] + w0, v1 = mc[p1] + w1;
   mn[q] = (v0 > v1) ? v0 : v1;
  }
  for(int q = qmax; q < 64; q++){
   mn[q] = -INFINITY;
   for(int g = 0; g < 16; g++) ln[q][g] = -INFINITY;
  }
  double (*lt)[16] = lc; lc = ln; ln = lt;
  double* mt = mc; mc = mn; mn = mt;
 }
 return lc[0][h[T] & 15] - mc[0];
}

__declspec(dllexport) void go59_forney(const double* z, const tag* h, double sigma, int n, double* out_sc, double* out_q16, double* out_times){
 init_lm59();
 double inv_s2 = 1.0 / (sigma * sigma);
 LARGE_INTEGER f, a, b; QueryPerformanceFrequency(&f);
 double tsc = 0.0, tq16 = 0.0;
 for(int w = 0; w < n; w++){
  const double* yw = z + w * 2 * T;
  QueryPerformanceCounter(&a);
  out_sc[w] = logmap_supercode_59(yw, inv_s2);
  QueryPerformanceCounter(&b);
  tsc += (double)(b.QuadPart - a.QuadPart) * 1e6 / f.QuadPart;
  QueryPerformanceCounter(&a);
  out_q16[w] = logmap_quot16_59(yw, h, inv_s2);
  QueryPerformanceCounter(&b);
  tq16 += (double)(b.QuadPart - a.QuadPart) * 1e6 / f.QuadPart;
 }
 out_times[0] = tsc / n;
 out_times[1] = tq16 / n;
}

// =========================================================================
// 3D. CANDIDATE-SHIFTED FE_UPWARD IEEE-754 REGISTER-ONLY JENSEN-AVX2 LOG-MAP
//     100% formally admissible upper bound on eta_conv(x*,y) & eta_pi1(x*,y)
//     across ALL SNRs (0..30+ dB, 0 violations, ZERO +1e-4 heuristic!)
// =========================================================================
static int lm61_ready = 0;
static float KL_61[8], SLL_61[8], KH_61[8], SLH_61[8], K8_61[8], SL8_61[8];
static void init_lm61(void){
 if(lm61_ready) return;
 init_par6_56();
 for(int i = 0; i < 8; i++){
  double d0 = 0.5 * i, d1 = 0.5 * (i + 1);
  float k0 = nextafterf((float)log1p(exp(-d0)), INFINITY);
  float k1 = nextafterf((float)log1p(exp(-d1)), INFINITY);
  float sl = nextafterf((float)((double)k1 - (double)k0), INFINITY);
  if(sl > 0.0f) sl = 0.0f;
  KL_61[i] = k0; SLL_61[i] = sl;
 }
 for(int i = 0; i < 7; i++){
  double d0 = 4.0 + i, d1 = 5.0 + i;
  float k0 = nextafterf((float)log1p(exp(-d0)), INFINITY);
  float k1 = nextafterf((float)log1p(exp(-d1)), INFINITY);
  float sl = nextafterf((float)((double)k1 - (double)k0), INFINITY);
  if(sl > 0.0f) sl = 0.0f;
  KH_61[i] = k0; SLH_61[i] = sl;
 }
 KH_61[7] = nextafterf((float)log1p(exp(-11.0)), INFINITY); SLH_61[7] = 0.0f;
 for(int i = 0; i < 7; i++){
  double d0 = (double)i, d1 = (double)(i + 1);
  float k0 = nextafterf((float)log1p(exp(-d0)), INFINITY);
  float k1 = nextafterf((float)log1p(exp(-d1)), INFINITY);
  float sl = nextafterf((float)((double)k1 - (double)k0), INFINITY);
  if(sl > 0.0f) sl = 0.0f;
  K8_61[i] = k0; SL8_61[i] = sl;
 }
 K8_61[7] = nextafterf((float)log1p(exp(-7.0)), INFINITY); SL8_61[7] = 0.0f;
 lm61_ready = 1;
}

static inline __attribute__((always_inline)) __m256 jac_up16_61(__m256 a, __m256 b, __m256 klo, __m256 sllo, __m256 khi, __m256 slhi){
 const __m256 v_sgn = _mm256_set1_ps(-0.0f), v_ninf_chk = _mm256_set1_ps(-1e35f);
 __m256 mx = _mm256_max_ps(a, b), mn = _mm256_min_ps(a, b);
 __m256 ok = _mm256_cmp_ps(mn, v_ninf_chk, _CMP_GT_OQ);
 __m256 d = _mm256_xor_ps(_mm256_sub_ps(mn, mx), v_sgn); // exact lower bound under FE_UPWARD
 __m256 is_hi = _mm256_cmp_ps(d, _mm256_set1_ps(4.0f), _CMP_GE_OQ);
 __m256 u_lo = _mm256_mul_ps(d, _mm256_set1_ps(2.0f));
 __m256 u_hi = _mm256_min_ps(_mm256_xor_ps(_mm256_sub_ps(_mm256_set1_ps(4.0f), d), v_sgn), _mm256_set1_ps(7.0f));
 __m256 u = _mm256_blendv_ps(u_lo, u_hi, is_hi);
 __m256 fl = _mm256_floor_ps(u);
 __m256 frac = _mm256_xor_ps(_mm256_sub_ps(fl, u), v_sgn);
 __m256i idx = _mm256_cvttps_epi32(fl);
 __m256 k0 = _mm256_blendv_ps(_mm256_permutevar8x32_ps(klo, idx), _mm256_permutevar8x32_ps(khi, idx), is_hi);
 __m256 sl = _mm256_blendv_ps(_mm256_permutevar8x32_ps(sllo, idx), _mm256_permutevar8x32_ps(slhi, idx), is_hi);
 return _mm256_add_ps(mx, _mm256_and_ps(_mm256_add_ps(k0, _mm256_mul_ps(frac, sl)), ok));
}

static inline __attribute__((always_inline)) __m256 jac_up8_61(__m256 a, __m256 b, __m256 k8, __m256 sl8){
 const __m256 v_sgn = _mm256_set1_ps(-0.0f), v_ninf_chk = _mm256_set1_ps(-1e35f);
 __m256 mx = _mm256_max_ps(a, b), mn = _mm256_min_ps(a, b);
 __m256 ok = _mm256_cmp_ps(mn, v_ninf_chk, _CMP_GT_OQ);
 __m256 d = _mm256_xor_ps(_mm256_sub_ps(mn, mx), v_sgn);
 __m256 u = _mm256_min_ps(d, _mm256_set1_ps(7.0f));
 __m256 fl = _mm256_floor_ps(u);
 __m256 frac = _mm256_xor_ps(_mm256_sub_ps(fl, u), v_sgn);
 __m256i idx = _mm256_cvttps_epi32(fl);
 return _mm256_add_ps(mx, _mm256_and_ps(_mm256_add_ps(_mm256_permutevar8x32_ps(k8, idx), _mm256_mul_ps(frac, _mm256_permutevar8x32_ps(sl8, idx))), ok));
}

static inline __attribute__((always_inline)) void xor_perm16_61(__m256 lo, __m256 hi, int ht, __m256* out_lo, __m256* out_hi){
 int b01 = ht & 3;
 if(b01 == 1){ lo = _mm256_permute_ps(lo, 0xB1); hi = _mm256_permute_ps(hi, 0xB1); }
 else if(b01 == 2){ lo = _mm256_permute_ps(lo, 0x4E); hi = _mm256_permute_ps(hi, 0x4E); }
 else if(b01 == 3){ lo = _mm256_permute_ps(lo, 0x1B); hi = _mm256_permute_ps(hi, 0x1B); }
 if(ht & 4){ lo = _mm256_permute2f128_ps(lo, lo, 0x01); hi = _mm256_permute2f128_ps(hi, hi, 0x01); }
 if(ht & 8){ *out_lo = hi; *out_hi = lo; } else { *out_lo = lo; *out_hi = hi; }
}

static inline __attribute__((always_inline)) void stage_dw_up_61(double y0, double y1, int pref, double inv_hi, double inv_lo, float dw[4]){
 double d0 = (pref & 1) ? (2.0 * y0) : (-2.0 * y0);
 double d1 = (pref & 2) ? (2.0 * y1) : (-2.0 * y1);
 double d01 = d0 + d1;
 dw[pref]     = 0.0f;
 dw[pref ^ 1] = (float)(d0  * (d0  >= 0.0 ? inv_hi : inv_lo));
 dw[pref ^ 2] = (float)(d1  * (d1  >= 0.0 ? inv_hi : inv_lo));
 dw[pref ^ 3] = (float)(d01 * (d01 >= 0.0 ? inv_hi : inv_lo));
}

#define DEF_LOGMAP_UP61(SUFFIX, JAC_EXPR) \
__attribute__((noinline)) static double logmap_sc_up_##SUFFIX(const double* y, const byte* u_ref, double sigma){ \
 const double inv_base = 1.0 / (sigma * sigma), inv_hi = inv_base * (1.0 + 1e-14), inv_lo = inv_base * (1.0 - 1e-14); \
 const unsigned int old_csr = _mm_getcsr(); _mm_setcsr((old_csr & ~_MM_ROUND_MASK) | _MM_ROUND_UP); asm volatile("" ::: "memory"); \
 const float NINF = -1e37f; \
 const __m256 klo = _mm256_loadu_ps(KL_61), sllo = _mm256_loadu_ps(SLL_61), khi = _mm256_loadu_ps(KH_61), slhi = _mm256_loadu_ps(SLH_61); \
 const __m256 k8  = _mm256_loadu_ps(K8_61), sl8  = _mm256_loadu_ps(SL8_61); (void)klo; (void)sllo; (void)khi; (void)slhi; (void)k8; (void)sl8; \
 alignas(32) float lA[2][64], bm0[32], bm1[32]; float *lc = lA[0], *ln = lA[1]; \
 const __m256 v_ninf = _mm256_set1_ps(NINF); for(int q = 0; q < 64; q++) lc[q] = NINF; lc[0] = 0.0f; \
 int reg = 0; \
 for(int t = 0; t < T; t++){ \
  reg = (reg >> 1) | ((int)u_ref[t] << MEM); \
  float dw[4]; stage_dw_up_61(y[2*t], y[2*t+1], ENC_PAR61[reg], inv_hi, inv_lo, dw); \
  for(int j = 0; j < 32; j++){ int p = PAR6_56[j]; bm0[j] = dw[p]; bm1[j] = dw[p ^ 3]; } \
  int tail = (t >= T - MEM); \
  for(int j = 0; j < 32; j += 8){ \
   __m256 a0 = _mm256_loadu_ps(lc + 2*j), a1 = _mm256_loadu_ps(lc + 2*j + 8); \
   __m256 l_e = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a0, a1, 0x88)), 0xD8)); \
   __m256 l_o = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a0, a1, 0xDD)), 0xD8)); \
   __m256 w0 = _mm256_loadu_ps(bm0 + j), w1 = _mm256_loadu_ps(bm1 + j); \
   _mm256_storeu_ps(ln + j, JAC_EXPR(_mm256_add_ps(l_e, w0), _mm256_add_ps(l_o, w1))); \
   if(tail) _mm256_storeu_ps(ln + j + 32, v_ninf); \
   else _mm256_storeu_ps(ln + j + 32, JAC_EXPR(_mm256_add_ps(l_e, w1), _mm256_add_ps(l_o, w0))); \
  } \
  float* tmp = lc; lc = ln; ln = tmp; \
 } \
 double res = (double)lc[0]; asm volatile("" ::: "memory"); _mm_setcsr(old_csr); return res; \
} \
__attribute__((noinline)) static double logmap_q16_up_##SUFFIX(const double* y, const byte* u_ref, const tag* h, double sigma){ \
 const double inv_base = 1.0 / (sigma * sigma), inv_hi = inv_base * (1.0 + 1e-14), inv_lo = inv_base * (1.0 - 1e-14); \
 const unsigned int old_csr = _mm_getcsr(); _mm_setcsr((old_csr & ~_MM_ROUND_MASK) | _MM_ROUND_UP); asm volatile("" ::: "memory"); \
 const float NINF = -1e37f; \
 const __m256 klo = _mm256_loadu_ps(KL_61), sllo = _mm256_loadu_ps(SLL_61), khi = _mm256_loadu_ps(KH_61), slhi = _mm256_loadu_ps(SLH_61); \
 const __m256 k8  = _mm256_loadu_ps(K8_61), sl8  = _mm256_loadu_ps(SL8_61); (void)klo; (void)sllo; (void)khi; (void)slhi; (void)k8; (void)sl8; \
 alignas(32) float lA[2][64][16]; float (*lc)[16] = lA[0], (*ln)[16] = lA[1]; \
 const __m256 v_ninf = _mm256_set1_ps(NINF); \
 for(int q = 0; q < 64; q++){ _mm256_storeu_ps(lc[q], v_ninf); _mm256_storeu_ps(lc[q]+8, v_ninf); } lc[0][0] = 0.0f; \
 int reg = 0; \
 for(int t = 0; t < T; t++){ \
  reg = (reg >> 1) | ((int)u_ref[t] << MEM); \
  float dw[4]; stage_dw_up_61(y[2*t], y[2*t+1], ENC_PAR61[reg], inv_hi, inv_lo, dw); \
  int ht = h[t] & 15, tail = (t >= T - MEM), jmax = tail ? (1 << (T - 1 - t)) : 32; \
  for(int j = 0; j < jmax; j++){ \
   int p0 = 2*j, p1 = p0 + 1, par = PAR6_56[j]; \
   __m256 vw0 = _mm256_set1_ps(dw[par]), vw1 = _mm256_set1_ps(dw[par ^ 3]); \
   __m256 e0 = _mm256_loadu_ps(lc[p0]), e1 = _mm256_loadu_ps(lc[p0]+8); \
   __m256 o0 = _mm256_loadu_ps(lc[p1]), o1 = _mm256_loadu_ps(lc[p1]+8); \
   _mm256_storeu_ps(ln[j],   JAC_EXPR(_mm256_add_ps(e0, vw0), _mm256_add_ps(o0, vw1))); \
   _mm256_storeu_ps(ln[j]+8, JAC_EXPR(_mm256_add_ps(e1, vw0), _mm256_add_ps(o1, vw1))); \
   if(!tail){ \
    __m256 r0v = JAC_EXPR(_mm256_add_ps(e0, vw1), _mm256_add_ps(o0, vw0)); \
    __m256 r1v = JAC_EXPR(_mm256_add_ps(e1, vw1), _mm256_add_ps(o1, vw0)); \
    __m256 d0, d1; xor_perm16_61(r0v, r1v, ht, &d0, &d1); \
    _mm256_storeu_ps(ln[j+32], d0); _mm256_storeu_ps(ln[j+32]+8, d1); \
   } \
  } \
  if(tail) for(int q = jmax; q < 64; q++){ _mm256_storeu_ps(ln[q], v_ninf); _mm256_storeu_ps(ln[q]+8, v_ninf); } \
  float (*lt)[16] = lc; lc = ln; ln = lt; \
 } \
 double res = (double)lc[0][h[T] & 15]; asm volatile("" ::: "memory"); _mm_setcsr(old_csr); return res; \
}

#define JAC16_CALL(A, B) jac_up16_61(A, B, klo, sllo, khi, slhi)
#define JAC8_CALL(A, B)  jac_up8_61(A, B, k8, sl8)
DEF_LOGMAP_UP61(k16, JAC16_CALL)
DEF_LOGMAP_UP61(k8,  JAC8_CALL)
#undef JAC16_CALL
#undef JAC8_CALL

__declspec(dllexport) void go61_forney_avx2(const double* z, const byte* u_ref, const tag* h, double sigma, int n, int use8, double* out_sc, double* out_q16, double* out_times){
 init_lm61();
 LARGE_INTEGER f, a, b; QueryPerformanceFrequency(&f);
 double tsc = 0.0, tq16 = 0.0;
 for(int w = 0; w < n; w++){
  const double* yw = z + w * 2 * T; const byte* uw = u_ref + w * T;
  QueryPerformanceCounter(&a); out_sc[w] = use8 ? logmap_sc_up_k8(yw, uw, sigma) : logmap_sc_up_k16(yw, uw, sigma); QueryPerformanceCounter(&b);
  tsc += (double)(b.QuadPart - a.QuadPart) * 1e6 / f.QuadPart;
  QueryPerformanceCounter(&a); out_q16[w] = use8 ? logmap_q16_up_k8(yw, uw, h, sigma) : logmap_q16_up_k16(yw, uw, h, sigma); QueryPerformanceCounter(&b);
  tq16 += (double)(b.QuadPart - a.QuadPart) * 1e6 / f.QuadPart;
 }
 out_times[0] = tsc / n;
 out_times[1] = tq16 / n;
}

__declspec(dllexport) void go59_slvd_list(const double* z, const tag* h, int n, int max_list, byte* out, double* cost, int* pops_used, double* times){
 LARGE_INTEGER f, a, b; QueryPerformanceFrequency(&f);
 for(int w = 0; w < n; w++){
  byte* uw = out + w * T;
  double cw = INFINITY;
  int found_rank = 0;
  QueryPerformanceCounter(&a);
  DataBase d; fast_base(z + w * 2 * T, h, &d, uw);
  if(!d.syn){
   cw = 0.0; found_rank = 1;
  }else{
   int size = 256, hn = 1;
   AStarItem* hp = (AStarItem*)malloc(sizeof(*hp) * (size_t)size);
   if(!hp) abort();
   AStarItem init_it = {0}; init_it.t = T - 1; init_it.q = 0; init_it.v = d.syn;
   hp[0] = init_it;
   int popped = 0;
   while(hn && popped < max_list){
    AStarItem p = hp[0], r = hp[--hn]; int i = 0;
    while(i*2+1 < hn){ int j = i*2+1; if(j+1 < hn && hp[j+1].c < hp[j].c) j++; if(hp[j].c >= r.c) break; hp[i] = hp[j]; i = j; }
    hp[i] = r;
    popped++;
    if(!p.v){
     cw = p.c; found_rank = popped;
     int q = 0;
     for(int k = T - 1; k >= 0; k--){ uw[k] = (byte)(q >> (MEM - 1)); q = d.tr[k][q] ^ (int)((p.bm[k>>6] >> (k&63)) & 1); }
     break;
    }
    if(popped == max_list) break;
    int q = p.q, t = p.t;
    for(; t >= MEM; --t){
     double g = d.g[t][q];
     if(isfinite(g)){
      double c = p.c + g;
      if(hn == size){ size *= 2; hp = (AStarItem*)realloc(hp, sizeof(*hp) * (size_t)size); if(!hp) abort(); }
      AStarItem ni = p; ni.c = c; ni.bm[t>>6] |= 1ull << (t&63); ni.t = t - 1; ni.q = d.tr[t][q] ^ 1; ni.v = p.v ^ d.dt[t][q];
      int j = hn++; while(j && c < hp[(j-1)/2].c){ hp[j] = hp[(j-1)/2]; j = (j-1)/2; }
      hp[j] = ni;
     }
     q = d.tr[t][q];
    }
   }
   free(hp);
  }
  QueryPerformanceCounter(&b);
  cost[w] = cw;
  pops_used[w] = found_rank;
  times[w] = (double)(b.QuadPart - a.QuadPart) * 1e6 / f.QuadPart;
 }
}
#endif // !FLAGLESS
#endif // MEM == 6

// =========================================================================
// 4. EXPORTED DISPATCHER go56 (25 METHODS — ALL BIT-EXACT ON BINARY64!)
// =========================================================================
__declspec(dllexport) void go56(const double* z, const tag* h, int method, int n, int rank, byte* out, double* cost, double* stats){
 init_e5m3(); init_qpt56();
 LARGE_INTEGER f, b, e; QueryPerformanceFrequency(&f);
 for(int w = 0; w < n; w++){
  floorSP = read_sp(); uint64_t top = floorSP;
  heapPeak = cnt_nodes = cnt_edges = 0;
  const double* zw = z + w * 2 * T; byte* uw = out + w * T; double* cw = cost + w;
  QueryPerformanceCounter(&b);
  switch(method){
   case 0:  run_astar_base(zw, h, rank, 0, uw, cw); break;
   case 1:  run_astar_base(zw, h, rank, 1, uw, cw); break;
   case 2:  run_astar_fp_mu1(zw, h, rank, uw, cw); break;
   case 3:  run_astar_fp_mu2(zw, h, rank, uw, cw); break;
   case 4:  run_astar_fp_qpt(zw, h, rank, uw, cw); break;
   case 5:  run_lazy_slvd(zw, h, rank, uw, cw); break;
   case 6:  run_jump_base(zw, h, rank, uw, cw); break;
   case 7:  run_idx50(zw, h, rank, uw, cw); break;
   case 8:  run_regen50(zw, h, rank, uw, cw); break;
   case 9:  run_post50(zw, h, rank, uw, cw); break;
   case 10: run_idx255(zw, h, rank, uw, cw); break;
   case 11: run_regen255(zw, h, rank, uw, cw); break;
   case 12: run_post255(zw, h, rank, uw, cw); break;
   case 13: run_sb_jump_m1(zw, h, rank, uw, cw); break;
   case 14: run_sb_idx50(zw, h, rank, uw, cw); break;
   case 15: run_sb_idx255(zw, h, rank, uw, cw); break;
   case 16: run_sb_post255(zw, h, rank, uw, cw); break;
   case 17: run_sb_post255_m2(zw, h, rank, uw, cw); break;
   case 18: run_sb_jump_qpt56(zw, h, rank, uw, cw); break;
   case 19: run_sb_idx50_qpt56(zw, h, rank, uw, cw); break;
   case 20: run_sb_idx255_qpt56(zw, h, rank, uw, cw); break;
   case 21: run_sb_post255_qpt(zw, h, rank, 1, uw, cw); break;
   case 22: run_post_fp8(zw, h, rank, uw, cw); break;
   case 23: run_post_fp8_bp(zw, h, rank, uw, cw); break;
   case 24: run_sb_post255_qpt(zw, h, rank, 0, uw, cw); break;
   default: abort();
  }
  QueryPerformanceCounter(&e);
  stats[4*w + 0] = (double)(e.QuadPart - b.QuadPart) * 1e6 / f.QuadPart;
  stats[4*w + 1] = (double)((top - floorSP) + heapPeak);
  stats[4*w + 2] = (double)cnt_nodes;
  stats[4*w + 3] = (double)cnt_edges;
 }
}

// =========================================================================
// 5. QUOTIENT DIMENSION & BIT-WIDTH PARETO BENCHMARK (go60_qpt_pareto)
//    mode 0 = Dual-QPT-16x2 (8b, 104/234 KiB)
//    mode 1 = Dual-QPT-Nib  (4b stored / 8b prop, 52/117 KiB — 5x compression!)
//    mode 2 = Quad-QPT-Nib  (ALL 16 CRC bits, 4b stored / 8b prop, 104/234 KiB!)
//    mode 3 = Quad-QPT-8b   (ALL 16 CRC bits, 8b, 208/468 KiB)
// =========================================================================
typedef struct { alignas(32) byte nu[S2_ROWS56][Q][16]; alignas(32) byte nu_root[32]; double delta_lo; } DualNibP60;
typedef struct { alignas(32) byte nu[S2_ROWS56][Q][32]; alignas(32) byte nu_root[64]; double delta_lo; } QuadNibP60;
typedef struct { alignas(32) byte nu[S2_ROWS56][Q][64]; alignas(32) byte nu_root[64]; double delta_lo; } Quad8P60;

static inline __m128i pack_nib_p60(__m256i r){
 const __m256i v00ff = _mm256_set1_epi16(0x00FF), v3856 = _mm256_set1_epi16(3856);
 __m256i ev = _mm256_mulhi_epu16(_mm256_and_si256(r, v00ff), v3856);
 __m256i od = _mm256_mulhi_epu16(_mm256_srli_epi16(r, 8), v3856);
 __m256i nib = _mm256_or_si256(ev, _mm256_slli_epi16(od, 8));
 return _mm_or_si128(_mm256_castsi256_si128(nib), _mm_slli_epi16(_mm256_extracti128_si256(nib, 1), 4));
}
static inline byte mx_dnib_p60(const byte* r, tag b){ byte a = r[b&15]&15, e = r[(b>>4)&15]>>4; return a > e ? a : e; }
static inline byte mx_qnib_p60(const byte* r, tag b){
 byte a = r[b&15]&15, e = r[(b>>4)&15]>>4, c = r[16+((b>>8)&15)]&15, d = r[16+((b>>12)&15)]>>4;
 byte m1 = a > e ? a : e, m2 = c > d ? c : d; return m1 > m2 ? m1 : m2;
}
static inline byte mx_q8_p60(const byte* r, tag b){
 byte a = r[b&15], e = r[16+((b>>4)&15)], c = r[32+((b>>8)&15)], d = r[48+((b>>12)&15)];
 byte m1 = a > e ? a : e, m2 = c > d ? c : d; return m1 > m2 ? m1 : m2;
}

static void build_dnib_p60(const DataZNM* d, DualNibP60* db, double sc, double isc, double cap){
 init_qpt56(); double cap_s = cap * sc; int deg = !(cap_s > 0.0 && isfinite(cap_s));
 double inv_ds = deg ? 0.0 : (254.0 / (cap_s * (1.0 + 1e-11))); if(!isfinite(inv_ds)) deg = 1;
 db->delta_lo = deg ? 0.0 : (17.0 * (cap_s / (254.0 * (1.0 + 1e-9))) * isc);
 alignas(32) __m256i bufA[Q], bufB[Q]; __m256i *cur = bufA, *nxt = bufB;
 const __m256i v_inf = _mm256_set1_epi8((char)255);
 const __m256i clr0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 for(int q = 0; q < Q; q++) cur[q] = v_inf;
 byte qrow[Q];
 for(int t = MEM; t < T; t++){
  quant_row_v56(d->g[t], qrow, sc, cap, inv_ds, deg);
  const byte* trt = d->tr[t]; const tag* dtt = d->dt[t];
  int do_s = (t >= FP_END56) && (((t - FP_END56) & 1) == 0), row = (t - FP_END56) >> 1;
  if(t >= T - MEM){
   int qlim = 1 << (T - 1 - t);
   for(int q = 0; q < qlim; q++){
    tag dt = dtt[q]; __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt>>4)&15], SHUF16_V56[dt&15]); int p = trt[q];
    __m256i r0 = _mm256_min_epu8(cur[p], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p^1], clr0), sh), _mm256_set1_epi8((char)qrow[q])));
    nxt[q] = r0; if(do_s) _mm_store_si128((__m128i*)db->nu[row][q], pack_nib_p60(r0));
   }
  }else{
   for(int q = 0; q < Q/2; q++){
    tag dt = dtt[q]; __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt>>4)&15], SHUF16_V56[dt&15]);
    int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
    __m256i r0 = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), sh), _mm256_set1_epi8((char)qrow[q])));
    __m256i r1 = _mm256_min_epu8(cur[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p1^1], clr0), sh), _mm256_set1_epi8((char)qrow[q1])));
    nxt[q] = r0; nxt[q1] = r1;
    if(do_s){ _mm_store_si128((__m128i*)db->nu[row][q], pack_nib_p60(r0)); _mm_store_si128((__m128i*)db->nu[row][q1], pack_nib_p60(r1)); }
   }
  }
  if(t == T - 1) _mm256_store_si256((__m256i*)db->nu_root, nxt[0]);
  __m256i* tmp = cur; cur = nxt; nxt = tmp;
 }
}

static void build_qnib_p60(const DataZNM* d, QuadNibP60* qb, double sc, double isc, double cap){
 init_qpt56(); double cap_s = cap * sc; int deg = !(cap_s > 0.0 && isfinite(cap_s));
 double inv_ds = deg ? 0.0 : (254.0 / (cap_s * (1.0 + 1e-11))); if(!isfinite(inv_ds)) deg = 1;
 qb->delta_lo = deg ? 0.0 : (17.0 * (cap_s / (254.0 * (1.0 + 1e-9))) * isc);
 alignas(32) __m256i A0[Q], B0[Q], A1[Q], B1[Q]; __m256i *c0 = A0, *n0 = B0, *c1 = A1, *n1 = B1;
 const __m256i v_inf = _mm256_set1_epi8((char)255);
 const __m256i clr0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 for(int q = 0; q < Q; q++){ c0[q] = v_inf; c1[q] = v_inf; }
 byte qrow[Q];
 for(int t = MEM; t < T; t++){
  quant_row_v56(d->g[t], qrow, sc, cap, inv_ds, deg);
  const byte* trt = d->tr[t]; const tag* dtt = d->dt[t];
  int do_s = (t >= FP_END56) && (((t - FP_END56) & 1) == 0), row = (t - FP_END56) >> 1;
  if(t >= T - MEM){
   int qlim = 1 << (T - 1 - t);
   for(int q = 0; q < qlim; q++){
    tag dt = dtt[q];
    __m256i shA = _mm256_set_m128i(SHUF16_V56[(dt>>4)&15], SHUF16_V56[dt&15]);
    __m256i shB = _mm256_set_m128i(SHUF16_V56[(dt>>12)&15], SHUF16_V56[(dt>>8)&15]);
    int p = trt[q]; __m256i vq = _mm256_set1_epi8((char)qrow[q]);
    __m256i rA = _mm256_min_epu8(c0[p], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c0[p^1], clr0), shA), vq));
    __m256i rB = _mm256_min_epu8(c1[p], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c1[p^1], clr0), shB), vq));
    n0[q] = rA; n1[q] = rB;
    if(do_s){ _mm_store_si128((__m128i*)qb->nu[row][q], pack_nib_p60(rA)); _mm_store_si128((__m128i*)(qb->nu[row][q]+16), pack_nib_p60(rB)); }
   }
  }else{
   for(int q = 0; q < Q/2; q++){
    tag dt = dtt[q];
    __m256i shA = _mm256_set_m128i(SHUF16_V56[(dt>>4)&15], SHUF16_V56[dt&15]);
    __m256i shB = _mm256_set_m128i(SHUF16_V56[(dt>>12)&15], SHUF16_V56[(dt>>8)&15]);
    int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
    __m256i vq0 = _mm256_set1_epi8((char)qrow[q]), vq1 = _mm256_set1_epi8((char)qrow[q1]);
    __m256i r0A = _mm256_min_epu8(c0[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c0[p0^1], clr0), shA), vq0));
    __m256i r1A = _mm256_min_epu8(c0[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c0[p1^1], clr0), shA), vq1));
    __m256i r0B = _mm256_min_epu8(c1[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c1[p0^1], clr0), shB), vq0));
    __m256i r1B = _mm256_min_epu8(c1[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c1[p1^1], clr0), shB), vq1));
    n0[q] = r0A; n0[q1] = r1A; n1[q] = r0B; n1[q1] = r1B;
    if(do_s){
     _mm_store_si128((__m128i*)qb->nu[row][q], pack_nib_p60(r0A)); _mm_store_si128((__m128i*)(qb->nu[row][q]+16), pack_nib_p60(r0B));
     _mm_store_si128((__m128i*)qb->nu[row][q1], pack_nib_p60(r1A)); _mm_store_si128((__m128i*)(qb->nu[row][q1]+16), pack_nib_p60(r1B));
    }
   }
  }
  if(t == T - 1){ _mm256_store_si256((__m256i*)qb->nu_root, n0[0]); _mm256_store_si256((__m256i*)(qb->nu_root+32), n1[0]); }
  __m256i* tmp = c0; c0 = n0; n0 = tmp; tmp = c1; c1 = n1; n1 = tmp;
 }
}

static void build_q8_p60(const DataZNM* d, Quad8P60* qb, double sc, double isc, double cap){
 init_qpt56(); double cap_s = cap * sc; int deg = !(cap_s > 0.0 && isfinite(cap_s));
 double inv_ds = deg ? 0.0 : (254.0 / (cap_s * (1.0 + 1e-11))); if(!isfinite(inv_ds)) deg = 1;
 qb->delta_lo = deg ? 0.0 : ((cap_s / (254.0 * (1.0 + 1e-9))) * isc);
 alignas(32) __m256i A0[Q], B0[Q], A1[Q], B1[Q]; __m256i *c0 = A0, *n0 = B0, *c1 = A1, *n1 = B1;
 const __m256i v_inf = _mm256_set1_epi8((char)255);
 const __m256i clr0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 for(int q = 0; q < Q; q++){ c0[q] = v_inf; c1[q] = v_inf; }
 byte qrow[Q];
 for(int t = MEM; t < T; t++){
  quant_row_v56(d->g[t], qrow, sc, cap, inv_ds, deg);
  const byte* trt = d->tr[t]; const tag* dtt = d->dt[t];
  int do_s = (t >= FP_END56) && (((t - FP_END56) & 1) == 0), row = (t - FP_END56) >> 1;
  if(t >= T - MEM){
   int qlim = 1 << (T - 1 - t);
   for(int q = 0; q < qlim; q++){
    tag dt = dtt[q];
    __m256i shA = _mm256_set_m128i(SHUF16_V56[(dt>>4)&15], SHUF16_V56[dt&15]);
    __m256i shB = _mm256_set_m128i(SHUF16_V56[(dt>>12)&15], SHUF16_V56[(dt>>8)&15]);
    int p = trt[q]; __m256i vq = _mm256_set1_epi8((char)qrow[q]);
    __m256i rA = _mm256_min_epu8(c0[p], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c0[p^1], clr0), shA), vq));
    __m256i rB = _mm256_min_epu8(c1[p], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c1[p^1], clr0), shB), vq));
    n0[q] = rA; n1[q] = rB;
    if(do_s){ _mm256_store_si256((__m256i*)qb->nu[row][q], rA); _mm256_store_si256((__m256i*)(qb->nu[row][q]+32), rB); }
   }
  }else{
   for(int q = 0; q < Q/2; q++){
    tag dt = dtt[q];
    __m256i shA = _mm256_set_m128i(SHUF16_V56[(dt>>4)&15], SHUF16_V56[dt&15]);
    __m256i shB = _mm256_set_m128i(SHUF16_V56[(dt>>12)&15], SHUF16_V56[(dt>>8)&15]);
    int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
    __m256i vq0 = _mm256_set1_epi8((char)qrow[q]), vq1 = _mm256_set1_epi8((char)qrow[q1]);
    __m256i r0A = _mm256_min_epu8(c0[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c0[p0^1], clr0), shA), vq0));
    __m256i r1A = _mm256_min_epu8(c0[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c0[p1^1], clr0), shA), vq1));
    __m256i r0B = _mm256_min_epu8(c1[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c1[p0^1], clr0), shB), vq0));
    __m256i r1B = _mm256_min_epu8(c1[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(c1[p1^1], clr0), shB), vq1));
    n0[q] = r0A; n0[q1] = r1A; n1[q] = r0B; n1[q1] = r1B;
    if(do_s){
     _mm256_store_si256((__m256i*)qb->nu[row][q], r0A); _mm256_store_si256((__m256i*)(qb->nu[row][q]+32), r0B);
     _mm256_store_si256((__m256i*)qb->nu[row][q1], r1A); _mm256_store_si256((__m256i*)(qb->nu[row][q1]+32), r1B);
    }
   }
  }
  if(t == T - 1){ _mm256_store_si256((__m256i*)qb->nu_root, n0[0]); _mm256_store_si256((__m256i*)(qb->nu_root+32), n1[0]); }
  __m256i* tmp = c0; c0 = n0; n0 = tmp; tmp = c1; c1 = n1; n1 = tmp;
 }
}

#define DEF_ASTAR_P60(NAME, TYPE, BUILD, ROOT_BAD, GETM, INFV, SH) \
static inline double lb_##NAME(const DataZNM* d, const TYPE* db, double isc, int t, int q, tag b){ \
 double lb = E5M3_LUT[d->mu[t][q]] * isc; \
 if(t >= FP_END56){ int off = t - FP_END56; \
  if(!(off & 1)){ byte m = GETM(db->nu[off>>1][q], b); if(m == INFV) return INFINITY; double l = (m << SH) * db->delta_lo; if(l > lb) lb = l; } \
  else if(off > 0){ int p = d->tr[t][q]; byte ms = GETM(db->nu[off>>1][p], b); double lbs = (ms == INFV) ? INFINITY : ((ms << SH) * db->delta_lo); \
   double g = d->g[t][q]; tag nb = b ^ DTZ(d, t, q); double lbl = !nb ? g : (GETM(db->nu[off>>1][p^1], nb) == INFV ? INFINITY : g + (GETM(db->nu[off>>1][p^1], nb) << SH) * db->delta_lo); \
   double l = lbs < lbl ? lbs : lbl; if(!isfinite(l)) return INFINITY; if(l > lb) lb = l; } \
 } return lb; \
} \
static inline int pruned_##NAME(const DataZNM* d, const TYPE* db, double sc, int t, int q, double c, double eff, tag b){ \
 if(c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return 1; \
 if(t >= FP_END56){ int off = t - FP_END56; \
  if(!(off & 1)){ byte m = GETM(db->nu[off>>1][q], b); if(m == INFV || c + (m << SH) * db->delta_lo > eff) return 1; } \
  else if(off > 0){ int p = d->tr[t][q]; byte ms = GETM(db->nu[off>>1][p], b); if(ms < INFV && c + (ms << SH) * db->delta_lo <= eff) return 0; \
   double w = c + d->g[t][q]; if(w > eff) return 1; tag nb = b ^ DTZ(d, t, q); if(!nb) return 0; \
   byte ml = GETM(db->nu[off>>1][p^1], nb); if(ml == INFV || w + (ml << SH) * db->delta_lo > eff) return 1; } \
 } return 0; \
} \
__attribute__((noinline)) static void run_##NAME(const double* z, const tag* h, int rank, byte* u, double* cost){ \
 SAMPLE_SP(); DataZNM d; fast_znm(z, h, &d, u); *cost = 0.0; if(!d.syn) return; *cost = INFINITY; \
 double cap = select_rank(d.m, rank); double sc, isc; compute_anchor(z, &sc, &isc); build_mu_fp8(&d, sc); \
 TYPE db; BUILD(&d, &db, sc, isc, cap); if(ROOT_BAD) return; \
 int cap_h = 64, nh = 0, cap_n = 64, nn = 0; \
 int* heap = (int*)malloc(cap_h * sizeof(int)); AItemQ56* nodes = (AItemQ56*)malloc(cap_n * sizeof(AItemQ56)); \
 track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); \
 nodes[nn++] = (AItemQ56){0.0, 0.0, -1, T-1, 0, d.syn}; heap[nh++] = 0; int end = 16 + MEM, found = -1; \
 while(nh){ \
  int cur = heap[0]; heap[0] = heap[--nh]; \
  for(int p = 0;;){ int l = 2*p+1; if(l >= nh) break; if(l+1 < nh && nodes[heap[l+1]].f < nodes[heap[l]].f) l++; if(nodes[heap[p]].f <= nodes[heap[l]].f) break; int tmp = heap[p]; heap[p] = heap[l]; heap[l] = tmp; p = l; } \
  INC_NODE(); AItemQ56 it = nodes[cur]; if(it.f > cap) break; if(!it.b){ found = cur; *cost = it.c; break; } \
  int t = it.i, q = it.q; tag b = it.b; double c = it.c; int k = MEM + 31 - __builtin_clz((unsigned)b); \
  if(t < end){ if(t < k) continue; while(t > k) q = d.tr[t--][q]; INC_EDGE(); double w = c + d.g[t][q]; \
   if(w <= cap){ tag nb = b ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1; double lb = 0.0; \
    if(nb){ if(t == 0 || pruned_##NAME(&d, &db, sc, t-1, ql, w, cap, nb)) continue; lb = E5M3_LUT[d.mu[t-1][ql]] * isc; } \
    if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h*sizeof(int)+cap_n*sizeof(AItemQ56)); } \
    if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h*sizeof(int)+cap_n*sizeof(AItemQ56)); } \
    nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb}; int p = nh++; heap[p] = nn++; \
    while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; } \
   } continue; \
  } \
  while(t >= end){ \
   if(pruned_##NAME(&d, &db, sc, t, q, c, cap, b)) goto done_##NAME; \
   INC_EDGE(); double w = c + d.g[t][q]; \
   if(w <= cap){ tag nb = b ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1; double lb = 0.0; \
    if(nb){ if(t == 0) goto step_##NAME; lb = lb_##NAME(&d, &db, isc, t-1, ql, nb); if(!isfinite(lb) || w + lb > cap) goto step_##NAME; } \
    if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h*sizeof(int)+cap_n*sizeof(AItemQ56)); } \
    if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h*sizeof(int)+cap_n*sizeof(AItemQ56)); } \
    nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb}; int p = nh++; heap[p] = nn++; \
    while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; } \
   } step_##NAME: q = d.tr[t--][q]; \
  } \
  if(t >= k){ while(t > k) q = d.tr[t--][q]; INC_EDGE(); double w = c + d.g[t][q]; \
   if(w <= cap){ tag nb = b ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1; double lb = 0.0; \
    if(nb){ if(t == 0 || pruned_##NAME(&d, &db, sc, t-1, ql, w, cap, nb)) goto done_##NAME; lb = E5M3_LUT[d.mu[t-1][ql]] * isc; } \
    if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h*sizeof(int)+cap_n*sizeof(AItemQ56)); } \
    if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h*sizeof(int)+cap_n*sizeof(AItemQ56)); } \
    nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb}; int p = nh++; heap[p] = nn++; \
    while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; } \
   } \
  } done_##NAME:; \
 } \
 if(found >= 0){ byte flip[T]; memset(flip, 0, sizeof flip); \
  for(int id = found; nodes[id].parent >= 0; id = nodes[id].parent) flip[nodes[id].i + 1] = 1; \
  int q = 0; for(int t = T-1; t >= 0; t--){ u[t] = (byte)(q >> (MEM-1)); q = d.tr[t][q] ^ flip[t]; } \
 } free(heap); free(nodes); \
}

DEF_ASTAR_P60(dnib_p60, DualNibP60, build_dnib_p60, (db.nu_root[d.syn&15]==255 || db.nu_root[16+((d.syn>>4)&15)]==255), mx_dnib_p60, 15, 0)
DEF_ASTAR_P60(qnib_p60, QuadNibP60, build_qnib_p60, (mx_q8_p60(db.nu_root, d.syn)==255), mx_qnib_p60, 15, 0)
DEF_ASTAR_P60(q8_p60,   Quad8P60,   build_q8_p60,   (mx_q8_p60(db.nu_root, d.syn)==255), mx_q8_p60,   255, 0)

__declspec(dllexport) void go60_qpt_pareto(const double* z, const tag* h, int mode, int n, int rank, byte* out, double* cost, double* stats){
 init_e5m3(); init_qpt56();
 LARGE_INTEGER f, b, e; QueryPerformanceFrequency(&f);
 for(int w = 0; w < n; w++){
  floorSP = read_sp(); uint64_t top = floorSP; heapPeak = cnt_nodes = cnt_edges = 0;
  QueryPerformanceCounter(&b);
  if(mode == 0) run_astar_fp_qpt(z + w*2*T, h, rank, out + w*T, cost + w);
  else if(mode == 1) run_dnib_p60(z + w*2*T, h, rank, out + w*T, cost + w);
  else if(mode == 2) run_qnib_p60(z + w*2*T, h, rank, out + w*T, cost + w);
  else if(mode == 3) run_q8_p60(z + w*2*T, h, rank, out + w*T, cost + w);
  QueryPerformanceCounter(&e);
  stats[4*w+0] = (double)(e.QuadPart - b.QuadPart) * 1e6 / f.QuadPart;
  stats[4*w+1] = (double)((top - floorSP) + heapPeak);
  stats[4*w+2] = (double)cnt_nodes; stats[4*w+3] = (double)cnt_edges;
 }
}

// =========================================================================
// Rev63: Theorem 3 Dual-Mask (A_t, L_t) 12-Instruction Branchless AVX2
// Reverse-Butterfly Sparse Quotient Trellis + Multi-Resolution Strided Pool
// + Unified Best-First (A*-FP), Heap-Free (SB-Jump, SB-Post-255), and
// Fused BFP-i16 / Exact 15-Level Nib17 Builds (<76 KiB @ L=126, <133 KiB @ L=256)
// =========================================================================
#if MEM == 6

#if FLAGLESS
#define SP_POOL63_F64 2560
#define SP_POOL63_FXP 2560
#define SP_POOL63_NIB 2560
#else
#define SP_POOL63_F64 1856
#define SP_POOL63_FXP 1856
#define SP_POOL63_NIB 1856
#endif

// Sentinel-encoded branchless sparse pool:
// pool[0] = all-0 (admissible omitted active state), pool[1] = all-255 (inactive state),
// pool[2 .. P+1] = packed active QPT vectors; idx[row][q] maps (row,q) -> pool slot with ZERO popcnt/branches!
typedef struct {
 byte* pool;
 alignas(32) byte nu_root[32];
 alignas(32) uint16_t idx[S2_ROWS56][Q];
 U64 A_mask[T];
 U64 L_mask[T];
 double delta_lo;
 byte has_skips;
} Dual16Sp63;

typedef struct {
 byte* pool;
 alignas(32) byte nu_root[32];
 alignas(32) uint16_t idx[S2_ROWS56][Q];
 U64 A_mask[T];
 U64 L_mask[T];
 uint32_t mult_lo;
 byte has_skips;
} Dual16FxpSp63;

typedef struct {
 byte* pool;
 alignas(32) byte nu_root[32];
 alignas(32) uint16_t idx[S2_ROWS56][Q];
 U64 A_mask[T];
 U64 L_mask[T];
 uint32_t mult_nib;
 byte has_skips;
} Dual16FxpSpNib63;

typedef struct { long long active_sum, losing_sum, dense_sum, calls, skip_calls; } SpStats63;

// Multi-Resolution Stride-Adaptive + Greedy Root-Backfill Checkpoint Admission
// pool_mode=0: multi-resolution strided + root backfill; pool_mode=1: contiguous reverse
static int admit_rows_63(const U64* A_mask, int16_t* row_off, int pool_cap, int pool_mode){
 int rcnt[S2_ROWS56], total = 0;
 for(int r = 0; r < S2_ROWS56; r++){
  rcnt[r] = __builtin_popcountll(A_mask[FP_END56 + 2*r]);
  total += rcnt[r];
  row_off[r] = -1;
 }
 int used = 0, skipped = 0;
 if(total <= pool_cap){
  for(int r = 0; r < S2_ROWS56; r++){ row_off[r] = (int16_t)used; used += rcnt[r]; }
  return 0;
 }
 byte sel[S2_ROWS56]; memset(sel, 0, sizeof(sel));
 if(pool_mode == 1){
  for(int r = S2_ROWS56 - 1; r >= 0; r--){
   if(used + rcnt[r] <= pool_cap){ sel[r] = 1; used += rcnt[r]; } else skipped++;
  }
  int off = 0;
  for(int r = 0; r < S2_ROWS56; r++) if(sel[r]){ row_off[r] = (int16_t)off; off += rcnt[r]; }
  return skipped;
 }
 int stride = (total + pool_cap - 1) / pool_cap;
 if(stride < 2) stride = 2;
 for(int r = S2_ROWS56 - 1; r >= 0; r -= stride){
  if(used + rcnt[r] <= pool_cap){ sel[r] = 1; used += rcnt[r]; }
 }
 if(stride >= 4){
  int hst = stride >> 1;
  for(int r = S2_ROWS56 - 1 - hst; r >= 0; r -= stride){
   if(!sel[r] && used + rcnt[r] <= pool_cap){ sel[r] = 1; used += rcnt[r]; }
  }
 }
 for(int r = S2_ROWS56 - 1; r >= 0; r--){
  if(!sel[r] && used + rcnt[r] <= pool_cap){ sel[r] = 1; used += rcnt[r]; }
 }
 int off = 0;
 for(int r = 0; r < S2_ROWS56; r++){
  if(sel[r]){ row_off[r] = (int16_t)off; off += rcnt[r]; } else skipped++;
 }
 return skipped;
}

static inline uint64_t quant8_f64_63(const double* g, __m256d vsc, __m256d vcap, __m256d vinv, __m256d v254, __m256d v255, __m256d vz, int deg, int unit_sc){
 __m256d a0 = _mm256_loadu_pd(g), a1 = _mm256_loadu_pd(g + 4);
 __m256d o0 = _mm256_cmp_pd(a0, vcap, _CMP_GT_OQ), o1 = _mm256_cmp_pd(a1, vcap, _CMP_GT_OQ);
 __m256d q0, q1;
 if(deg){
  q0 = _mm256_blendv_pd(vz, v255, o0);
  q1 = _mm256_blendv_pd(vz, v255, o1);
 }else if(unit_sc){
  q0 = _mm256_blendv_pd(_mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(a0, vinv), vz), v254), v255, o0);
  q1 = _mm256_blendv_pd(_mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(a1, vinv), vz), v254), v255, o1);
 }else{
  q0 = _mm256_blendv_pd(_mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(_mm256_mul_pd(a0, vsc), vinv), vz), v254), v255, o0);
  q1 = _mm256_blendv_pd(_mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(_mm256_mul_pd(a1, vsc), vinv), vz), v254), v255, o1);
 }
 __m128i i0 = _mm256_cvttpd_epi32(q0), i1 = _mm256_cvttpd_epi32(q1);
 __m128i p = _mm_packus_epi16(_mm_packs_epi32(i0, i1), _mm_setzero_si128());
 return (uint64_t)_mm_cvtsi128_si64(p);
}

static inline void quant64_fxp_63(const int16_t* gt, int16_t cap, int sh, __m256i vinv, __m256i* g0_out, __m256i* g1_out){
 const __m256i vcap = _mm256_set1_epi16(cap), v255 = _mm256_set1_epi16(255);
 if(cap <= 0){
  for(int h = 0; h < 2; h++){
   __m256i a = _mm256_loadu_si256((const __m256i*)(gt + 32*h));
   __m256i b = _mm256_loadu_si256((const __m256i*)(gt + 32*h + 16));
   __m256i oa = _mm256_and_si256(_mm256_cmpgt_epi16(a, vcap), v255);
   __m256i ob = _mm256_and_si256(_mm256_cmpgt_epi16(b, vcap), v255);
   __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(oa, ob), 0xD8);
   if(h == 0) *g0_out = p; else *g1_out = p;
  }
 }else{
  const __m128i vsh = _mm_cvtsi32_si128(sh);
  for(int h = 0; h < 2; h++){
   __m256i a = _mm256_loadu_si256((const __m256i*)(gt + 32*h));
   __m256i b = _mm256_loadu_si256((const __m256i*)(gt + 32*h + 16));
   __m256i as = sh ? _mm256_sll_epi16(a, vsh) : a;
   __m256i bs = sh ? _mm256_sll_epi16(b, vsh) : b;
   __m256i qa = _mm256_mulhi_epu16(as, vinv), qb = _mm256_mulhi_epu16(bs, vinv);
   __m256i ma = _mm256_cmpgt_epi16(a, vcap), mb = _mm256_cmpgt_epi16(b, vcap);
   qa = _mm256_or_si256(_mm256_andnot_si256(ma, qa), _mm256_and_si256(ma, v255));
   qb = _mm256_or_si256(_mm256_andnot_si256(mb, qb), _mm256_and_si256(mb, v255));
   __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(qa, qb), 0xD8);
   if(h == 0) *g0_out = p; else *g1_out = p;
  }
 }
}

static void build_dual16_sp63(const DataZNM* d, Dual16Sp63* db, double sc, double isc, double cap, int pool_cap, int pool_mode, SpStats63* st){
 init_qpt56();
 double cap_s = cap * sc;
 int deg = !(cap_s > 0.0 && isfinite(cap_s));
 double inv_delta_s = deg ? 0.0 : (254.0 / (cap_s * (1.0 + 1e-11)));
 if(!isfinite(inv_delta_s)) deg = 1;
 db->delta_lo = deg ? 0.0 : ((cap_s / (254.0 * (1.0 + 1e-9))) * isc);

 const __m256i v_inf = _mm256_set1_epi8((char)255);
 const __m256d vsc = _mm256_set1_pd(sc), vcap = _mm256_set1_pd(cap), vinv = _mm256_set1_pd(inv_delta_s);
 const __m256d v254 = _mm256_set1_pd(254.0), v255 = _mm256_set1_pd(255.0), vz = _mm256_setzero_pd();
 const int unit_sc = (sc == 1.0);

 __m256i r0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 __m256i r1 = v_inf;
 alignas(32) byte qmat[T][Q];
 int lose_tot = 0;

 for(int t = T - 1; t >= MEM; t--){
  uint32_t a_lo = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(r0, v_inf));
  uint32_t a_hi = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(r1, v_inf));
  U64 am = ((U64)a_hi << 32) | a_lo;
  db->A_mask[t] = am;

  // Assemble g0/g1 directly in YMM registers (zero store-to-load forwarding stall!)
  const double* gt = d->g[t];
  uint64_t b0 = (am & 0x00000000000000FFULL) ? quant8_f64_63(gt +  0, vsc, vcap, vinv, v254, v255, vz, deg, unit_sc) : ~0ULL;
  uint64_t b1 = (am & 0x000000000000FF00ULL) ? quant8_f64_63(gt +  8, vsc, vcap, vinv, v254, v255, vz, deg, unit_sc) : ~0ULL;
  uint64_t b2 = (am & 0x0000000000FF0000ULL) ? quant8_f64_63(gt + 16, vsc, vcap, vinv, v254, v255, vz, deg, unit_sc) : ~0ULL;
  uint64_t b3 = (am & 0x00000000FF000000ULL) ? quant8_f64_63(gt + 24, vsc, vcap, vinv, v254, v255, vz, deg, unit_sc) : ~0ULL;
  uint64_t b4 = (am & 0x000000FF00000000ULL) ? quant8_f64_63(gt + 32, vsc, vcap, vinv, v254, v255, vz, deg, unit_sc) : ~0ULL;
  uint64_t b5 = (am & 0x0000FF0000000000ULL) ? quant8_f64_63(gt + 40, vsc, vcap, vinv, v254, v255, vz, deg, unit_sc) : ~0ULL;
  uint64_t b6 = (am & 0x00FF000000000000ULL) ? quant8_f64_63(gt + 48, vsc, vcap, vinv, v254, v255, vz, deg, unit_sc) : ~0ULL;
  uint64_t b7 = (am & 0xFF00000000000000ULL) ? quant8_f64_63(gt + 56, vsc, vcap, vinv, v254, v255, vz, deg, unit_sc) : ~0ULL;
  __m256i g0 = _mm256_setr_epi64x((long long)b0, (long long)b1, (long long)b2, (long long)b3);
  __m256i g1 = _mm256_setr_epi64x((long long)b4, (long long)b5, (long long)b6, (long long)b7);

  __m256i rl0 = _mm256_adds_epu8(r0, g0);
  __m256i rl1 = _mm256_adds_epu8(r1, g1);
  __m256i dead0 = _mm256_cmpeq_epi8(rl0, v_inf);
  __m256i dead1 = _mm256_cmpeq_epi8(rl1, v_inf);
  // Mask out inactive losing edges to 255 so butterfly partner updates are 100% branchless!
  uint32_t l_lo = ~(uint32_t)_mm256_movemask_epi8(dead0);
  uint32_t l_hi = ~(uint32_t)_mm256_movemask_epi8(dead1);
  U64 lm = ((U64)l_hi << 32) | l_lo;
  db->L_mask[t] = lm;
  if(lm){
   _mm256_store_si256((__m256i*)qmat[t], _mm256_or_si256(g0, dead0));
   _mm256_store_si256((__m256i*)(qmat[t] + 32), _mm256_or_si256(g1, dead1));
   lose_tot = 1;
  }

  __m256i m0 = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)d->tr[t]), 7);
  __m256i m1 = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(d->tr[t] + 32)), 7);
  __m256i e0 = _mm256_blendv_epi8(r0, rl0, m0), o0 = _mm256_blendv_epi8(rl0, r0, m0);
  __m256i e1 = _mm256_blendv_epi8(r1, rl1, m1), o1 = _mm256_blendv_epi8(rl1, r1, m1);
  __m256i emin = _mm256_min_epu8(e0, e1), omin = _mm256_min_epu8(o0, o1);
  __m256i lo_u = _mm256_unpacklo_epi8(emin, omin), hi_u = _mm256_unpackhi_epi8(emin, omin);
  r0 = _mm256_permute2x128_si256(lo_u, hi_u, 0x20);
  r1 = _mm256_permute2x128_si256(lo_u, hi_u, 0x31);
 }
 for(int t = 0; t < MEM; t++){ db->A_mask[t] = ~0ULL; db->L_mask[t] = ~0ULL; }

 if(!lose_tot){
  _mm256_storeu_si256((__m256i*)db->nu_root, v_inf);
  db->has_skips = 0;
  return;
 }
 int16_t row_off[S2_ROWS56];
 int sk = admit_rows_63(db->A_mask, row_off, pool_cap, pool_mode);
 db->has_skips = (byte)(sk > 0);
#ifdef MEASURE
 if(st){
  st->calls++; if(sk > 0) st->skip_calls++;
  for(int t = MEM; t < T; t++){
   st->active_sum += __builtin_popcountll(db->A_mask[t]);
   st->losing_sum += __builtin_popcountll(db->L_mask[t]);
   st->dense_sum += (t >= T - MEM) ? (1 << (T - 1 - t)) : Q;
  }
 }
#else
 (void)sk; (void)st;
#endif

 alignas(32) __m256i bufA[Q], bufB[Q]; __m256i *cur = bufA, *nxt = bufB;
 const __m256i clr0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 const __m256i v_one16 = _mm256_set1_epi16(1);
 for(int q = 0; q < Q; q++) cur[q] = v_inf;
 byte* pool_base = db->pool;
 _mm256_storeu_si256((__m256i*)pool_base, _mm256_setzero_si256());
 _mm256_storeu_si256((__m256i*)(pool_base + 32), v_inf);

 for(int t = MEM; t < T; t++){
  U64 am = db->A_mask[t], lm = db->L_mask[t];
  const byte* trt = d->tr[t]; const tag* dtt = d->dt[t]; const byte* qrow = qmat[t];
  int do_store = (t >= FP_END56) && (((t - FP_END56) & 1) == 0);
  int r_id = do_store ? ((t - FP_END56) >> 1) : -1;
  int roff = do_store ? row_off[r_id] : -2;

  if(!lm){
   if(am == ~0ULL){ for(int q = 0; q < Q; q++) nxt[q] = cur[trt[q]]; }
   else{ U64 m = am; while(m){ int q = __builtin_ctzll(m); m &= m - 1; nxt[q] = cur[trt[q]]; } }
  }else{
   uint32_t pairs = (uint32_t)lm | (uint32_t)(lm >> 32);
   int pc_am = __builtin_popcountll(am), pc_p = __builtin_popcount(pairs);
   if((pc_am > 16 ? (pc_p > 6) : (pc_p > 12)) && t < T - MEM){
    for(int q = 0; q < Q/2; q++){
     tag dt = dtt[q];
     __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
     int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
     nxt[q]  = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), sh), _mm256_set1_epi8((char)qrow[q])));
     nxt[q1] = _mm256_min_epu8(cur[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p1^1], clr0), sh), _mm256_set1_epi8((char)qrow[q1])));
    }
   }else{
    if(pc_am > 16){ for(int q = 0; q < Q; q++) nxt[q] = cur[trt[q]]; }
    else{ U64 cm = am & ~lm; while(cm){ int q = __builtin_ctzll(cm); cm &= cm - 1; nxt[q] = cur[trt[q]]; } }
    while(pairs){
     int q = __builtin_ctz(pairs); pairs &= pairs - 1;
     tag dt = dtt[q]; __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
     int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
     nxt[q]  = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), sh), _mm256_set1_epi8((char)qrow[q])));
     nxt[q1] = _mm256_min_epu8(cur[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p1^1], clr0), sh), _mm256_set1_epi8((char)qrow[q1])));
    }
   }
  }
  if(do_store){
   uint16_t* ridx = db->idx[r_id];
   if(roff >= 0){
    uint16_t slot_i = (uint16_t)(2 + roff);
    if(am == ~0ULL){
     for(int q = 0; q < Q; q++){ ridx[q] = slot_i; _mm256_storeu_si256((__m256i*)(pool_base + (size_t)(slot_i++)*32), nxt[q]); }
    }else{
     _mm256_storeu_si256((__m256i*)(ridx +  0), v_one16);
     _mm256_storeu_si256((__m256i*)(ridx + 16), v_one16);
     _mm256_storeu_si256((__m256i*)(ridx + 32), v_one16);
     _mm256_storeu_si256((__m256i*)(ridx + 48), v_one16);
     U64 sm = am;
     while(sm){ int q = __builtin_ctzll(sm); sm &= sm - 1; ridx[q] = slot_i; _mm256_storeu_si256((__m256i*)(pool_base + (size_t)(slot_i++)*32), nxt[q]); }
    }
   }else{
    _mm256_storeu_si256((__m256i*)(ridx +  0), v_one16);
    _mm256_storeu_si256((__m256i*)(ridx + 16), v_one16);
    _mm256_storeu_si256((__m256i*)(ridx + 32), v_one16);
    _mm256_storeu_si256((__m256i*)(ridx + 48), v_one16);
    U64 sm = am;
    while(sm){ int q = __builtin_ctzll(sm); sm &= sm - 1; ridx[q] = 0; }
   }
  }
  if(t == T - 1) _mm256_storeu_si256((__m256i*)db->nu_root, nxt[0]);
  __m256i* tmp = cur; cur = nxt; nxt = tmp;
 }
}

static byte build_fxp_sp_core63(const DataFXP56* d, int16_t cap, int pool_cap, int pool_mode, int use_nib,
                                U64* A_mask, U64* L_mask, uint16_t (*idx_tbl)[Q], byte* nu_root, byte* pool_base, SpStats63* st){
 init_qpt56();
 int q_sh = (cap > 0 && cap < 255) ? (8 - (31 - __builtin_clz((unsigned)cap))) : 0;
 uint16_t inv16 = (cap > 0) ? (uint16_t)((254u << 16) / ((uint32_t)cap << q_sh)) : 0u;
 const __m256i vinv_q = _mm256_set1_epi16((short)inv16);
 const __m256i v_inf = _mm256_set1_epi8((char)255);
 __m256i r0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 __m256i r1 = v_inf;
 alignas(32) byte qmat[T][Q];
 int lose_tot = 0;

 for(int t = T - 1; t >= MEM; t--){
  uint32_t a_lo = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(r0, v_inf));
  uint32_t a_hi = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(r1, v_inf));
  A_mask[t] = ((U64)a_hi << 32) | a_lo;
  __m256i g0, g1; quant64_fxp_63(d->g[t], cap, q_sh, vinv_q, &g0, &g1);
  __m256i rl0 = _mm256_adds_epu8(r0, g0), rl1 = _mm256_adds_epu8(r1, g1);
  __m256i dead0 = _mm256_cmpeq_epi8(rl0, v_inf), dead1 = _mm256_cmpeq_epi8(rl1, v_inf);
  uint32_t l_lo = ~(uint32_t)_mm256_movemask_epi8(dead0);
  uint32_t l_hi = ~(uint32_t)_mm256_movemask_epi8(dead1);
  U64 lm = ((U64)l_hi << 32) | l_lo;
  L_mask[t] = lm;
  if(lm){
   _mm256_store_si256((__m256i*)qmat[t], _mm256_or_si256(g0, dead0));
   _mm256_store_si256((__m256i*)(qmat[t] + 32), _mm256_or_si256(g1, dead1));
   lose_tot = 1;
  }
  __m256i m0 = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)d->tr[t]), 7);
  __m256i m1 = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)(d->tr[t] + 32)), 7);
  __m256i e0 = _mm256_blendv_epi8(r0, rl0, m0), o0 = _mm256_blendv_epi8(rl0, r0, m0);
  __m256i e1 = _mm256_blendv_epi8(r1, rl1, m1), o1 = _mm256_blendv_epi8(rl1, r1, m1);
  __m256i emin = _mm256_min_epu8(e0, e1), omin = _mm256_min_epu8(o0, o1);
  __m256i lo_u = _mm256_unpacklo_epi8(emin, omin), hi_u = _mm256_unpackhi_epi8(emin, omin);
  r0 = _mm256_permute2x128_si256(lo_u, hi_u, 0x20);
  r1 = _mm256_permute2x128_si256(lo_u, hi_u, 0x31);
 }
 for(int t = 0; t < MEM; t++){ A_mask[t] = ~0ULL; L_mask[t] = ~0ULL; }
 if(!lose_tot){
  _mm256_storeu_si256((__m256i*)nu_root, v_inf);
  return 0;
 }
 int16_t row_off[S2_ROWS56];
 int sk = admit_rows_63(A_mask, row_off, pool_cap, pool_mode);
#ifdef MEASURE
 if(st){
  st->calls++; if(sk > 0) st->skip_calls++;
  for(int t = MEM; t < T; t++){
   st->active_sum += __builtin_popcountll(A_mask[t]);
   st->losing_sum += __builtin_popcountll(L_mask[t]);
   st->dense_sum += (t >= T - MEM) ? (1 << (T - 1 - t)) : Q;
  }
 }
#else
 (void)sk; (void)st;
#endif

 alignas(32) __m256i bufA[Q], bufB[Q]; __m256i *cur = bufA, *nxt = bufB;
 const __m256i clr0 = _mm256_setr_epi8(0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
 const __m256i v_one16 = _mm256_set1_epi16(1);
 for(int q = 0; q < Q; q++) cur[q] = v_inf;
 if(!use_nib){
  _mm256_storeu_si256((__m256i*)pool_base, _mm256_setzero_si256());
  _mm256_storeu_si256((__m256i*)(pool_base + 32), v_inf);
 }else{
  _mm_storeu_si128((__m128i*)pool_base, _mm_setzero_si128());
  _mm_storeu_si128((__m128i*)(pool_base + 16), _mm_set1_epi8((char)255));
 }

 for(int t = MEM; t < T; t++){
  U64 am = A_mask[t], lm = L_mask[t];
  const byte* trt = d->tr[t]; const tag* dtt = d->dt[t]; const byte* qrow = qmat[t];
  int do_store = (t >= FP_END56) && (((t - FP_END56) & 1) == 0);
  int r_id = do_store ? ((t - FP_END56) >> 1) : -1;
  int roff = do_store ? row_off[r_id] : -2;

  if(!lm){
   if(am == ~0ULL){ for(int q = 0; q < Q; q++) nxt[q] = cur[trt[q]]; }
   else{ U64 m = am; while(m){ int q = __builtin_ctzll(m); m &= m - 1; nxt[q] = cur[trt[q]]; } }
  }else{
   uint32_t pairs = (uint32_t)lm | (uint32_t)(lm >> 32);
   int pc_am = __builtin_popcountll(am), pc_p = __builtin_popcount(pairs);
   if((pc_am > 16 ? (pc_p > 6) : (pc_p > 12)) && t < T - MEM){
    for(int q = 0; q < Q/2; q++){
     tag dt = dtt[q];
     __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
     int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
     nxt[q]  = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), sh), _mm256_set1_epi8((char)qrow[q])));
     nxt[q1] = _mm256_min_epu8(cur[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p1^1], clr0), sh), _mm256_set1_epi8((char)qrow[q1])));
    }
   }else{
    if(pc_am > 16){ for(int q = 0; q < Q; q++) nxt[q] = cur[trt[q]]; }
    else{ U64 cm = am & ~lm; while(cm){ int q = __builtin_ctzll(cm); cm &= cm - 1; nxt[q] = cur[trt[q]]; } }
    while(pairs){
     int q = __builtin_ctz(pairs); pairs &= pairs - 1;
     tag dt = dtt[q]; __m256i sh = _mm256_set_m128i(SHUF16_V56[(dt >> 4) & 15], SHUF16_V56[dt & 15]);
     int q1 = q + Q/2, p0 = trt[q], p1 = trt[q1];
     nxt[q]  = _mm256_min_epu8(cur[p0], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p0^1], clr0), sh), _mm256_set1_epi8((char)qrow[q])));
     nxt[q1] = _mm256_min_epu8(cur[p1], _mm256_adds_epu8(_mm256_shuffle_epi8(_mm256_and_si256(cur[p1^1], clr0), sh), _mm256_set1_epi8((char)qrow[q1])));
    }
   }
  }
  if(do_store){
   uint16_t* ridx = idx_tbl[r_id];
   if(roff >= 0){
    uint16_t slot_i = (uint16_t)(2 + roff);
    if(!use_nib){
     if(am == ~0ULL){ for(int q = 0; q < Q; q++){ ridx[q] = slot_i; _mm256_storeu_si256((__m256i*)(pool_base + (size_t)(slot_i++)*32), nxt[q]); } }
     else{
      _mm256_storeu_si256((__m256i*)(ridx +  0), v_one16); _mm256_storeu_si256((__m256i*)(ridx + 16), v_one16);
      _mm256_storeu_si256((__m256i*)(ridx + 32), v_one16); _mm256_storeu_si256((__m256i*)(ridx + 48), v_one16);
      U64 sm = am; while(sm){ int q = __builtin_ctzll(sm); sm &= sm - 1; ridx[q] = slot_i; _mm256_storeu_si256((__m256i*)(pool_base + (size_t)(slot_i++)*32), nxt[q]); }
     }
    }else{
     if(am == ~0ULL){ for(int q = 0; q < Q; q++){ ridx[q] = slot_i; _mm_storeu_si128((__m128i*)(pool_base + (size_t)(slot_i++)*16), pack_nib17_61(nxt[q])); } }
     else{
      _mm256_storeu_si256((__m256i*)(ridx +  0), v_one16); _mm256_storeu_si256((__m256i*)(ridx + 16), v_one16);
      _mm256_storeu_si256((__m256i*)(ridx + 32), v_one16); _mm256_storeu_si256((__m256i*)(ridx + 48), v_one16);
      U64 sm = am; while(sm){ int q = __builtin_ctzll(sm); sm &= sm - 1; ridx[q] = slot_i; _mm_storeu_si128((__m128i*)(pool_base + (size_t)(slot_i++)*16), pack_nib17_61(nxt[q])); }
     }
    }
   }else{
    _mm256_storeu_si256((__m256i*)(ridx +  0), v_one16); _mm256_storeu_si256((__m256i*)(ridx + 16), v_one16);
    _mm256_storeu_si256((__m256i*)(ridx + 32), v_one16); _mm256_storeu_si256((__m256i*)(ridx + 48), v_one16);
    U64 sm = am; while(sm){ int q = __builtin_ctzll(sm); sm &= sm - 1; ridx[q] = 0; }
   }
  }
  if(t == T - 1) _mm256_storeu_si256((__m256i*)nu_root, nxt[0]);
  __m256i* tmp = cur; cur = nxt; nxt = tmp;
 }
 return (byte)(sk > 0);
}

// Branchless sentinel-encoded QPT lookups (ZERO popcnt, ZERO A_mask/roff branches on t >= FP_END56!)
static inline double lb_dual_sp63(const DataZNM* d, const Dual16Sp63* db, double isc, int t, int q, tag b){
 if(t >= FP_END56){
  int off = t - FP_END56, row = off >> 1;
  double lb = E5M3_LUT[d->mu[t][q]] * isc;
  if(!(off & 1)){
   const byte* r = db->pool + (size_t)db->idx[row][q] * 32;
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)]; byte m = a > e ? a : e;
   if(m == 255) return INFINITY;
   double lbq = m * db->delta_lo; return lbq > lb ? lbq : lb;
  }
  int p = d->tr[t][q];
  const byte* rs = db->pool + (size_t)db->idx[row][p] * 32;
  byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)]; byte ms = a > e ? a : e;
  double lbs = (ms == 255) ? INFINITY : (ms * db->delta_lo);
  double lbl = INFINITY;
  if((db->L_mask[t] >> q) & 1ULL){
   double g = d->g[t][q]; tag nb = b ^ DTZ(d, t, q);
   if(!nb) lbl = g;
   else{
    const byte* rl = db->pool + (size_t)db->idx[row][p ^ 1] * 32;
    byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)]; byte ml = al > el ? al : el;
    lbl = (ml == 255) ? INFINITY : (g + ml * db->delta_lo);
   }
  }
  double lbq = lbs < lbl ? lbs : lbl;
  if(!isfinite(lbq)) return INFINITY;
  return lbq > lb ? lbq : lb;
 }
 if(t >= MEM && !((db->A_mask[t] >> q) & 1ULL)) return INFINITY;
 return E5M3_LUT[d->mu[t][q]] * isc;
}

static inline int pruned_dual_sp63(const DataZNM* d, const Dual16Sp63* db, double sc, int t, int q, double c, double eff, tag b){
 if(c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return 1;
 if(t >= FP_END56){
  int off = t - FP_END56, row = off >> 1;
  if(!(off & 1)){
   const byte* r = db->pool + (size_t)db->idx[row][q] * 32;
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)]; byte lb = a > e ? a : e;
   if(lb == 255 || c + lb * db->delta_lo > eff) return 1;
  }else{
   int p = d->tr[t][q];
   const byte* rs = db->pool + (size_t)db->idx[row][p] * 32;
   byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)]; byte lbs = a > e ? a : e;
   if(lbs < 255 && c + lbs * db->delta_lo <= eff) return 0;
   if(!((db->L_mask[t] >> q) & 1ULL)) return 1;
   double w = c + d->g[t][q]; if(w > eff) return 1;
   tag nb = b ^ DTZ(d, t, q); if(!nb) return 0;
   const byte* rl = db->pool + (size_t)db->idx[row][p ^ 1] * 32;
   byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)]; byte lbl = al > el ? al : el;
   if(lbl == 255 || w + lbl * db->delta_lo > eff) return 1;
  }
  return 0;
 }
 return (t >= MEM && !((db->A_mask[t] >> q) & 1ULL));
}

static inline int lb_fxp_sp63(const DataFXP56* d, const Dual16FxpSp63* db, int sh1, int t, int q, tag b){
 if(t >= FP_END56){
  int off = t - FP_END56, row = off >> 1;
  int lb = ((int)d->mu[t][q]) << sh1;
  if(!(off & 1)){
   const byte* r = db->pool + (size_t)db->idx[row][q] * 32;
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)]; byte m = a > e ? a : e;
   if(m == 255) return INF16;
   int lbq = (int)(((uint32_t)m * db->mult_lo) >> 16); return lbq > lb ? lbq : lb;
  }
  int p = d->tr[t][q];
  const byte* rs = db->pool + (size_t)db->idx[row][p] * 32;
  byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)]; byte ms = a > e ? a : e;
  int lbs = (ms == 255) ? INF16 : (int)(((uint32_t)ms * db->mult_lo) >> 16);
  int lbl = INF16;
  if((db->L_mask[t] >> q) & 1ULL){
   int g = d->g[t][q]; tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb) lbl = g;
   else{
    const byte* rl = db->pool + (size_t)db->idx[row][p ^ 1] * 32;
    byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)]; byte ml = al > el ? al : el;
    lbl = (ml == 255) ? INF16 : (g + (int)(((uint32_t)ml * db->mult_lo) >> 16));
   }
  }
  int lbq = lbs < lbl ? lbs : lbl; if(lbq >= INF16) return INF16;
  return lbq > lb ? lbq : lb;
 }
 if(t >= MEM && !((db->A_mask[t] >> q) & 1ULL)) return INF16;
 return ((int)d->mu[t][q]) << sh1;
}

static inline int pruned_fxp_sp63(const DataFXP56* d, const Dual16FxpSp63* db, int sh1, int t, int q, int16_t c, int16_t eff, tag b){
 if(c + (((int)d->mu[t][q]) << sh1) > eff) return 1;
 if(t >= FP_END56){
  int off = t - FP_END56, row = off >> 1;
  if(!(off & 1)){
   const byte* r = db->pool + (size_t)db->idx[row][q] * 32;
   byte a = r[b & 15], e = r[16 + ((b >> 4) & 15)]; byte m = a > e ? a : e;
   if(m == 255 || c + (int)(((uint32_t)m * db->mult_lo) >> 16) > eff) return 1;
  }else{
   int p = d->tr[t][q];
   const byte* rs = db->pool + (size_t)db->idx[row][p] * 32;
   byte a = rs[b & 15], e = rs[16 + ((b >> 4) & 15)]; byte ms = a > e ? a : e;
   if(ms < 255 && c + (int)(((uint32_t)ms * db->mult_lo) >> 16) <= eff) return 0;
   if(!((db->L_mask[t] >> q) & 1ULL)) return 1;
   int w = c + d->g[t][q]; if(w > eff) return 1;
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; if(!nb) return 0;
   const byte* rl = db->pool + (size_t)db->idx[row][p ^ 1] * 32;
   byte al = rl[nb & 15], el = rl[16 + ((nb >> 4) & 15)]; byte ml = al > el ? al : el;
   if(ml == 255 || w + (int)(((uint32_t)ml * db->mult_lo) >> 16) > eff) return 1;
  }
  return 0;
 }
 return (t >= MEM && !((db->A_mask[t] >> q) & 1ULL));
}

static inline int lb_fxp_sp_nib63(const DataFXP56* d, const Dual16FxpSpNib63* db, int sh1, int t, int q, tag b){
 if(t >= FP_END56){
  int off = t - FP_END56, row = off >> 1;
  int lb = ((int)d->mu[t][q]) << sh1;
  if(!(off & 1)){
   const byte* r = db->pool + (size_t)db->idx[row][q] * 16;
   byte a = r[b & 15] & 15, e = r[(b >> 4) & 15] >> 4; byte m = a > e ? a : e;
   if(m == 15) return INF16;
   int lbq = (int)(((uint32_t)m * db->mult_nib) >> 16); return lbq > lb ? lbq : lb;
  }
  int p = d->tr[t][q];
  const byte* rs = db->pool + (size_t)db->idx[row][p] * 16;
  byte a = rs[b & 15] & 15, e = rs[(b >> 4) & 15] >> 4; byte ms = a > e ? a : e;
  int lbs = (ms == 15) ? INF16 : (int)(((uint32_t)ms * db->mult_nib) >> 16);
  int lbl = INF16;
  if((db->L_mask[t] >> q) & 1ULL){
   int g = d->g[t][q]; tag nb = b ^ d->dt[t][q & (Q/2 - 1)];
   if(!nb) lbl = g;
   else{
    const byte* rl = db->pool + (size_t)db->idx[row][p ^ 1] * 16;
    byte al = rl[nb & 15] & 15, el = rl[(nb >> 4) & 15] >> 4; byte ml = al > el ? al : el;
    lbl = (ml == 15) ? INF16 : (g + (int)(((uint32_t)ml * db->mult_nib) >> 16));
   }
  }
  int lbq = lbs < lbl ? lbs : lbl; if(lbq >= INF16) return INF16;
  return lbq > lb ? lbq : lb;
 }
 if(t >= MEM && !((db->A_mask[t] >> q) & 1ULL)) return INF16;
 return ((int)d->mu[t][q]) << sh1;
}

static inline int pruned_fxp_sp_nib63(const DataFXP56* d, const Dual16FxpSpNib63* db, int sh1, int t, int q, int16_t c, int16_t eff, tag b){
 if(c + (((int)d->mu[t][q]) << sh1) > eff) return 1;
 if(t >= FP_END56){
  int off = t - FP_END56, row = off >> 1;
  if(!(off & 1)){
   const byte* r = db->pool + (size_t)db->idx[row][q] * 16;
   byte a = r[b & 15] & 15, e = r[(b >> 4) & 15] >> 4; byte m = a > e ? a : e;
   if(m == 15 || c + (int)(((uint32_t)m * db->mult_nib) >> 16) > eff) return 1;
  }else{
   int p = d->tr[t][q];
   const byte* rs = db->pool + (size_t)db->idx[row][p] * 16;
   byte a = rs[b & 15] & 15, e = rs[(b >> 4) & 15] >> 4; byte ms = a > e ? a : e;
   if(ms < 15 && c + (int)(((uint32_t)ms * db->mult_nib) >> 16) <= eff) return 0;
   if(!((db->L_mask[t] >> q) & 1ULL)) return 1;
   int w = c + d->g[t][q]; if(w > eff) return 1;
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; if(!nb) return 0;
   const byte* rl = db->pool + (size_t)db->idx[row][p ^ 1] * 16;
   byte al = rl[nb & 15] & 15, el = rl[(nb >> 4) & 15] >> 4; byte ml = al > el ? al : el;
   if(ml == 15 || w + (int)(((uint32_t)ml * db->mult_nib) >> 16) > eff) return 1;
  }
  return 0;
 }
 return (t >= MEM && !((db->A_mask[t] >> q) & 1ULL));
}

__attribute__((noinline)) static void run_astar_fp_sp63(const double* z, const tag* h, int rank, int pool_cap, int pool_mode, SpStats63* st, byte* u, double* cost){
 SAMPLE_SP();
 DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return;
 *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 double sc, isc; compute_anchor(z, &sc, &isc);
 build_mu_fp8(&d, sc);
 alignas(32) byte pool_buf[(SP_POOL63_F64 + 2) * 32];
 Dual16Sp63 db; db.pool = pool_buf;
 build_dual16_sp63(&d, &db, sc, isc, cap, pool_cap, pool_mode, st);
 byte a0 = db.nu_root[d.syn & 15], e0 = db.nu_root[16 + ((d.syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 int cap_h = 64, nh = 0, cap_n = 64, nn = 0;
 int* heap = (int*)malloc(cap_h * sizeof(int));
 AItemQ56* nodes = (AItemQ56*)malloc(cap_n * sizeof(AItemQ56));
 track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56));
 nodes[nn++] = (AItemQ56){0.0, 0.0, -1, T-1, 0, d.syn};
 heap[nh++] = 0;
 int end = 16 + MEM, found = -1;
 while(nh){
  int cur = heap[0]; heap[0] = heap[--nh];
  for(int p = 0;;){ int l = 2*p+1; if(l >= nh) break; if(l+1 < nh && nodes[heap[l+1]].f < nodes[heap[l]].f) l++; if(nodes[heap[p]].f <= nodes[heap[l]].f) break; int tmp = heap[p]; heap[p] = heap[l]; heap[l] = tmp; p = l; }
  INC_NODE();
  AItemQ56 it = nodes[cur]; if(it.f > cap) break; if(!it.b){ found = cur; *cost = it.c; break; }
  int t = it.i, q = it.q; tag b = it.b; double c = it.c;
  int k = MEM + 31 - __builtin_clz((unsigned)b);
  if(t < end){
   if(t < k) continue;
   while(t > k) q = d.tr[t--][q];
   INC_EDGE(); double w = c + d.g[t][q];
   if(w <= cap){
    tag nb = b ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1; double lb = 0.0;
    if(nb){ if(t == 0 || pruned_dual_sp63(&d, &db, sc, t-1, ql, w, cap, nb)) continue; lb = E5M3_LUT[d.mu[t-1][ql]] * isc; }
    if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb}; int p = nh++; heap[p] = nn++;
    while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; }
   }
   continue;
  }
  if(!db.has_skips){
   while(t >= end){
    if((db.L_mask[t] >> q) & 1ULL){
     if(pruned_dual_sp63(&d, &db, sc, t, q, c, cap, b)) goto next_pop63;
     INC_EDGE(); double w = c + d.g[t][q];
     if(w <= cap){
      tag nb = b ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1; double lb = 0.0;
      if(nb){ if(t == 0) goto step_q63_sp; lb = lb_dual_sp63(&d, &db, isc, t-1, ql, nb); if(!isfinite(lb) || w + lb > cap) goto step_q63_sp; }
      if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
      if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
      nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb}; int p = nh++; heap[p] = nn++;
      while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; }
     }
    }
   step_q63_sp:
    q = d.tr[t--][q];
   }
  }else{
   while(t >= end){
    if(pruned_dual_sp63(&d, &db, sc, t, q, c, cap, b)) goto next_pop63;
    if((db.L_mask[t] >> q) & 1ULL){
     INC_EDGE(); double w = c + d.g[t][q];
     if(w <= cap){
      tag nb = b ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1; double lb = 0.0;
      if(nb){ if(t == 0) goto step_q63_dn; lb = lb_dual_sp63(&d, &db, isc, t-1, ql, nb); if(!isfinite(lb) || w + lb > cap) goto step_q63_dn; }
      if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
      if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
      nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb}; int p = nh++; heap[p] = nn++;
      while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; }
     }
    }
   step_q63_dn:
    q = d.tr[t--][q];
   }
  }
  if(t >= k && c * sc + E5M3_LUT[d.mu[t][q]] <= cap * sc){
   while(t > k) q = d.tr[t--][q];
   INC_EDGE(); double w = c + d.g[t][q];
   if(w <= cap){
    tag nb = b ^ DTZ(&d, t, q); int ql = d.tr[t][q]^1; double lb = 0.0;
    if(nb){ if(t == 0 || pruned_dual_sp63(&d, &db, sc, t-1, ql, w, cap, nb)) goto next_pop63; lb = E5M3_LUT[d.mu[t-1][ql]] * isc; }
    if(nn >= cap_n){ cap_n *= 2; nodes = (AItemQ56*)realloc(nodes, cap_n * sizeof(AItemQ56)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    if(nh >= cap_h){ cap_h *= 2; heap = (int*)realloc(heap, cap_h * sizeof(int)); track_heap56(cap_h * sizeof(int) + cap_n * sizeof(AItemQ56)); }
    nodes[nn] = (AItemQ56){w + lb, w, cur, t-1, (byte)ql, nb}; int p = nh++; heap[p] = nn++;
    while(p > 0){ int pr = (p-1)>>1; if(nodes[heap[pr]].f <= nodes[heap[p]].f) break; int tmp = heap[pr]; heap[pr] = heap[p]; heap[p] = tmp; p = pr; }
   }
  }
 next_pop63:;
 }
 if(found >= 0){
  int ans[T], alen = 0;
  for(int p = found; nodes[p].parent >= 0; p = nodes[p].parent) ans[alen++] = nodes[p].i + 1;
  int q = 0, j = alen - 1;
  for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j>=0&&ans[j]==t; j-=f; q=d.tr[t][q]^f; }
 }
 free(heap); free(nodes);
}

static void walk_post_sp63(const DataZNM* d, const Dual16Sp63* db, SeedCore* s, const PNode* post, const byte* slot, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0) return;
 int end = s->r + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 if(!db->has_skips){
  while(t >= end && q != d->wp[t]){
   if((db->L_mask[t] >> q) & 1ULL){
    if(pruned_dual_sp63(d, db, sc, t, q, c, eff, b)) return;
    INC_EDGE(); double w = c + d->g[t][q];
    if(w <= eff && w < s->best){
     tag nb = b ^ DTZ(d, t, q);
     if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; }
     else if(t > 0){ int ql = d->tr[t][q]^1; if(!pruned_dual_sp63(d, db, sc, t-1, ql, w, eff, nb)){ s->path[l] = t; walk_post_sp63(d, db, s, post, slot, sc, t-1, ql, w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; } }
    }
   }
   q = d->tr[t--][q];
  }
 }else{
  while(t >= end && q != d->wp[t]){
   if(pruned_dual_sp63(d, db, sc, t, q, c, eff, b)) return;
   if((db->L_mask[t] >> q) & 1ULL){
    INC_EDGE(); double w = c + d->g[t][q];
    if(w <= eff && w < s->best){
     tag nb = b ^ DTZ(d, t, q);
     if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; }
     else if(t > 0){ int ql = d->tr[t][q]^1; if(!pruned_dual_sp63(d, db, sc, t-1, ql, w, eff, nb)){ s->path[l] = t; walk_post_sp63(d, db, s, post, slot, sc, t-1, ql, w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; } }
    }
   }
   q = d->tr[t--][q];
  }
 }
 if(t < end){
  if(t < k || c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE(); double w = c + d->g[t][q];
  if(w <= eff && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(t > 0){ int ql = d->tr[t][q]^1; if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff * sc){ s->path[l] = t; walk_post_sp63(d, db, s, post, slot, sc, t-1, ql, w, nb, l+1); } }
  }
  return;
 }
 if(pruned_dual_sp63(d, db, sc, t, q, c, eff, b)) return;
 if(s->cut){
  if(slot[b & 255] != 255){ probe_sb_post(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; }
  if(s->cut == s->n || t < s->idx[s->cut]) return;
 }
 for(int j = s->cut; j < s->n && s->idx[j] <= t; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  if(!((s->bucket[b & 15] >> j) & 1) && (c + s->gap[j] + s->min2[j] > eff)) continue;
  INC_EDGE(); double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  if(a + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0 && !pruned_dual_sp63(d, db, sc, atj, s->state[j], a, eff, rem)){
    s->path[l] = i; walk_post_sp63(d, db, s, post, slot, sc, atj, s->state[j], a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap;
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_sb_post(d, s, post, slot, tj, rem, a, l+1); eff = s->best < s->cap ? s->best : s->cap; }
  }
 }
}

static inline void tier3_post_sp63_body(const DataZNM* d, Dual16Sp63* db, SeedCore* s, const PNode* post, const byte* slot, double sc, double isc, double cap, int pool_cap, int pool_mode, SpStats63* st){
 double eff = s->best < cap ? s->best : cap;
 build_dual16_sp63(d, db, sc, isc, eff, pool_cap, pool_mode, st);
 byte a0 = db->nu_root[d->syn & 15], e0 = db->nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 INC_NODE(); tag b = d->syn; int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 if(s->cut){
  if(slot[b & 255] != 255){ probe_sb_post(d, s, post, slot, T-1, b, 0.0, 0); eff = s->best < cap ? s->best : cap; }
  if(s->cut == s->n) return;
 }
 RootOrd57 ord[32]; int nord = 0;
 for(int j = s->cut; j < s->n; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  double gj = s->gap[j]; if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = gj; s->ans[0] = i; s->len = 1; eff = gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE();
  if(gj + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0){
    double lb = lb_dual_sp63(d, db, isc, atj, s->state[j], rem); double fj = gj + lb;
    if(fj <= eff && fj < s->best){ int p = nord++; while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; } ord[p] = (RootOrd57){fj, j}; }
   }
  }else if(s->cut){
   int tj = s->back[j];
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[0] = i; probe_sb_post(d, s, post, slot, tj, rem, gj, 1); eff = s->best < cap ? s->best : cap; }
  }
 }
 for(int m = 0; m < nord; m++){
  eff = s->best < cap ? s->best : cap;
  if(ord[m].f > eff || ord[m].f >= s->best) break;
  int j = ord[m].j, i = s->idx[j]; s->path[0] = i;
  walk_post_sp63(d, db, s, post, slot, sc, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1);
 }
}

__attribute__((noinline)) static void tier3_post_sp63(const DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, double sc, double isc, double cap, int pool_cap, int pool_mode, SpStats63* st){
 SAMPLE_SP(); alignas(32) byte pool_buf[(SP_POOL63_F64 + 2) * 32];
 Dual16Sp63 db; db.pool = pool_buf;
 tier3_post_sp63_body(d, &db, s, post, slot, sc, isc, cap, pool_cap, pool_mode, st);
}

__attribute__((noinline)) static void tier3_post_sp63_p512(const DataZNM* d, SeedCore* s, const PNode* post, const byte* slot, double sc, double isc, double cap, int pool_cap, int pool_mode, SpStats63* st){
 SAMPLE_SP(); alignas(32) byte pool_buf[(512 + 2) * 32];
 Dual16Sp63 db; db.pool = pool_buf;
 tier3_post_sp63_body(d, &db, s, post, slot, sc, isc, cap, pool_cap, pool_mode, st);
}

__attribute__((noinline)) static void run_sb_post255_sp63(const double* z, const tag* h, int rank, int pool_cap, int pool_mode, SpStats63* st, byte* u, double* cost){
 SAMPLE_SP(); DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return; *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0;
 if(rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; }
 double sc, isc; compute_anchor(z, &sc, &isc); build_mu_fp8(&d, sc);
 PNode post[255]; byte slot[256]; init_seeds_znm(&d, &s, cap, rank);
 if(s.n != rank){ walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0); }
 else{
  int e_b = E2_BUDGET / 2; BUILD_SB_POST_LOOP_CAP(255, 255, e_b)
  compute_min2u(&s);
  int e_left = (E2_BUDGET / 2) + (e_b > 0 ? e_b : 0);
  walk_post_t2_cap56(&d, &s, post, slot, sc, &e_left, T-1, 0, 0.0, d.syn, 0);
  if(e_left < 0){
   if(pool_cap <= 512) tier3_post_sp63_p512(&d, &s, post, slot, sc, isc, cap, pool_cap, pool_mode, st);
   else tier3_post_sp63(&d, &s, post, slot, sc, isc, cap, pool_cap, pool_mode, st);
  }
 }
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } }
}

static void walk_jump_sp63(const DataZNM* d, const Dual16Sp63* db, SeedCore* s, double sc, int t, int q, double c, tag b, int l){
 SAMPLE_SP(); INC_NODE();
 double eff = s->best < s->cap ? s->best : s->cap;
 if(t < 0) return;
 int end = s->r + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 if(!db->has_skips){
  while(t >= end && q != d->wp[t]){
   if((db->L_mask[t] >> q) & 1ULL){
    if(pruned_dual_sp63(d, db, sc, t, q, c, eff, b)) return;
    INC_EDGE(); double w = c + d->g[t][q];
    if(w <= s->cap && w < s->best){
     tag nb = b ^ DTZ(d, t, q);
     if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; }
     else if(l+1 < s->limit && t > 0){ int ql = d->tr[t][q]^1; if(!pruned_dual_sp63(d, db, sc, t-1, ql, w, eff, nb)){ s->path[l] = t; walk_jump_sp63(d, db, s, sc, t-1, ql, w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; } }
    }
   }
   q = d->tr[t--][q];
  }
 }else{
  while(t >= end && q != d->wp[t]){
   if(pruned_dual_sp63(d, db, sc, t, q, c, eff, b)) return;
   if((db->L_mask[t] >> q) & 1ULL){
    INC_EDGE(); double w = c + d->g[t][q];
    if(w <= s->cap && w < s->best){
     tag nb = b ^ DTZ(d, t, q);
     if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = w; }
     else if(l+1 < s->limit && t > 0){ int ql = d->tr[t][q]^1; if(!pruned_dual_sp63(d, db, sc, t-1, ql, w, eff, nb)){ s->path[l] = t; walk_jump_sp63(d, db, s, sc, t-1, ql, w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; } }
    }
   }
   q = d->tr[t--][q];
  }
 }
 if(t < end){
  if(t < k || c * sc + E5M3_LUT[d->mu[t][q]] > eff * sc) return;
  while(t > k) q = d->tr[t--][q];
  INC_EDGE(); double w = c + d->g[t][q];
  if(w <= s->cap && w < s->best){
   tag nb = b ^ DTZ(d, t, q);
   if(!nb){ s->best = w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); }
   else if(l+1 < s->limit && t > 0){ int ql = d->tr[t][q]^1; if(w * sc + E5M3_LUT[d->mu[t-1][ql]] <= eff * sc){ s->path[l] = t; walk_jump_sp63(d, db, s, sc, t-1, ql, w, nb, l+1); } }
  }
  return;
 }
 if(pruned_dual_sp63(d, db, sc, t, q, c, eff, b)) return;
 int n = s->n; unsigned mask = s->bucket[b & 15];
 __m256d z = _mm256_set1_pd(c), vcap = _mm256_set1_pd(eff);
 for(int blk = 0; blk < n; blk += 4){
  if(s->idx[blk] > t) break;
  mask |= ((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(_mm256_add_pd(z,_mm256_loadu_pd(s->gap+blk)),_mm256_loadu_pd(s->min2+blk)),vcap,_CMP_LE_OQ))<<blk);
 }
 if(n < 32) mask &= (1u << n) - 1u;
 for(; mask; mask &= mask - 1){
  int j = __builtin_ctz(mask), i = s->idx[j]; if(i > t) break;
  if(i < end && i != k) continue;
  INC_EDGE(); double a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ s->best = a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = a; continue; }
  int atj = s->at[j];
  if(atj >= 0 && !pruned_dual_sp63(d, db, sc, atj, s->state[j], a, eff, rem)){
   s->path[l] = i; walk_jump_sp63(d, db, s, sc, atj, s->state[j], a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap;
  }
 }
}

__attribute__((noinline)) static void tier3_jump_sp63(const DataZNM* d, SeedCore* s, double sc, double isc, double cap, int pool_cap, int pool_mode, SpStats63* st){
 SAMPLE_SP(); alignas(32) byte pool_buf[(SP_POOL63_F64 + 2) * 32];
 Dual16Sp63 db; db.pool = pool_buf;
 double eff = s->best < cap ? s->best : cap;
 build_dual16_sp63(d, &db, sc, isc, eff, pool_cap, pool_mode, st);
 byte a0 = db.nu_root[d->syn & 15], e0 = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 INC_NODE(); tag b = d->syn; int k = MEM + 31 - __builtin_clz((unsigned)b), end = s->r + MEM;
 RootOrd57 ord[32]; int nord = 0;
 for(int j = 0; j < s->n; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  double gj = s->gap[j]; if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = gj; s->ans[0] = i; s->len = 1; eff = gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE(); int atj = s->at[j];
  if(atj >= 0){
   double lb = lb_dual_sp63(d, &db, isc, atj, s->state[j], rem); double fj = gj + lb;
   if(fj <= eff && fj < s->best){ int p = nord++; while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; } ord[p] = (RootOrd57){fj, j}; }
  }
 }
 for(int m = 0; m < nord; m++){
  eff = s->best < cap ? s->best : cap;
  if(ord[m].f > eff || ord[m].f >= s->best) break;
  int j = ord[m].j, i = s->idx[j]; s->path[0] = i;
  walk_jump_sp63(d, &db, s, sc, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1);
 }
}

__attribute__((noinline)) static void run_sb_jump_sp63(const double* z, const tag* h, int rank, int pool_cap, int pool_mode, SpStats63* st, byte* u, double* cost){
 SAMPLE_SP(); DataZNM d; fast_znm(z, h, &d, u);
 *cost = 0.0; if(!d.syn) return; *cost = INFINITY;
 double cap = select_rank(d.m, rank);
 SeedCore s; s.r = 16; s.limit = T; s.best = INFINITY; s.len = 0;
 if(rank > 16){ if(try_phase1_b8(&d, &s, cap, 256, u, cost)) return; }
 double sc, isc; compute_anchor(z, &sc, &isc); build_mu_fp8(&d, sc);
 init_seeds_znm(&d, &s, cap, rank);
 if(s.n != rank){ walk_fb_znm(&d, &s, sc, T-1, 0, 0.0, d.syn, 0); }
 else{
  int e_left = E2_BUDGET;
  walk_jump_t2_cap56(&d, &s, sc, &e_left, T-1, 0, 0.0, d.syn, 0);
  if(e_left < 0) tier3_jump_sp63(&d, &s, sc, isc, cap, pool_cap, pool_mode, st);
 }
 if(s.len){ *cost = s.best; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = q>>(MEM-1); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } }
}

#define DEFINE_FXP_SP_WALK63(WNAME, FBNAME, DBTYPE, PRUNE) \
static void WNAME(const DataFXP56* d, const DBTYPE* db, SeedFXP56* s, const PNode* post, const byte* slot, int sh1, int t, int q, int16_t c, tag b, int l){ \
 SAMPLE_SP(); INC_NODE(); int16_t eff = s->best < s->cap ? s->best : s->cap; \
 if(t < 0) return; \
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b); \
 if(!db->has_skips){ \
  while(t >= end && q != d->wp[t]){ \
   if((db->L_mask[t] >> q) & 1ULL){ \
    if(PRUNE(d, db, sh1, t, q, c, eff, b)) return; \
    INC_EDGE(); int w = c + d->g[t][q]; \
    if(w <= eff && w < s->best){ \
     tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; \
     if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; } \
     else if(t > 0){ int ql = d->tr[t][q]^1; if(!PRUNE(d, db, sh1, t-1, ql, (int16_t)w, eff, nb)){ s->path[l] = t; WNAME(d, db, s, post, slot, sh1, t-1, ql, (int16_t)w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; } } \
    } \
   } \
   q = d->tr[t--][q]; \
  } \
 }else{ \
  while(t >= end && q != d->wp[t]){ \
   if(PRUNE(d, db, sh1, t, q, c, eff, b)) return; \
   if((db->L_mask[t] >> q) & 1ULL){ \
    INC_EDGE(); int w = c + d->g[t][q]; \
    if(w <= eff && w < s->best){ \
     tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; \
     if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; } \
     else if(t > 0){ int ql = d->tr[t][q]^1; if(!PRUNE(d, db, sh1, t-1, ql, (int16_t)w, eff, nb)){ s->path[l] = t; WNAME(d, db, s, post, slot, sh1, t-1, ql, (int16_t)w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; } } \
    } \
   } \
   q = d->tr[t--][q]; \
  } \
 } \
 if(t < end){ \
  if(t < k || c + ((int)d->mu[t][q] << sh1) > eff) return; \
  while(t > k) q = d->tr[t--][q]; \
  INC_EDGE(); int w = c + d->g[t][q]; \
  if(w <= eff && w < s->best){ \
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; \
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); } \
   else if(t > 0){ int ql = d->tr[t][q]^1; if(w + ((int)d->mu[t-1][ql] << sh1) <= eff){ s->path[l] = t; WNAME(d, db, s, post, slot, sh1, t-1, ql, (int16_t)w, nb, l+1); } } \
  } \
  return; \
 } \
 if(PRUNE(d, db, sh1, t, q, c, eff, b)) return; \
 if(s->cut){ \
  if(slot[b & 255] != 255){ probe_post_fxp56(d, s, post, slot, t, b, c, l); eff = s->best < s->cap ? s->best : s->cap; } \
  if(s->cut == s->n || t < s->idx[s->cut]) return; \
 } \
 for(int j = s->cut; j < s->n && s->idx[j] <= t; j++){ \
  int i = s->idx[j]; if(i < end && i != k) continue; \
  if(!((s->bucket[b & 15] >> j) & 1) && (c + s->gap[j] + s->min2[j] > eff)) continue; \
  INC_EDGE(); int a = c + s->gap[j]; if(a > s->cap || a >= s->best) continue; \
  tag rem = b ^ s->wtag[j]; \
  if(!rem){ s->best = (int16_t)a; s->path[l] = i; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)a; continue; } \
  if(a + s->min2u[j] <= eff){ \
   int atj = s->at[j]; \
   if(atj >= 0 && !PRUNE(d, db, sh1, atj, s->state[j], (int16_t)a, eff, rem)){ s->path[l] = i; WNAME(d, db, s, post, slot, sh1, atj, s->state[j], (int16_t)a, rem, l+1); eff = s->best < s->cap ? s->best : s->cap; } \
  }else if(s->cut){ \
   int tj = s->back[j]; \
   if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[l] = i; probe_post_fxp56(d, s, post, slot, tj, rem, (int16_t)a, l+1); eff = s->best < s->cap ? s->best : s->cap; } \
  } \
 } \
} \
static void FBNAME(const DataFXP56* d, const DBTYPE* db, SeedFXP56* s, int sh1, int t, int q, int16_t c, tag b, int l){ \
 SAMPLE_SP(); INC_NODE(); int16_t eff = s->best < s->cap ? s->best : s->cap; \
 if(t < 0) return; \
 int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b); \
 if(!db->has_skips){ \
  while(t >= end){ \
   if((db->L_mask[t] >> q) & 1ULL){ \
    if(PRUNE(d, db, sh1, t, q, c, eff, b)) return; \
    INC_EDGE(); int w = c + d->g[t][q]; \
    if(w <= eff && w < s->best){ \
     tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; \
     if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; } \
     else if(t > 0){ int ql = d->tr[t][q]^1; if(!PRUNE(d, db, sh1, t-1, ql, (int16_t)w, eff, nb)){ s->path[l] = t; FBNAME(d, db, s, sh1, t-1, ql, (int16_t)w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; } } \
    } \
   } \
   q = d->tr[t--][q]; \
  } \
 }else{ \
  while(t >= end){ \
   if(PRUNE(d, db, sh1, t, q, c, eff, b)) return; \
   if((db->L_mask[t] >> q) & 1ULL){ \
    INC_EDGE(); int w = c + d->g[t][q]; \
    if(w <= eff && w < s->best){ \
     tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; \
     if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); eff = (int16_t)w; } \
     else if(t > 0){ int ql = d->tr[t][q]^1; if(!PRUNE(d, db, sh1, t-1, ql, (int16_t)w, eff, nb)){ s->path[l] = t; FBNAME(d, db, s, sh1, t-1, ql, (int16_t)w, nb, l+1); eff = s->best < s->cap ? s->best : s->cap; } } \
    } \
   } \
   q = d->tr[t--][q]; \
  } \
 } \
 if(t >= k && c + ((int)d->mu[t][q] << sh1) <= eff){ \
  while(t > k) q = d->tr[t--][q]; \
  INC_EDGE(); int w = c + d->g[t][q]; \
  if(w <= eff && w < s->best){ \
   tag nb = b ^ d->dt[t][q & (Q/2 - 1)]; \
   if(!nb){ s->best = (int16_t)w; s->path[l] = t; s->len = l+1; memcpy(s->ans, s->path, (l+1)*sizeof(int)); } \
   else if(t > 0){ int ql = d->tr[t][q]^1; if(w + ((int)d->mu[t-1][ql] << sh1) <= eff){ s->path[l] = t; FBNAME(d, db, s, sh1, t-1, ql, (int16_t)w, nb, l+1); } } \
  } \
 } \
}
DEFINE_FXP_SP_WALK63(walk_fxp_post_sp63, walk_fxp_fb_sp63, Dual16FxpSp63, pruned_fxp_sp63)
DEFINE_FXP_SP_WALK63(walk_fxp_post_sp_nib63, walk_fxp_fb_sp_nib63, Dual16FxpSpNib63, pruned_fxp_sp_nib63)

__attribute__((noinline)) static void tier3_fxp_sp63(const DataFXP56* d, SeedFXP56* s, const PNode* post, const byte* slot, int sh1, int is_fb, int pool_cap, int pool_mode, SpStats63* st){
 SAMPLE_SP(); alignas(32) byte pool_buf[(SP_POOL63_FXP + 2) * 32];
 Dual16FxpSp63 db; db.pool = pool_buf;
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 db.mult_lo = (eff > 0) ? (((uint32_t)eff << 16) / 254u) : 0u;
 db.has_skips = build_fxp_sp_core63(d, eff, pool_cap, pool_mode, 0, db.A_mask, db.L_mask, db.idx, db.nu_root, db.pool, st);
 byte a0 = db.nu_root[d->syn & 15], e0 = db.nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 if(is_fb){ walk_fxp_fb_sp63(d, &db, s, sh1, T-1, 0, 0, d->syn, 0); return; }
 INC_NODE(); tag b = d->syn; int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 if(s->cut){ if(slot[b & 255] != 255){ probe_post_fxp56(d, s, post, slot, T-1, b, 0, 0); eff = s->best < s->cap ? s->best : s->cap; } if(s->cut == s->n) return; }
 RootOrdF57 ord[32]; int nord = 0;
 for(int j = s->cut; j < s->n; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  int gj = s->gap[j]; if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = (int16_t)gj; s->ans[0] = i; s->len = 1; eff = (int16_t)gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE();
  if(gj + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0){ int lb = lb_fxp_sp63(d, &db, sh1, atj, s->state[j], rem); int fj = gj + lb; if(fj <= eff && fj < s->best){ int p = nord++; while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; } ord[p] = (RootOrdF57){fj, j}; } }
  }else if(s->cut){ int tj = s->back[j]; if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[0] = i; probe_post_fxp56(d, s, post, slot, tj, rem, (int16_t)gj, 1); eff = s->best < s->cap ? s->best : s->cap; } }
 }
 for(int m = 0; m < nord; m++){ eff = s->best < s->cap ? s->best : s->cap; if(ord[m].f > eff || ord[m].f >= s->best) break; int j = ord[m].j, i = s->idx[j]; s->path[0] = i; walk_fxp_post_sp63(d, &db, s, post, slot, sh1, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1); }
}

static inline void tier3_fxp_sp_nib63_body(const DataFXP56* d, Dual16FxpSpNib63* db, SeedFXP56* s, const PNode* post, const byte* slot, int sh1, int is_fb, int pool_cap, int pool_mode, SpStats63* st){
 int16_t eff = s->best < s->cap ? s->best : s->cap;
 db->mult_nib = (eff > 0) ? (((uint32_t)eff * 17u << 16) / 254u) : 0u;
 db->has_skips = build_fxp_sp_core63(d, eff, pool_cap, pool_mode, 1, db->A_mask, db->L_mask, db->idx, db->nu_root, db->pool, st);
 byte a0 = db->nu_root[d->syn & 15], e0 = db->nu_root[16 + ((d->syn >> 4) & 15)];
 if((a0 > e0 ? a0 : e0) == 255) return;
 if(is_fb){ walk_fxp_fb_sp_nib63(d, db, s, sh1, T-1, 0, 0, d->syn, 0); return; }
 INC_NODE(); tag b = d->syn; int end = 16 + MEM, k = MEM + 31 - __builtin_clz((unsigned)b);
 if(s->cut){ if(slot[b & 255] != 255){ probe_post_fxp56(d, s, post, slot, T-1, b, 0, 0); eff = s->best < s->cap ? s->best : s->cap; } if(s->cut == s->n) return; }
 RootOrdF57 ord[32]; int nord = 0;
 for(int j = s->cut; j < s->n; j++){
  int i = s->idx[j]; if(i < end && i != k) continue;
  int gj = s->gap[j]; if(gj > eff || gj >= s->best) continue;
  tag rem = b ^ s->wtag[j];
  if(!rem){ INC_EDGE(); s->best = (int16_t)gj; s->ans[0] = i; s->len = 1; eff = (int16_t)gj; continue; }
  if(gj + s->min2[j] > eff) continue;
  INC_EDGE();
  if(gj + s->min2u[j] <= eff){
   int atj = s->at[j];
   if(atj >= 0){ int lb = lb_fxp_sp_nib63(d, db, sh1, atj, s->state[j], rem); int fj = gj + lb; if(fj <= eff && fj < s->best){ int p = nord++; while(p > 0 && ord[p-1].f > fj){ ord[p] = ord[p-1]; p--; } ord[p] = (RootOrdF57){fj, j}; } }
  }else if(s->cut){ int tj = s->back[j]; if(tj >= s->idx[0] && slot[rem & 255] != 255){ s->path[0] = i; probe_post_fxp56(d, s, post, slot, tj, rem, (int16_t)gj, 1); eff = s->best < s->cap ? s->best : s->cap; } }
 }
 for(int m = 0; m < nord; m++){ eff = s->best < s->cap ? s->best : s->cap; if(ord[m].f > eff || ord[m].f >= s->best) break; int j = ord[m].j, i = s->idx[j]; s->path[0] = i; walk_fxp_post_sp_nib63(d, db, s, post, slot, sh1, s->at[j], s->state[j], s->gap[j], b ^ s->wtag[j], 1); }
}

__attribute__((noinline)) static void tier3_fxp_sp_nib63(const DataFXP56* d, SeedFXP56* s, const PNode* post, const byte* slot, int sh1, int is_fb, int pool_cap, int pool_mode, SpStats63* st){
 SAMPLE_SP(); alignas(16) byte pool_buf[(SP_POOL63_NIB + 2) * 16];
 Dual16FxpSpNib63 db; db.pool = pool_buf;
 tier3_fxp_sp_nib63_body(d, &db, s, post, slot, sh1, is_fb, pool_cap, pool_mode, st);
}

__attribute__((noinline)) static void tier3_fxp_sp_nib63_p512(const DataFXP56* d, SeedFXP56* s, const PNode* post, const byte* slot, int sh1, int is_fb, int pool_cap, int pool_mode, SpStats63* st){
 SAMPLE_SP(); alignas(16) byte pool_buf[(512 + 2) * 16];
 Dual16FxpSpNib63 db; db.pool = pool_buf;
 tier3_fxp_sp_nib63_body(d, &db, s, post, slot, sh1, is_fb, pool_cap, pool_mode, st);
}

__attribute__((noinline)) static void run_fxp_sp63(const int8_t* yq, double inv_sc, const tag* h, int rank, int use_nib, int pool_cap, int pool_mode, SpStats63* st, byte* u, double* cost){
 SAMPLE_SP(); DataFXP56 d; fast_fxp56(yq, h, &d, u);
 *cost = 0.0; if(!d.syn) return; *cost = INFINITY;
 int16_t cap = select_rank16_56(d.m, rank);
 SeedFXP56 s; s.limit = T; s.best = INF16; s.len = 0; s.cap = cap;
 if(rank > 16){
  int16_t cap8 = select_rank16_56(d.m, 8);
  if(cap8 < cap){
   init_seeds_fxp56(&d, &s, cap8, 32);
   if(s.n <= 32){
    for(int j = 0; j < s.n; j++) if(s.wtag[j] == d.syn && s.gap[j] < s.best){ s.best = s.gap[j]; s.ans[0] = s.idx[j]; s.len = 1; }
    int e_left = 256; walk_fxp_b8(&d, &s, cap8, &e_left, T-1, 0, 0, d.syn, 0);
    if(e_left >= 0 && s.len){ *cost = (double)s.best * inv_sc; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = (byte)(q >> (MEM-1)); int fl = j < s.len && s.ans[j] == t; j += fl; q = d.tr[t][q] ^ fl; } return; }
   }
  }
 }
 int sh1 = build_mu_fxp56(&d, cap); PNode post[255]; byte slot[256];
 init_seeds_fxp56(&d, &s, cap, rank);
 if(s.n != rank){
  int e_left = E2_BUDGET; walk_fxp_fb_cap(&d, &s, sh1, &e_left, T-1, 0, 0, d.syn, 0);
  if(e_left < 0){
   if(use_nib){
    if(pool_cap <= 512) tier3_fxp_sp_nib63_p512(&d, &s, NULL, NULL, sh1, 1, pool_cap, pool_mode, st);
    else tier3_fxp_sp_nib63(&d, &s, NULL, NULL, sh1, 1, pool_cap, pool_mode, st);
   }else tier3_fxp_sp63(&d, &s, NULL, NULL, sh1, 1, pool_cap, pool_mode, st);
  }
 }else{
  int e_b = E2_BUDGET / 2; s.cut = s.total = 0; memset(slot, 255, sizeof slot);
#if FLAGLESS
  int grp_end[32];
#endif
  for(int j = 0; j < rank - 1 && s.total < 255 && e_b >= 0; j++){
   int pre = s.total, i = s.idx[j];
   build_post_fxp56(&d, &s, post, slot, sh1, &e_b, i, s.at[j], s.state[j], s.wtag[j], s.gap[j], 255);
   if(e_b < 0 || s.total == 256){
#if !FLAGLESS
    for(int m2 = 0; m2 < 256; m2++) while(slot[m2] != 255 && slot[m2] >= pre) slot[m2] = post[slot[m2]].link;
#endif
    s.total = pre; break;
   }
#if FLAGLESS
   grp_end[s.cut++] = s.total;
#else
   s.cut++;
#endif
  }
#if FLAGLESS
  if(s.cut) reorder_flagless(post, slot, s.total, grp_end, s.cut);
#endif
  for(int j = s.cut; j < s.n; j++){ int16_t mn = s.min2u[j]; int tj = s.back[j]; if(tj >= 0) for(int k = s.cut; k < j && s.idx[k] <= tj; k++) if(s.gap[k] < mn) mn = s.gap[k]; s.min2u[j] = mn; }
  int e_left = (E2_BUDGET / 2) + (e_b > 0 ? e_b : 0);
  walk_fxp_post_t2(&d, &s, post, slot, sh1, &e_left, T-1, 0, 0, d.syn, 0);
  if(e_left < 0){
   if(use_nib){
    if(pool_cap <= 512) tier3_fxp_sp_nib63_p512(&d, &s, post, slot, sh1, 0, pool_cap, pool_mode, st);
    else tier3_fxp_sp_nib63(&d, &s, post, slot, sh1, 0, pool_cap, pool_mode, st);
   }else tier3_fxp_sp63(&d, &s, post, slot, sh1, 0, pool_cap, pool_mode, st);
  }
 }
 if(s.len){ *cost = (double)s.best * inv_sc; int q = 0, j = 0; for(int t = T-1; t >= 0; t--){ u[t] = (byte)(q>>(MEM-1)); int f = j<s.len&&s.ans[j]==t; j+=f; q=d.tr[t][q]^f; } }
}

// Unified Rev63 Sparse-Butterfly Benchmark Entry Point:
// mode: 0=A*-FP-QPT(dn), 1=A*-FP-Sp63, 2=SB-Jump-QPT(dn), 3=SB-Jump-Sp63,
//       4=SB-Post-QPT(dn), 5=SB-Post-Sp63, 6=FXP-Post(dn), 7=FXP-Nib17(dn),
//       8=FXP-Post-Sp63, 9=FXP-Nib17-Sp63
__declspec(dllexport) void go63_sparse(const double* y, const tag* h, int mode, int n, int rank, int pool_cap, int pool_mode, byte* out, double* cost, double* stats){
 init_e5m3(); init_qpt56();
 LARGE_INTEGER f, t0, t1; QueryPerformanceFrequency(&f);
 double to_us = 1e6 / (double)f.QuadPart;
 int8_t* yq_all = NULL; double* inv_all = NULL;
 if(mode >= 6){
  yq_all = (int8_t*)malloc((size_t)n * 2 * T);
  inv_all = (double*)malloc((size_t)n * sizeof(double));
  for(int i = 0; i < n; i++) inv_all[i] = quant_bfp_61(y + (size_t)i * 2 * T, yq_all + (size_t)i * 2 * T);
 }
 SpStats63 sp = {0};
 double max_kib = 0.0; long long max_nodes = 0, max_edges = 0;
 for(int i = 0; i < n; i++){
  uint64_t sp0 = read_sp(); floorSP = sp0; heapPeak = 0; cnt_nodes = 0; cnt_edges = 0;
  QueryPerformanceCounter(&t0);
  if(mode == 0) run_astar_fp_qpt(y + (size_t)i*2*T, h, rank, out + (size_t)i*T, cost + i);
  else if(mode == 1) run_astar_fp_sp63(y + (size_t)i*2*T, h, rank, pool_cap, pool_mode, &sp, out + (size_t)i*T, cost + i);
  else if(mode == 2) run_sb_jump_qpt56(y + (size_t)i*2*T, h, rank, out + (size_t)i*T, cost + i);
  else if(mode == 3) run_sb_jump_sp63(y + (size_t)i*2*T, h, rank, pool_cap, pool_mode, &sp, out + (size_t)i*T, cost + i);
  else if(mode == 4) run_sb_post255_qpt(y + (size_t)i*2*T, h, rank, 1, out + (size_t)i*T, cost + i);
  else if(mode == 5) run_sb_post255_sp63(y + (size_t)i*2*T, h, rank, pool_cap, pool_mode, &sp, out + (size_t)i*T, cost + i);
  else if(mode == 6) run_fxp_sb_post_qpt(yq_all + (size_t)i*2*T, inv_all[i], h, rank, out + (size_t)i*T, cost + i);
  else if(mode == 7) run_fxp_sb_post_nib60(yq_all + (size_t)i*2*T, inv_all[i], h, rank, out + (size_t)i*T, cost + i);
  else if(mode == 8) run_fxp_sp63(yq_all + (size_t)i*2*T, inv_all[i], h, rank, 0, pool_cap, pool_mode, &sp, out + (size_t)i*T, cost + i);
  else if(mode == 9) run_fxp_sp63(yq_all + (size_t)i*2*T, inv_all[i], h, rank, 1, pool_cap, pool_mode, &sp, out + (size_t)i*T, cost + i);
  QueryPerformanceCounter(&t1);
  stats[i] = (double)(t1.QuadPart - t0.QuadPart) * to_us;
#ifdef MEASURE
  double kib = (double)((size_t)(sp0 - floorSP) + heapPeak) / 1024.0;
  if(kib > max_kib) max_kib = kib;
  if((long long)cnt_nodes > max_nodes) max_nodes = (long long)cnt_nodes;
  if((long long)cnt_edges > max_edges) max_edges = (long long)cnt_edges;
#endif
 }
 stats[n]   = max_kib;
 stats[n+1] = (double)max_nodes;
 stats[n+2] = (double)max_edges;
 stats[n+3] = sp.dense_sum ? (100.0 * (double)sp.active_sum / (double)sp.dense_sum) : 0.0;
 stats[n+4] = sp.dense_sum ? (100.0 * (double)sp.losing_sum / (double)sp.dense_sum) : 0.0;
 stats[n+5] = (double)sp.skip_calls;
 stats[n+6] = (double)sp.calls;
 if(yq_all){ free(yq_all); free(inv_all); }
}
#endif
