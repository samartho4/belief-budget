/* Hand-written forward/backward/Adam for the transformer in model.py.
 *
 * Why C: with a residual stream of 1-8 numbers, frameworks spend their time on overhead. Here the
 * innermost dimension is always 16 sequences (one AVX-512 register), so the cost does not depend on
 * how small d is. Gradients are checked against JAX autodiff in tests/test_ctrain.py.
 *
 * Build: gcc -O3 -march=native -ffast-math -mno-recip -shared -fPIC ctrain.c -o libctrain.so -lm
 */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define W 16
typedef float vf __attribute__((vector_size(64)));
typedef int32_t vi __attribute__((vector_size(64)));

static inline vf vset(float x) { return (vf)_mm512_set1_ps(x); }
static inline float hsum(vf x) { return _mm512_reduce_add_ps((__m512)x); }
static inline vf vexp(vf xx) {
  __m512 x = (__m512)xx;
  x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0f)), _mm512_set1_ps(-87.0f));
  __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), 0);
  __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
  r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
  __m512 p = _mm512_set1_ps(1.9875691500e-4f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  return (vf)_mm512_scalef_ps(p, n);
}
static inline vf vsqrt(vf x) { return (vf)_mm512_sqrt_ps((__m512)x); }
static inline vf vmaxv(vf a, vf b) { return (vf)_mm512_max_ps((__m512)a, (__m512)b); }
static inline vf relu(vf x) { return (vf)_mm512_max_ps((__m512)x, _mm512_setzero_ps()); }
/* y where x>0 else 0 */
static inline vf gate(vf x, vf y) {
  return (vf)_mm512_maskz_mov_ps(_mm512_cmp_ps_mask((__m512)x, _mm512_setzero_ps(), _CMP_GT_OQ), (__m512)y);
}

/* ------------------------------------------------------------------ RNG (xoshiro256+) */
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t nxt(uint64_t *s) {
  uint64_t r = s[0] + s[3], t = s[1] << 17;
  s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
  return r;
}
static inline double unif(uint64_t *s) { return (nxt(s) >> 11) * 0x1.0p-53; }
static float gauss(uint64_t *s) { /* Marsaglia polar, one value per call */
  double a, b, q;
  do { a = 2 * unif(s) - 1; b = 2 * unif(s) - 1; q = a * a + b * b; } while (q >= 1 || q == 0);
  return (float)(a * sqrt(-2 * log(q) / q));
}

/* ------------------------------------------------------------------ config and layout */
typedef struct {
  int V, d, L, H, dh, m, T, abspos, ln, channel, decm, rk, noqk; /* rk>0: read-out of rank rk on a stream of width d; noqk: attention by position only */
} Cfg;
typedef struct {
  int E, P, U, bU, gf, of, D1, e1, D2, A;
  int Q[8], K[8], O[8], R[8], W1[8], b1[8], W2[8], b2[8], rel[8], g1[8], o1[8], g2[8], o2[8];
  int n;
} Lay;

static void layout(const Cfg *c, Lay *o) {
  int n = 0, Hd = c->H * c->dh * c->d;
  o->E = n; n += (c->V + 1) * c->d;
  o->P = n; n += c->abspos ? c->T * c->d : 0;
  for (int l = 0; l < c->L; l++) {
    o->Q[l] = n; n += Hd; o->K[l] = n; n += Hd; o->O[l] = n; n += Hd; o->R[l] = n; n += Hd;
    o->W1[l] = n; n += c->d * c->m; o->b1[l] = n; n += c->m;
    o->W2[l] = n; n += c->m * c->d; o->b2[l] = n; n += c->d;
    o->rel[l] = n; n += c->abspos ? 0 : c->H * c->T;
    o->g1[l] = n; n += c->ln ? c->d : 0; o->o1[l] = n; n += c->ln ? c->d : 0;
    o->g2[l] = n; n += c->ln ? c->d : 0; o->o2[l] = n; n += c->ln ? c->d : 0;
  }
  o->gf = n; n += c->ln ? c->d : 0; o->of = n; n += c->ln ? c->d : 0;
  o->D1 = n; n += c->channel ? c->d * c->decm : 0; o->e1 = n; n += c->channel ? c->decm : 0;
  o->D2 = n; n += c->channel ? c->decm * c->V : 0;
  o->A = n; n += c->rk ? c->d * c->rk : 0;
  o->U = n; n += c->channel ? 0 : (c->rk ? c->rk : c->d) * c->V;
  o->bU = n; n += c->V;
  o->n = n;
}
int n_params(const int *ic) { Lay o; layout((const Cfg *)ic, &o); return o.n; }

/* ------------------------------------------------------------------ per-block activations */
typedef struct {
  vf *res;            /* (2L+1, T, d) residual stream after embed, each attn, each mlp */
  vf *xa, *xm;        /* (L,T,d) inputs to attention / MLP (after LN if any) */
  vf *sda, *sdm;      /* (L,T) LN standard deviations */
  vf *q, *k, *v, *z;  /* (L,H,T,dh) */
  vf *a;              /* (L,H,T,T) */
  vf *pre;            /* (L,T,m) */
  vf *xf, *sdf;       /* final (T,d),(T) */
  vf *ch, *dpre;      /* channel output (T,d), decoder pre-activation (T,decm) */
  vf *lg;             /* (T,V) logits -> d loss / d logits */
} Act;

static vf *alloc(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, (n ? n : 1) * sizeof(vf))) abort(); memset(p, 0, (n ? n : 1) * sizeof(vf)); return p; }
static void act_new(Act *A, const Cfg *c) {
  size_t T = c->T, d = c->d, L = c->L, HT = c->H * c->T;
  A->res = alloc((2 * L + 1) * T * d); A->xa = alloc(L * T * d); A->xm = alloc(L * T * d);
  A->sda = alloc(L * T); A->sdm = alloc(L * T);
  A->q = alloc(L * HT * c->dh); A->k = alloc(L * HT * c->dh); A->v = alloc(L * HT * c->dh); A->z = alloc(L * HT * c->dh);
  A->a = alloc(L * HT * T); A->pre = alloc(L * T * c->m);
  A->xf = alloc(T * d); A->sdf = alloc(T); A->ch = alloc(T * d); A->dpre = alloc(T * (c->channel ? c->decm : 1));
  A->lg = alloc(T * c->V);
}
static void act_free(Act *A) {
  vf **p = (vf **)A; for (size_t i = 0; i < sizeof(Act) / sizeof(vf *); i++) free(p[i]);
}

static void ln_fwd(const vf *x, vf *y, vf *sd, const float *g, const float *o, int T, int d) {
  for (int t = 0; t < T; t++) {
    vf mu = vset(0), s = vset(0);
    for (int i = 0; i < d; i++) mu += x[t * d + i];
    mu /= (float)d;
    for (int i = 0; i < d; i++) { vf e = x[t * d + i] - mu; s += e * e; }
    s = vsqrt(s / (float)d + 1e-6f); sd[t] = s;
    for (int i = 0; i < d; i++) y[t * d + i] = (x[t * d + i] - mu) / s * g[i] + o[i];
  }
}
/* dy (T,d) -> adds to dx, gg, go.  y = xn*g+o */
static void ln_bwd(const vf *y, const vf *sd, const vf *dy, vf *dx, const float *g, const float *o, vf *gg, vf *go, int T, int d) {
  vf xn[64], dn[64];
  for (int t = 0; t < T; t++) {
    vf mu = vset(0), pr = vset(0);
    for (int i = 0; i < d; i++) {
      float gi = g[i] == 0 ? 1e-12f : g[i];
      xn[i] = (y[t * d + i] - o[i]) / gi; dn[i] = dy[t * d + i] * g[i];
      gg[i] += dy[t * d + i] * xn[i]; go[i] += dy[t * d + i];
      mu += dn[i]; pr += dn[i] * xn[i];
    }
    mu /= (float)d; pr /= (float)d;
    for (int i = 0; i < d; i++) dx[t * d + i] += (dn[i] - mu - xn[i] * pr) / sd[t];
  }
}

/* token arrays are (T,W) */
static void encode_fwd(const Cfg *c, const Lay *o, const float *p, const int32_t *tin, Act *A) {
  int T = c->T, d = c->d, H = c->H, dh = c->dh, m = c->m;
  float sc = c->noqk ? 0.0f : 1.0f / sqrtf((float)dh);
  vf *r = A->res;
  for (int t = 0; t < T; t++) for (int i = 0; i < d; i++) {
    float *x = (float *)&r[t * d + i];
    for (int w = 0; w < W; w++) x[w] = p[o->E + tin[t * W + w] * d + i];
    if (c->abspos) r[t * d + i] += p[o->P + t * d + i];
  }
  for (int l = 0; l < c->L; l++) {
    vf *r0 = A->res + 2 * l * T * d, *r1 = r0 + T * d, *r2 = r1 + T * d;
    vf *x = A->xa + l * T * d;
    if (c->ln) ln_fwd(r0, x, A->sda + l * T, p + o->g1[l], p + o->o1[l], T, d); else memcpy(x, r0, T * d * sizeof(vf));
    memcpy(r1, r0, T * d * sizeof(vf));
    for (int h = 0; h < H; h++) {
      const float *Q = p + o->Q[l] + h * d * dh, *K = p + o->K[l] + h * d * dh, *O = p + o->O[l] + h * d * dh, *R = p + o->R[l] + h * dh * d;
      const float *rel = c->abspos ? NULL : p + o->rel[l] + h * T;
      vf *q = A->q + (l * H + h) * T * dh, *k = A->k + (l * H + h) * T * dh, *v = A->v + (l * H + h) * T * dh, *z = A->z + (l * H + h) * T * dh;
      vf *a = A->a + (l * H + h) * T * T;
      for (int t = 0; t < T; t++) for (int e = 0; e < dh; e++) {
        vf qq = vset(0), kk = vset(0), vv = vset(0);
        for (int i = 0; i < d; i++) { vf xi = x[t * d + i]; qq += xi * Q[i * dh + e]; kk += xi * K[i * dh + e]; vv += xi * O[i * dh + e]; }
        q[t * dh + e] = qq * sc; k[t * dh + e] = kk; v[t * dh + e] = vv;
      }
      for (int t = 0; t < T; t++) {
        vf *at = a + t * T, mx = vset(-1e30f);
        for (int s = 0; s <= t; s++) {
          vf y = vset(rel ? rel[t - s] : 0.0f);
          for (int e = 0; e < dh; e++) y += q[t * dh + e] * k[s * dh + e];
          at[s] = y; mx = vmaxv(mx, y);
        }
        vf Z = vset(0);
        for (int s = 0; s <= t; s++) { at[s] = vexp(at[s] - mx); Z += at[s]; }
        vf iZ = 1.0f / Z;
        for (int e = 0; e < dh; e++) z[t * dh + e] = vset(0);
        for (int s = 0; s <= t; s++) { at[s] *= iZ; for (int e = 0; e < dh; e++) z[t * dh + e] += at[s] * v[s * dh + e]; }
        for (int i = 0; i < d; i++) { vf y = vset(0); for (int e = 0; e < dh; e++) y += z[t * dh + e] * R[e * d + i]; r1[t * d + i] += y; }
      }
    }
    vf *y = A->xm + l * T * d, *pre = A->pre + l * T * m;
    if (c->ln) ln_fwd(r1, y, A->sdm + l * T, p + o->g2[l], p + o->o2[l], T, d); else memcpy(y, r1, T * d * sizeof(vf));
    const float *W1 = p + o->W1[l], *b1 = p + o->b1[l], *W2 = p + o->W2[l], *b2 = p + o->b2[l];
    for (int t = 0; t < T; t++) {
      for (int i = 0; i < d; i++) r2[t * d + i] = r1[t * d + i] + b2[i];
      for (int j = 0; j < m; j++) {
        vf s = vset(b1[j]);
        for (int i = 0; i < d; i++) s += y[t * d + i] * W1[i * m + j];
        pre[t * m + j] = s; s = relu(s);
        for (int i = 0; i < d; i++) r2[t * d + i] += s * W2[j * d + i];
      }
    }
  }
  vf *rf = A->res + 2 * c->L * T * d;
  if (c->ln) ln_fwd(rf, A->xf, A->sdf, p + o->gf, p + o->of, T, d); else memcpy(A->xf, rf, T * d * sizeof(vf));
}

static void readout_fwd(const Cfg *c, const Lay *o, const float *p, Act *A) {
  int T = c->T, d = c->d, V = c->V;
  const float *bU = p + o->bU;
  if (!c->channel) {
    const float *U = p + o->U; const vf *x = A->xf; int D = d;
    if (c->rk) {
      const float *M = p + o->A; D = c->rk; x = A->ch;
      for (int t = 0; t < T; t++) for (int r = 0; r < D; r++) {
        vf s = vset(0);
        for (int i = 0; i < d; i++) s += A->xf[t * d + i] * M[i * D + r];
        A->ch[t * D + r] = s;
      }
    }
    for (int t = 0; t < T; t++) for (int v = 0; v < V; v++) {
      vf s = vset(bU[v]);
      for (int i = 0; i < D; i++) s += x[t * D + i] * U[i * V + v];
      A->lg[t * V + v] = s;
    }
  } else {
    const float *D1 = p + o->D1, *e1 = p + o->e1, *D2 = p + o->D2; int m = c->decm;
    for (int t = 0; t < T; t++) {
      vf *lg = A->lg + t * V;
      for (int v = 0; v < V; v++) lg[v] = vset(bU[v]);
      for (int j = 0; j < m; j++) {
        vf s = vset(e1[j]);
        for (int i = 0; i < d; i++) s += A->ch[t * d + i] * D1[i * m + j];
        A->dpre[t * m + j] = s; s = relu(s);
        for (int v = 0; v < V; v++) lg[v] += s * D2[j * V + v];
      }
    }
  }
}
/* logits -> probabilities in place */
static void softmax_rows(vf *lg, int T, int V) {
  for (int t = 0; t < T; t++) {
    vf mx = vset(-1e30f), Z = vset(0); vf *x = lg + t * V;
    for (int v = 0; v < V; v++) mx = vmaxv(mx, x[v]);
    for (int v = 0; v < V; v++) { x[v] = vexp(x[v] - mx); Z += x[v]; }
    Z = 1.0f / Z;
    for (int v = 0; v < V; v++) x[v] *= Z;
  }
}

/* A->lg holds dL/dlogits. Produces gradient wrt the read-out input (T,d) in dx. */
static void readout_bwd(const Cfg *c, const Lay *o, const float *p, Act *A, vf *g, vf *dx) {
  int T = c->T, d = c->d, V = c->V;
  memset(dx, 0, T * d * sizeof(vf));
  vf *gb = g + o->bU;
  if (!c->channel && c->rk) {
    const float *U = p + o->U, *M = p + o->A; vf *gU = g + o->U, *gM = g + o->A; int D = c->rk;
    for (int t = 0; t < T; t++) for (int r = 0; r < D; r++) {
      vf s = vset(0), y = A->ch[t * D + r];
      for (int v = 0; v < V; v++) { vf e = A->lg[t * V + v]; s += e * U[r * V + v]; gU[r * V + v] += y * e; if (!r) gb[v] += e; }
      for (int i = 0; i < d; i++) { gM[i * D + r] += A->xf[t * d + i] * s; dx[t * d + i] += s * M[i * D + r]; }
    }
  } else if (!c->channel) {
    const float *U = p + o->U; vf *gU = g + o->U;
    for (int t = 0; t < T; t++) for (int v = 0; v < V; v++) {
      vf e = A->lg[t * V + v]; gb[v] += e;
      for (int i = 0; i < d; i++) { gU[i * V + v] += A->xf[t * d + i] * e; dx[t * d + i] += e * U[i * V + v]; }
    }
  } else {
    const float *D1 = p + o->D1, *D2 = p + o->D2; int m = c->decm;
    vf *gD1 = g + o->D1, *ge1 = g + o->e1, *gD2 = g + o->D2;
    for (int t = 0; t < T; t++) {
      vf *lg = A->lg + t * V;
      for (int v = 0; v < V; v++) gb[v] += lg[v];
      for (int j = 0; j < m; j++) {
        vf pr = A->dpre[t * m + j], ac = relu(pr), s = vset(0);
        for (int v = 0; v < V; v++) { s += lg[v] * D2[j * V + v]; gD2[j * V + v] += ac * lg[v]; }
        s = gate(pr, s); ge1[j] += s;
        for (int i = 0; i < d; i++) { gD1[i * m + j] += A->ch[t * d + i] * s; dx[t * d + i] += s * D1[i * m + j]; }
      }
    }
  }
}

/* dxf: gradient wrt xf (final, after LN). */
static void encode_bwd(const Cfg *c, const Lay *o, const float *p, const int32_t *tin, Act *A, vf *g, float *gE, vf *dxf, vf *wk) {
  int T = c->T, d = c->d, H = c->H, dh = c->dh, m = c->m;
  float sc = c->noqk ? 0.0f : 1.0f / sqrtf((float)dh);
  vf *dr = wk, *dx = wk + T * d, *dq = dx + T * d, *dk = dq + T * dh, *dv = dk + T * dh;
  if (c->ln) { memset(dr, 0, T * d * sizeof(vf)); ln_bwd(A->xf, A->sdf, dxf, dr, p + o->gf, p + o->of, g + o->gf, g + o->of, T, d); }
  else memcpy(dr, dxf, T * d * sizeof(vf));
  for (int l = c->L - 1; l >= 0; l--) {
    /* MLP */
    const float *W1 = p + o->W1[l], *W2 = p + o->W2[l];
    vf *gW1 = g + o->W1[l], *gb1 = g + o->b1[l], *gW2 = g + o->W2[l], *gb2 = g + o->b2[l];
    vf *y = A->xm + l * T * d, *pre = A->pre + l * T * m;
    memset(dx, 0, T * d * sizeof(vf));
    for (int t = 0; t < T; t++) {
      vf *drt = dr + t * d;
      for (int i = 0; i < d; i++) gb2[i] += drt[i];
      for (int j = 0; j < m; j++) {
        vf pr = pre[t * m + j], ac = relu(pr), s = vset(0);
        for (int i = 0; i < d; i++) { s += drt[i] * W2[j * d + i]; gW2[j * d + i] += ac * drt[i]; }
        s = gate(pr, s); gb1[j] += s;
        for (int i = 0; i < d; i++) { gW1[i * m + j] += y[t * d + i] * s; dx[t * d + i] += s * W1[i * m + j]; }
      }
    }
    if (c->ln) ln_bwd(y, A->sdm + l * T, dx, dr, p + o->g2[l], p + o->o2[l], g + o->g2[l], g + o->o2[l], T, d);
    else for (int i = 0; i < T * d; i++) dr[i] += dx[i];
    /* attention: dr is now the gradient wrt r1 */
    vf *x = A->xa + l * T * d;
    memset(dx, 0, T * d * sizeof(vf));
    for (int h = 0; h < H; h++) {
      const float *Q = p + o->Q[l] + h * d * dh, *K = p + o->K[l] + h * d * dh, *O = p + o->O[l] + h * d * dh, *R = p + o->R[l] + h * dh * d;
      vf *gQ = g + o->Q[l] + h * d * dh, *gK = g + o->K[l] + h * d * dh, *gO = g + o->O[l] + h * d * dh, *gR = g + o->R[l] + h * dh * d;
      vf *grel = c->abspos ? NULL : g + o->rel[l] + h * T;
      vf *q = A->q + (l * H + h) * T * dh, *k = A->k + (l * H + h) * T * dh, *v = A->v + (l * H + h) * T * dh, *z = A->z + (l * H + h) * T * dh;
      vf *a = A->a + (l * H + h) * T * T;
      memset(dq, 0, 3 * T * dh * sizeof(vf));
      for (int t = 0; t < T; t++) {
        vf dz[64], da[1024];
        for (int e = 0; e < dh; e++) {
          vf s = vset(0), ze = z[t * dh + e];
          for (int i = 0; i < d; i++) { s += dr[t * d + i] * R[e * d + i]; gR[e * d + i] += ze * dr[t * d + i]; }
          dz[e] = s;
        }
        vf *at = a + t * T, mu = vset(0);
        for (int s = 0; s <= t; s++) {
          vf y2 = vset(0);
          for (int e = 0; e < dh; e++) { y2 += dz[e] * v[s * dh + e]; dv[s * dh + e] += at[s] * dz[e]; }
          da[s] = y2; mu += at[s] * y2;
        }
        for (int s = 0; s <= t; s++) {
          vf ds = at[s] * (da[s] - mu);
          if (grel) grel[t - s] += ds;
          for (int e = 0; e < dh; e++) { dq[t * dh + e] += ds * k[s * dh + e]; dk[s * dh + e] += ds * q[t * dh + e]; }
        }
      }
      for (int t = 0; t < T; t++) for (int e = 0; e < dh; e++) {
        vf a1 = dq[t * dh + e] * sc, a2 = dk[t * dh + e], a3 = dv[t * dh + e];
        for (int i = 0; i < d; i++) {
          vf xi = x[t * d + i];
          gQ[i * dh + e] += xi * a1; gK[i * dh + e] += xi * a2; gO[i * dh + e] += xi * a3;
          dx[t * d + i] += a1 * Q[i * dh + e] + a2 * K[i * dh + e] + a3 * O[i * dh + e];
        }
      }
    }
    if (c->ln) ln_bwd(x, A->sda + l * T, dx, dr, p + o->g1[l], p + o->o1[l], g + o->g1[l], g + o->o1[l], T, d);
    else for (int i = 0; i < T * d; i++) dr[i] += dx[i];
  }
  for (int t = 0; t < T; t++) for (int i = 0; i < d; i++) {
    const float *e = (const float *)&dr[t * d + i];
    for (int w = 0; w < W; w++) gE[tin[t * W + w] * d + i] += e[w];
    if (c->abspos) g[o->P + t * d + i] += dr[t * d + i];
  }
}

/* One batch: nb blocks of 16 sequences. noise: (nb,T,d,W) or NULL. grad: n_params floats (overwritten). */
typedef struct { Act *A; vf *g, *dx, *wk; float *gE; int nb; } Mem;
static void mem_new(Mem *M, const Cfg *c, int nb) {
  Lay o; layout(c, &o);
  M->nb = nb; M->A = malloc(nb * sizeof(Act)); for (int b = 0; b < nb; b++) act_new(&M->A[b], c);
  M->g = alloc(o.n); M->dx = alloc((size_t)nb * c->T * c->d); M->wk = alloc(2 * c->T * c->d + 3 * c->T * c->dh);
  M->gE = malloc((c->V + 1) * c->d * sizeof(float));
}
static void mem_free(Mem *M) { for (int b = 0; b < M->nb; b++) act_free(&M->A[b]); free(M->A); free(M->g); free(M->dx); free(M->wk); free(M->gE); }

static float batch_grad(const Cfg *c, const Lay *o, const float *p, const int32_t *tin, const int32_t *tgt, const float *noise, float snr, float *grad, Mem *M) {
  int T = c->T, d = c->d, V = c->V, nb = M->nb; size_t Td = (size_t)T * d;
  float N = (float)(nb * W * T);
  memset(M->g, 0, o->n * sizeof(vf)); memset(M->gE, 0, (V + 1) * d * sizeof(float));
  for (int b = 0; b < nb; b++) encode_fwd(c, o, p, tin + (size_t)b * T * W, &M->A[b]);
  float gain = 1, pw = 0;
  if (c->channel) {
    vf s = vset(0);
    for (int b = 0; b < nb; b++) for (size_t i = 0; i < Td; i++) s += M->A[b].xf[i] * M->A[b].xf[i];
    pw = hsum(s) / N + 1e-9f; gain = sqrtf(snr / pw);
    for (int b = 0; b < nb; b++) for (size_t i = 0; i < Td; i++)
      M->A[b].ch[i] = M->A[b].xf[i] * gain + (vf)_mm512_loadu_ps(noise + (b * Td + i) * W);
  }
  double loss = 0; float dg = 0;
  for (int b = 0; b < nb; b++) {
    Act *A = &M->A[b];
    readout_fwd(c, o, p, A); softmax_rows(A->lg, T, V);
    for (int t = 0; t < T; t++) for (int w = 0; w < W; w++) {
      float *x = (float *)&A->lg[t * V + tgt[((size_t)b * T + t) * W + w]] + w;
      loss -= logf(*x + 1e-30f); *x -= 1.0f;
    }
    for (int i = 0; i < T * V; i++) A->lg[i] /= N;
    readout_bwd(c, o, p, A, M->g, M->dx + b * Td);
    if (c->channel) { vf s = vset(0); for (size_t i = 0; i < Td; i++) s += M->dx[b * Td + i] * A->xf[i]; dg += hsum(s); }
  }
  for (int b = 0; b < nb; b++) {
    vf *dx = M->dx + b * Td;
    if (c->channel) { float k = -dg * gain / (pw * N); for (size_t i = 0; i < Td; i++) dx[i] = dx[i] * gain + M->A[b].xf[i] * k; }
    encode_bwd(c, o, p, tin + (size_t)b * T * W, &M->A[b], M->g, M->gE, dx, M->wk);
  }
  for (int i = 0; i < o->n; i++) grad[i] = hsum(M->g[i]);
  for (int i = 0; i < (V + 1) * d; i++) grad[o->E + i] = M->gE[i];
  return (float)(loss / N);
}

float loss_grad(const int *ic, const float *p, int nb, const int32_t *tin, const int32_t *tgt, const float *noise, float snr, float *grad) {
  const Cfg *c = (const Cfg *)ic; Lay o; layout(c, &o); Mem M; mem_new(&M, c, nb);
  float l = batch_grad(c, &o, p, tin, tgt, noise, snr, grad, &M); mem_free(&M); return l;
}

/* Exact sampler for products of switching processes, written straight into (T,W) token blocks. */
static void sample_block(uint64_t *rs, int K, const int *ns, const int *hard, const float *eps, const float *u, int V, int T, int32_t *tin, int32_t *tgt) {
  for (int w = 0; w < W; w++) {
    int c[16], s[16];
    for (int k = 0; k < K; k++) { c[k] = (int)(unif(rs) * ns[k]); s[k] = 0; }
    int prev = V;
    for (int t = 0; t < T; t++) {
      int tok = 0;
      for (int k = 0; k < K; k++) {
        int n = ns[k];
        if (t > 0) { double r = unif(rs); if (r < eps[k]) { int j = 1 + (int)(r / eps[k] * (n - 1)); if (j > n - 1) j = n - 1; c[k] = (c[k] + j) % n; } }
        int y = c[k]; double r = unif(rs);
        if (r < u[k]) { int j = 1 + (int)(r / u[k] * (n - 1)); if (j > n - 1) j = n - 1; y = (y + j) % n; }
        if (hard[k]) { s[k] = (s[k] + y) % n; y = s[k]; }
        tok = tok * n + y;
      }
      tin[t * W + w] = prev; tgt[t * W + w] = tok; prev = tok;
    }
  }
}
void sample_tokens(uint64_t *rs, int K, const int *ns, const int *hard, const float *eps, const float *u, int V, int T, int nb, int32_t *tin, int32_t *tgt) {
  for (int b = 0; b < nb; b++) sample_block(rs, K, ns, hard, eps, u, V, T, tin + (size_t)b * T * W, tgt + (size_t)b * T * W);
}

/* Adam with global-norm clipping, linear warm-up and cosine decay. tokens: optional external data
 * source of shape (nseq, T+1) (first column is the BOS id); when NULL sequences are sampled here. */
void train_chunk(const int *ic, int nb, float lr, float lr_end, int warmup, int total, float clip, float snr,
                 int K, const int *ns, const int *hard, const float *eps, const float *u,
                 const int32_t *data, int64_t ndata,
                 float *p, float *m1, float *m2, uint64_t *rs, int step0, int nsteps, float *loss_out) {
  const Cfg *c = (const Cfg *)ic; Lay o; layout(c, &o); Mem M; mem_new(&M, c, nb);
  int T = c->T; float *g = malloc(o.n * sizeof(float));
  int32_t *tin = malloc((size_t)nb * T * W * 4), *tgt = malloc((size_t)nb * T * W * 4);
  size_t nn = c->channel ? (size_t)nb * T * c->d * W : 0; float *noise = nn ? malloc(nn * 4) : NULL;
  const float B1 = 0.9f, B2 = 0.98f;
  unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040); /* flush denormals: tiny squared gradients */
  for (int st = step0; st < step0 + nsteps; st++) {
    if (!data) sample_tokens(rs, K, ns, hard, eps, u, c->V, T, nb, tin, tgt);
    else for (int b = 0; b < nb; b++) for (int w = 0; w < W; w++) {
      const int32_t *row = data + (int64_t)(unif(rs) * ndata) * (T + 1);
      for (int t = 0; t < T; t++) { tin[((size_t)b * T + t) * W + w] = row[t]; tgt[((size_t)b * T + t) * W + w] = row[t + 1]; }
    }
    for (size_t i = 0; i < nn; i++) noise[i] = gauss(rs);
    float l = batch_grad(c, &o, p, tin, tgt, noise, snr, g, &M);
    loss_out[st - step0] = l;
    double gn = 0; for (int i = 0; i < o.n; i++) gn += (double)g[i] * g[i];
    gn = sqrt(gn); float cs = gn > clip ? (float)(clip / gn) : 1.0f;
    float a = st < warmup ? lr * (st + 1) / warmup
                          : lr * (lr_end + (1 - lr_end) * 0.5f * (1 + cosf(3.14159265f * (st - warmup) / (float)(total - warmup))));
    float c1 = 1 - powf(B1, st + 1), c2 = 1 - powf(B2, st + 1);
    for (int i = 0; i < o.n; i++) {
      float gi = g[i] * cs;
      m1[i] = B1 * m1[i] + (1 - B1) * gi; m2[i] = B2 * m2[i] + (1 - B2) * gi * gi;
      p[i] -= a * (m1[i] / c1) / sqrtf(m2[i] / c2 + 1e-16f);
    }
  }
  _mm_setcsr(csr);
  free(g); free(tin); free(tgt); free(noise); mem_free(&M);
}

/* Forward pass for evaluation. toks (nb,T,W). probs (nb,T,W,V); res (nb,2L+1,T,W,d) if not NULL;
 * chan (nb,T,W,d): noiseless channel input after power scaling with the supplied gain, if not NULL.
 * mean power of the read-out input is returned (needed to fix `gain`). */
float forward(const int *ic, const float *p, int nb, const int32_t *tin, const float *noise, float gain, float *probs, float *res, float *chan) {
  const Cfg *c = (const Cfg *)ic; Lay o; layout(c, &o); Act A; act_new(&A, c);
  int T = c->T, d = c->d, V = c->V, S = 2 * c->L + 1; double pw = 0;
  for (int b = 0; b < nb; b++) {
    encode_fwd(c, &o, p, tin + (size_t)b * T * W, &A);
    for (int i = 0; i < T * d; i++) pw += hsum(A.xf[i] * A.xf[i]);
    if (c->channel) for (int i = 0; i < T * d; i++) {
      vf z = A.xf[i] * gain;
      if (chan) { const float *y = (const float *)&z; for (int w = 0; w < W; w++) chan[(((size_t)b * T + i / d) * W + w) * d + i % d] = y[w]; }
      if (noise) z += (vf)_mm512_loadu_ps(noise + ((size_t)b * T * d + i) * W);
      A.ch[i] = z;
    }
    if (probs) {
      readout_fwd(c, &o, p, &A); softmax_rows(A.lg, T, V);
      for (int t = 0; t < T; t++) for (int v = 0; v < V; v++) { const float *y = (const float *)&A.lg[t * V + v]; for (int w = 0; w < W; w++) probs[(((size_t)b * T + t) * W + w) * V + v] = y[w]; }
    }
    if (res) for (int s = 0; s < S; s++) for (int t = 0; t < T; t++) for (int i = 0; i < d; i++) {
      const float *y = (const float *)&A.res[(s * T + t) * d + i];
      for (int w = 0; w < W; w++) res[((((size_t)b * S + s) * T + t) * W + w) * d + i] = y[w];
    }
  }
  act_free(&A);
  return (float)(pw / ((double)nb * W * T));
}
