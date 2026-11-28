#include <klib.h>
#include <stdint.h>
#include "vroofline_data.h"

extern void roof_l1d_stream(const void *buf, int nbytes);
extern void roof_compute_vqdot_i8(int iters);
extern void roof_compute_vqdot_i4(int iters);
extern void roof_compute_rvv_vert(int iters);
extern void gemv4_vqdot_m1(const int8_t *W_m1, const int8_t *x, int32_t *out, int K);
extern void gemv16_vqdot_m4(const int8_t *W_m4, const int8_t *x, int32_t *out, int K);
extern void gemm16x4_vqdot_m4(const int8_t *W_m4, const int8_t *X, int32_t *Out, int K, int x_stride);
extern void gemm16x4_vqdot_i4(const uint16_t *W4, const uint16_t *X4, int16_t *Out, int K, int x4_stride_bytes);
extern void gemv4_rvv_vert_s(const int8_t *W, const int8_t *x, int32_t *out, int K, int stride);
extern void gemv16_vqdot_i4(const uint16_t *W4, const uint16_t *x4, int16_t *out, int K);

static inline void enable_vs(void) {
  __asm__ volatile ("li t0, 0x600; csrs mstatus, t0" ::: "t0");
}

typedef struct {
  uint64_t cyc, inst, fe_stall, be_stall, uops, ex_stall, ld_stall, vf_enq, vf_full, l1d_ld, l1d_miss;
} hpm_t;

#ifdef ENABLE_HPM
static inline void hpm_init(void) {
  __asm__ volatile ("csrw 0x320, zero");
  uint64_t e5  = 5ULL, e6 = 6ULL, e52 = 52ULL, e67 = 67ULL, e68 = 68ULL, e82 = 82ULL, e83 = 83ULL;
  uint64_t add2 = (4ULL << 40) | (4ULL << 45);
  uint64_t m_ld   = add2 | 6ULL  | (15ULL << 10) | (24ULL << 20);
  uint64_t m_miss = add2 | 7ULL  | (16ULL << 10) | (25ULL << 20);
  __asm__ volatile (
    "csrw 0x32b, %0\n csrw 0x32c, %1\n csrw 0x32d, %2\n csrw 0x32e, %3\n"
    "csrw 0x32f, %4\n csrw 0x330, %5\n csrw 0x331, %6\n csrw 0x333, %7\n csrw 0x334, %8\n"
    :: "r"(e5), "r"(e6), "r"(e52), "r"(e67), "r"(e68), "r"(e82), "r"(e83), "r"(m_ld), "r"(m_miss)
  );
}
static inline void hpm_read(hpm_t *h) {
  __asm__ volatile (
    "csrr %0, 0xb00\n csrr %1, 0xb02\n csrr %2, 0xb0b\n csrr %3, 0xb0c\n"
    "csrr %4, 0xb0d\n csrr %5, 0xb0e\n csrr %6, 0xb0f\n csrr %7, 0xb10\n"
    "csrr %8, 0xb11\n csrr %9, 0xb13\n csrr %10, 0xb14\n"
    : "=r"(h->cyc), "=r"(h->inst), "=r"(h->fe_stall), "=r"(h->be_stall),
      "=r"(h->uops), "=r"(h->ex_stall), "=r"(h->ld_stall),
      "=r"(h->vf_enq), "=r"(h->vf_full), "=r"(h->l1d_ld), "=r"(h->l1d_miss)
  );
}
#else
static inline void hpm_init(void) {}
static inline void hpm_read(hpm_t *h) {
  uint64_t c = 0, ins = 0;
  __asm__ volatile ("rdcycle %0; rdinstret %1" : "=r"(c), "=r"(ins));
  h->cyc = c; h->inst = ins;
  h->fe_stall = h->be_stall = h->uops = h->ex_stall = h->ld_stall = 0;
  h->vf_enq = h->vf_full = h->l1d_ld = h->l1d_miss = 0;
}
#endif

static void hpm_print(const char *tag, const hpm_t *a, const hpm_t *b, uint64_t macs, uint64_t bytes) {
  uint64_t cyc  = b->cyc - a->cyc;
  uint64_t inst = b->inst - a->inst;
  uint64_t fe   = b->fe_stall - a->fe_stall;
  uint64_t be   = b->be_stall - a->be_stall;
  uint64_t uops = b->uops - a->uops;
  uint64_t ex   = b->ex_stall - a->ex_stall;
  uint64_t ld   = b->ld_stall - a->ld_stall;
  uint64_t vfe  = b->vf_enq - a->vf_enq;
  uint64_t vff  = b->vf_full - a->vf_full;
  uint64_t l1ld = b->l1d_ld - a->l1d_ld;
  uint64_t l1ms = b->l1d_miss - a->l1d_miss;
  uint64_t ipc100   = cyc ? (inst * 100) / cyc : 0;
  uint64_t mac_c100 = cyc ? (macs * 100) / cyc : 0;
  uint64_t oi100    = bytes ? (macs * 100) / bytes : 0;
  uint64_t bw100    = cyc ? (bytes * 100) / cyc : 0;
  printf("HPM,%s,cyc=%d,inst=%d,uop=%d,ipc=%d.%02d,macs=%d,bytes=%d,OI=%d.%02d,MAC_c=%d.%02d,BW_c=%d.%02d,fe=%d,be=%d,ex=%d,ld=%d,vf_enq=%d,vf_full=%d,l1ld=%d,l1ms=%d\n",
         tag, (int)cyc, (int)inst, (int)uops, (int)(ipc100/100), (int)(ipc100%100),
         (int)macs, (int)bytes, (int)(oi100/100), (int)(oi100%100),
         (int)(mac_c100/100), (int)(mac_c100%100), (int)(bw100/100), (int)(bw100%100),
         (int)fe, (int)be, (int)ex, (int)ld, (int)vfe, (int)vff, (int)l1ld, (int)l1ms);
}

static int32_t Y_gm_rvv[4][GM_M] __attribute__((aligned(64)));
static int32_t Y_gm_vq[4][GM_M]  __attribute__((aligned(64)));
static int32_t Y_gm_m1[GM_M]     __attribute__((aligned(64)));
static int16_t Y4_out[4][GM_M]   __attribute__((aligned(64)));
static int8_t  q_q[DM], k_q[DM], v_q[DM], h_att[DM], h_ff[DF] __attribute__((aligned(64)));
static int32_t tmp32[DF], y_rvv[DM], y_vq[DM] __attribute__((aligned(64)));

static inline int8_t quant_relu(int32_t v)  { v >>= 5; if (v < 0) v = 0; if (v > 127) v = 127; return (int8_t)v; }
static inline int8_t quant_clamp(int32_t v) { v >>= 5; if (v < -127) v = -127; if (v > 127) v = 127; return (int8_t)v; }

static void linear_rvv(const int8_t *W, const int8_t *x, int32_t *y, int M, int K) {
  for (int r = 0; r < M; r += 4) gemv4_rvv_vert_s(W + r * K, x, y + r, K, K);
}
static void linear_vqdot(const int8_t *Wp, const int8_t *x, int32_t *y, int M, int K) {
  int blk_bytes = (K / 4) * 64;
  for (int b = 0; b < M / 16; b++) gemv16_vqdot_m4(Wp + b * blk_bytes, x, y + b * 16, K);
}

static void transformer_layer(int use_vqdot, int32_t *out) {
  if (use_vqdot) {
    linear_vqdot(Wq_p, x_in, tmp32, DM, DM); for (int i=0;i<DM;i++) q_q[i]=quant_clamp(tmp32[i]);
    linear_vqdot(Wk_p, x_in, tmp32, DM, DM); for (int i=0;i<DM;i++) k_q[i]=quant_clamp(tmp32[i]);
    linear_vqdot(Wv_p, x_in, tmp32, DM, DM); for (int i=0;i<DM;i++) v_q[i]=quant_clamp(tmp32[i]);
  } else {
    linear_rvv(Wq, x_in, tmp32, DM, DM); for (int i=0;i<DM;i++) q_q[i]=quant_clamp(tmp32[i]);
    linear_rvv(Wk, x_in, tmp32, DM, DM); for (int i=0;i<DM;i++) k_q[i]=quant_clamp(tmp32[i]);
    linear_rvv(Wv, x_in, tmp32, DM, DM); for (int i=0;i<DM;i++) v_q[i]=quant_clamp(tmp32[i]);
  }
  int32_t score = 0;
  for (int i=0;i<DM;i++) score += (int32_t)q_q[i] * (int32_t)k_q[i];
  int32_t alpha = (score >> 8) + 1;
  for (int i=0;i<DM;i++) h_att[i] = quant_clamp((int32_t)v_q[i] * alpha);
  if (use_vqdot) linear_vqdot(Wo_p, h_att, tmp32, DM, DM);
  else           linear_rvv(Wo, h_att, tmp32, DM, DM);
  for (int i=0;i<DM;i++) h_att[i] = quant_clamp(tmp32[i] + ((int32_t)x_in[i] << 5));
  if (use_vqdot) {
    linear_vqdot(Wup_p, h_att, tmp32, DF, DM);
    for (int i=0;i<DF;i++) h_ff[i] = quant_relu(tmp32[i]);
    linear_vqdot(Wdn_p, h_ff, out, DM, DF);
  } else {
    linear_rvv(Wup, h_att, tmp32, DF, DM);
    for (int i=0;i<DF;i++) h_ff[i] = quant_relu(tmp32[i]);
    linear_rvv(Wdn, h_ff, out, DM, DF);
  }
  for (int i=0;i<DM;i++) out[i] += ((int32_t)h_att[i] << 5);
}

int main(void) {
  enable_vs();
  hpm_init();
  hpm_t a, b;

  /* 1. Empirical Hardware Roofs (warmed up) */
  roof_l1d_stream(stream_buf, 2048);
  hpm_read(&a); roof_l1d_stream(stream_buf, 2048); hpm_read(&b);
  hpm_print("ROOF_L1D_2KB", &a, &b, 0, 2048);

  roof_compute_rvv_vert(16);
  hpm_read(&a); roof_compute_rvv_vert(32); hpm_read(&b);
  hpm_print("ROOF_COMP_RVV_VERT", &a, &b, 32 * 16, 1);

  roof_compute_vqdot_i8(16);
  hpm_read(&a); roof_compute_vqdot_i8(32); hpm_read(&b);
  hpm_print("ROOF_COMP_VQDOT_I8", &a, &b, 32 * 64, 1);

  roof_compute_vqdot_i4(16);
  hpm_read(&a); roof_compute_vqdot_i4(32); hpm_read(&b);
  hpm_print("ROOF_COMP_VQDOT_I4", &a, &b, 32 * 64, 1);

  /* 2. Decode (B=1 GEMV, M=16, K=64 = 1024 MACs): RVV-Vert vs vqdot m1 vs m4 vs INT4 */
  for (int g=0;g<4;g++) gemv4_rvv_vert_s(W_gm + 4*g*GM_K, X_gm, &Y_gm_rvv[0][4*g], GM_K, GM_K);
  for (int g=0;g<4;g++) gemv4_vqdot_m1(W_gm_m1 + g*(GM_K/4)*16, X_gm, &Y_gm_m1[4*g], GM_K);
  gemv16_vqdot_m4(W_gm_m4, X_gm, Y_gm_vq[0], GM_K);
  for (int r=0;r<GM_M;r++) {
    if (Y_gm_rvv[0][r] != Y_gm_vq[0][r]) _halt(1);
    if (Y_gm_rvv[0][r] != Y_gm_m1[r])    _halt(11);
  }

  uint64_t dec_bytes = GM_M * GM_K + GM_K + GM_M * 4;
  hpm_read(&a);
  for (int g=0;g<4;g++) gemv4_rvv_vert_s(W_gm + 4*g*GM_K, X_gm, &Y_gm_rvv[0][4*g], GM_K, GM_K);
  hpm_read(&b);
  hpm_print("DECODE_GEMV_RVV_VERT", &a, &b, GM_M * GM_K, dec_bytes);

  hpm_read(&a);
  for (int g=0;g<4;g++) gemv4_vqdot_m1(W_gm_m1 + g*(GM_K/4)*16, X_gm, &Y_gm_m1[4*g], GM_K);
  hpm_read(&b);
  hpm_print("DECODE_GEMV_VQDOT_M1", &a, &b, GM_M * GM_K, dec_bytes);

  hpm_read(&a);
  gemv16_vqdot_m4(W_gm_m4, X_gm, Y_gm_vq[0], GM_K);
  hpm_read(&b);
  hpm_print("DECODE_GEMV_VQDOT_M4", &a, &b, GM_M * GM_K, dec_bytes);

  gemv16_vqdot_i4(W4_m2, X4_pk, Y4_out[0], GM_K);
  for (int r=0;r<GM_M;r++) if (Y4_out[0][r] != Y4_ref[r]) _halt(12);
  hpm_read(&a);
  gemv16_vqdot_i4(W4_m2, X4_pk, Y4_out[0], GM_K);
  hpm_read(&b);
  hpm_print("DECODE_GEMV_VQDOT_I4", &a, &b, GM_M * GM_K, (GM_M * GM_K)/2 + GM_K/2 + GM_M * 2);

  /* 3. Prefill (B=4 Batched GEMM, 4x weight reuse): INT8 & INT4 */
  for (int t=0;t<4;t++)
    for (int g=0;g<4;g++)
      gemv4_rvv_vert_s(W_gm + 4*g*GM_K, X_gm + t*GM_K, &Y_gm_rvv[t][4*g], GM_K, GM_K);
  gemm16x4_vqdot_m4(W_gm_m4, X_gm, &Y_gm_vq[0][0], GM_K, GM_K);
  gemm16x4_vqdot_i4(W4_m2, X4_pk, &Y4_out[0][0], GM_K, (GM_K/4)*2);
  for (int t=0;t<4;t++)
    for (int r=0;r<GM_M;r++) {
      if (Y_gm_rvv[t][r] != Y_gm_vq[t][r])        _halt(2);
      if (Y4_out[t][r]   != Y4_ref[t*GM_M + r])   _halt(22);
    }

  uint64_t pre8_bytes = GM_M * GM_K + 4 * GM_K + 4 * GM_M * 4;
  uint64_t pre4_bytes = (GM_M * GM_K)/2 + 4 * (GM_K/2) + 4 * GM_M * 2;
  hpm_read(&a);
  for (int t=0;t<4;t++)
    for (int g=0;g<4;g++)
      gemv4_rvv_vert_s(W_gm + 4*g*GM_K, X_gm + t*GM_K, &Y_gm_rvv[t][4*g], GM_K, GM_K);
  hpm_read(&b);
  hpm_print("PREFILL_B4_RVV_VERT", &a, &b, 4 * GM_M * GM_K, pre8_bytes);

  hpm_read(&a);
  gemm16x4_vqdot_m4(W_gm_m4, X_gm, &Y_gm_vq[0][0], GM_K, GM_K);
  hpm_read(&b);
  hpm_print("PREFILL_B4_VQDOT_M4", &a, &b, 4 * GM_M * GM_K, pre8_bytes);

  hpm_read(&a);
  gemm16x4_vqdot_i4(W4_m2, X4_pk, &Y4_out[0][0], GM_K, (GM_K/4)*2);
  hpm_read(&b);
  hpm_print("PREFILL_B4_VQDOT_I4", &a, &b, 4 * GM_M * GM_K, pre4_bytes);

  /* 4. Full Quantized Transformer Decoder Block (d_model=32, d_ff=64 = 8,192 MACs) */
  transformer_layer(0, y_rvv);
  transformer_layer(1, y_vq);
  for (int i=0;i<DM;i++) if (y_rvv[i] != y_vq[i]) { printf("[FAIL] TF i=%d %d!=%d\n", i, y_rvv[i], y_vq[i]); _halt(3); }

  uint64_t tf_macs  = 4ULL * DM * DM + 2ULL * DF * DM; /* 8,192 MACs */
  uint64_t tf_bytes = tf_macs + 6ULL * DM + 2ULL * DF; /* 8,512 B */
  hpm_read(&a); transformer_layer(0, y_rvv); hpm_read(&b);
  hpm_print("TRANSFORMER_RVV_VERT", &a, &b, tf_macs, tf_bytes);

  hpm_read(&a); transformer_layer(1, y_vq); hpm_read(&b);
  hpm_print("TRANSFORMER_VQDOT_M4", &a, &b, tf_macs, tf_bytes);

  printf("VROOFLINE_HPM ALL PASS (bit-exact vs Strong Vertical RVV & INT4 Ref)\n");
  return 0;
}
