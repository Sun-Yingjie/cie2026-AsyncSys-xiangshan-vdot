#include <klib.h>
#include <stdint.h>
#include "vcache_data.h"

extern void roof_l1d_stream(const void *buf, int nbytes);
extern void gemv16_vqdot_m4(const int8_t *W_m4, const int8_t *x, int32_t *out, int K);
extern void gemv16_vqdot_i4(const uint16_t *W4, const uint16_t *x4, int16_t *out, int K);

static inline void enable_vs(void) {
  __asm__ volatile ("li t0, 0x600; csrs mstatus, t0" ::: "t0");
}

typedef struct {
  uint64_t cyc, inst, fe_stall, be_stall, ld_stall, vf_enq, vf_full, l1d_ld, l1d_miss;
} hpm_t;

#ifdef ENABLE_HPM
#define CSRW(csr, val) __asm__ volatile ("csrw " #csr ", %0" :: "r"((uint64_t)(val)))
#define CSRR(csr, dst) __asm__ volatile ("csrr %0, " #csr : "=r"(dst))
static void hpm_init(void) {
  CSRW(0x32b, (2ULL<<62) | 5ULL);    /* fe_stall */
  CSRW(0x32c, (2ULL<<62) | 6ULL);    /* be_stall */
  CSRW(0x32f, (3ULL<<62) | 14ULL);   /* memstall_any_load */
  CSRW(0x330, (2ULL<<62) | 82ULL);   /* vf_iq_enq */
  CSRW(0x331, (2ULL<<62) | 83ULL);   /* vf_iq_not_full (enq.head.ready) */
  CSRW(0x332, (3ULL<<62) | 6ULL);    /* l1d_ld_p0 */
  CSRW(0x333, (3ULL<<62) | 15ULL);   /* l1d_ld_p1 */
  CSRW(0x334, (3ULL<<62) | 24ULL);   /* l1d_ld_p2 */
  CSRW(0x335, (3ULL<<62) | 8ULL);    /* l1d_miss_p0 */
  CSRW(0x336, (3ULL<<62) | 17ULL);   /* l1d_miss_p1 */
  CSRW(0x337, (3ULL<<62) | 26ULL);   /* l1d_miss_p2 */
}
static inline void hpm_read(hpm_t *h) {
  uint64_t l0, l1, l2, m0, m1, m2;
  CSRR(0xb00, h->cyc); CSRR(0xb02, h->inst);
  CSRR(0xb0b, h->fe_stall); CSRR(0xb0c, h->be_stall);
  CSRR(0xb0f, h->ld_stall); CSRR(0xb10, h->vf_enq); CSRR(0xb11, h->vf_full);
  CSRR(0xb12, l0); CSRR(0xb13, l1); CSRR(0xb14, l2);
  CSRR(0xb15, m0); CSRR(0xb16, m1); CSRR(0xb17, m2);
  h->l1d_ld = l0 + l1 + l2;
  h->l1d_miss = m0 + m1 + m2;
}
#else
static void hpm_init(void) {}
static inline void hpm_read(hpm_t *h) {
  h->cyc = 0; __asm__ volatile ("csrr %0, mcycle" : "=r"(h->cyc));
  h->inst = h->fe_stall = h->be_stall = h->ld_stall = h->vf_enq = h->vf_full = h->l1d_ld = h->l1d_miss = 0;
}
#endif

static void hpm_print(const char *tag, const hpm_t *a, const hpm_t *b, uint64_t macs, uint64_t bytes) {
  uint64_t dc = b->cyc - a->cyc; if (!dc) dc = 1;
  uint64_t di = b->inst - a->inst;
  uint64_t dfe = b->fe_stall - a->fe_stall;
  uint64_t dbe = b->be_stall - a->be_stall;
  uint64_t dld = b->ld_stall - a->ld_stall;
  uint64_t dvq = b->vf_enq - a->vf_enq;
  uint64_t dvf = b->vf_full - a->vf_full;
  uint64_t dl1 = b->l1d_ld - a->l1d_ld;
  uint64_t dms = b->l1d_miss - a->l1d_miss;
  uint64_t oi100 = bytes ? (macs * 100ULL) / bytes : 0;
  uint64_t tp100 = (macs * 100ULL) / dc;
  uint64_t bw100 = (bytes * 100ULL) / dc;
  printf("CACHE,%s,cyc=%lu,inst=%lu,mac=%lu,B=%lu,OI=%lu.%02lu,MAC_c=%lu.%02lu,BW_c=%lu.%02lu,fe=%lu,be=%lu,ldst=%lu,vfq=%lu,vff=%lu,l1ld=%lu,l1ms=%lu\n",
         tag, dc, di, macs, bytes, oi100/100, oi100%100, tp100/100, tp100%100, bw100/100, bw100%100,
         dfe, dbe, dld, dvq, dvf, dl1, dms);
}

static void run_gemv8(const int8_t *W_m4, const int8_t *X, int32_t *Y, int M, int K) {
  for (int b = 0; b < M / 16; b++) {
    gemv16_vqdot_m4(W_m4 + b * 16 * K, X, Y + b * 16, K);
  }
}

static void run_gemv4(const uint16_t *W4_m2, const uint16_t *X4, int16_t *Y, int M, int K) {
  int blk_u16 = (K / 4) * 16;
  for (int b = 0; b < M / 16; b++) {
    gemv16_vqdot_i4(W4_m2 + b * blk_u16, X4, Y + b * 16, K);
  }
}

int main(void) {
  enable_vs();
  hpm_init();
  hpm_t a, b;
  static int32_t Y8[64] __attribute__((aligned(64)));
  static int16_t Y4[64] __attribute__((aligned(64)));

  /* 1. Multi-Level Bandwidth Roofs: L1D (8KB < 32KB) vs L2 (48KB > 32KB L1D, < 128KB L2) */
  roof_l1d_stream(l2_buf, 8192);
  hpm_read(&a); roof_l1d_stream(l2_buf, 8192); hpm_read(&b);
  hpm_print("ROOF_L1D_8KB", &a, &b, 0, 8192);

  roof_l1d_stream(l2_buf, 49152);
  hpm_read(&a); roof_l1d_stream(l2_buf, 49152); hpm_read(&b);
  hpm_print("ROOF_L2_48KB", &a, &b, 0, 49152);

  /* 2. Control (In-L1D, M=64, K=256): INT8=16KB (<32KB), INT4=8KB (<32KB) */
  run_gemv8(W8_sm, X8_sm, Y8, 64, 256);
  for (int i = 0; i < 64; i++) if (Y8[i] != Y8_ref_sm[i]) { printf("[FAIL] sm8 i=%d %d!=%d\n", i, Y8[i], Y8_ref_sm[i]); _halt(1); }
  hpm_read(&a); run_gemv8(W8_sm, X8_sm, Y8, 64, 256); hpm_read(&b);
  hpm_print("IN_L1D_I8_16KB", &a, &b, 64ULL*256, 64ULL*256 + 256 + 256);

  run_gemv4(W4_sm, X4_sm, Y4, 64, 256);
  for (int i = 0; i < 64; i++) if (Y4[i] != Y4_ref_sm[i]) { printf("[FAIL] sm4 i=%d %d!=%d\n", i, Y4[i], Y4_ref_sm[i]); _halt(2); }
  hpm_read(&a); run_gemv4(W4_sm, X4_sm, Y4, 64, 256); hpm_read(&b);
  hpm_print("IN_L1D_I4_8KB", &a, &b, 64ULL*256, 64ULL*128 + 128 + 128);

  /* 3. Cache-Capacity Cliff (M=64, K=768): INT8=48KB (SPILLS 32KB L1D -> L2!) vs INT4=24KB (FITS IN 32KB L1D!) */
  run_gemv8(W8_lg, X8_lg, Y8, 64, 768);
  for (int i = 0; i < 64; i++) if (Y8[i] != Y8_ref_lg[i]) { printf("[FAIL] lg8 i=%d %d!=%d\n", i, Y8[i], Y8_ref_lg[i]); _halt(3); }
  hpm_read(&a); run_gemv8(W8_lg, X8_lg, Y8, 64, 768); hpm_read(&b);
  hpm_print("SPILL_L2_I8_48KB", &a, &b, 64ULL*768, 64ULL*768 + 768 + 256);

  run_gemv4(W4_lg, X4_lg, Y4, 64, 768);
  for (int i = 0; i < 64; i++) if (Y4[i] != Y4_ref_lg[i]) { printf("[FAIL] lg4 i=%d %d!=%d\n", i, Y4[i], Y4_ref_lg[i]); _halt(4); }
  hpm_read(&a); run_gemv4(W4_lg, X4_lg, Y4, 64, 768); hpm_read(&b);
  hpm_print("FIT_L1D_I4_24KB", &a, &b, 64ULL*768, 64ULL*384 + 384 + 128);

  printf("VCACHE_ROOFLINE ALL PASS (bit-exact across 32KB L1D capacity boundary)\n");
  return 0;
}
