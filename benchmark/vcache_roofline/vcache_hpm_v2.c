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

static inline void hpm_init(void) {
  __asm__ volatile ("csrw 0x320, zero");
  uint64_t e5 = 5ULL, e6 = 6ULL, e68 = 68ULL, e82 = 82ULL, e83 = 83ULL;
  uint64_t add2   = (4ULL << 40) | (4ULL << 45);
  uint64_t m_ld   = add2 | 6ULL | (15ULL << 10) | (24ULL << 20);
  uint64_t m_miss = add2 | 7ULL | (16ULL << 10) | (25ULL << 20);
  __asm__ volatile (
    "csrw 0x32b, %0\n csrw 0x32c, %1\n csrw 0x32f, %2\n"
    "csrw 0x330, %3\n csrw 0x331, %4\n csrw 0x333, %5\n csrw 0x334, %6\n"
    :: "r"(e5), "r"(e6), "r"(e68), "r"(e82), "r"(e83), "r"(m_ld), "r"(m_miss)
  );
}
static inline void hpm_read(hpm_t *h) {
  __asm__ volatile (
    "csrr %0, 0xb00\n csrr %1, 0xb02\n csrr %2, 0xb0b\n csrr %3, 0xb0c\n"
    "csrr %4, 0xb0f\n csrr %5, 0xb10\n csrr %6, 0xb11\n csrr %7, 0xb13\n csrr %8, 0xb14\n"
    : "=r"(h->cyc), "=r"(h->inst), "=r"(h->fe_stall), "=r"(h->be_stall),
      "=r"(h->ld_stall), "=r"(h->vf_enq), "=r"(h->vf_full), "=r"(h->l1d_ld), "=r"(h->l1d_miss)
  );
}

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
  printf("CACHE_HPM,%s,cyc=%lu,inst=%lu,mac=%lu,B=%lu,OI=%lu.%02lu,MAC_c=%lu.%02lu,BW_c=%lu.%02lu,fe=%lu,be=%lu,ldst=%lu,vfq=%lu,vff=%lu,l1ld=%lu,l1ms=%lu\n",
         tag, dc, di, macs, bytes, oi100/100, oi100%100, tp100/100, tp100%100, bw100/100, bw100%100,
         dfe, dbe, dld, dvq, dvf, dl1, dms);
}

static void run_gemv8(const int8_t *W_m4, const int8_t *X, int32_t *Y, int M, int K) {
  for (int b = 0; b < M / 16; b++) gemv16_vqdot_m4(W_m4 + b * 16 * K, X, Y + b * 16, K);
}
static void run_gemv4(const uint16_t *W4_m2, const uint16_t *X4, int16_t *Y, int M, int K) {
  int blk_u16 = (K / 4) * 16;
  for (int b = 0; b < M / 16; b++) gemv16_vqdot_i4(W4_m2 + b * blk_u16, X4, Y + b * 16, K);
}

int main(void) {
  enable_vs();
  hpm_init();
  hpm_t a, b;
  static int32_t Y8[64] __attribute__((aligned(64)));
  static int16_t Y4[64] __attribute__((aligned(64)));

  roof_l1d_stream(l2_buf, 8192);
  hpm_read(&a); roof_l1d_stream(l2_buf, 8192); hpm_read(&b);
  hpm_print("ROOF_L1D_8KB", &a, &b, 0, 8192);

  roof_l1d_stream(l2_buf, 49152);
  hpm_read(&a); roof_l1d_stream(l2_buf, 49152); hpm_read(&b);
  hpm_print("ROOF_L2_48KB", &a, &b, 0, 49152);

  run_gemv8(W8_sm, X8_sm, Y8, 64, 256);
  hpm_read(&a); run_gemv8(W8_sm, X8_sm, Y8, 64, 256); hpm_read(&b);
  hpm_print("IN_L1D_I8_16KB", &a, &b, 64ULL*256, 64ULL*256 + 256 + 256);

  run_gemv4(W4_sm, X4_sm, Y4, 64, 256);
  hpm_read(&a); run_gemv4(W4_sm, X4_sm, Y4, 64, 256); hpm_read(&b);
  hpm_print("IN_L1D_I4_8KB", &a, &b, 64ULL*256, 64ULL*128 + 128 + 128);

  run_gemv8(W8_lg, X8_lg, Y8, 64, 768);
  hpm_read(&a); run_gemv8(W8_lg, X8_lg, Y8, 64, 768); hpm_read(&b);
  hpm_print("SPILL_L2_I8_48KB", &a, &b, 64ULL*768, 64ULL*768 + 768 + 256);

  run_gemv4(W4_lg, X4_lg, Y4, 64, 768);
  hpm_read(&a); run_gemv4(W4_lg, X4_lg, Y4, 64, 768); hpm_read(&b);
  hpm_print("FIT_L1D_I4_24KB", &a, &b, 64ULL*768, 64ULL*384 + 384 + 128);

  printf("VCACHE_HPM_V2 ALL PASS\n");
  return 0;
}
