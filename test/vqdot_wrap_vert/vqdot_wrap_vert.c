/*
 * CIE2026 AsyncSys — Part A: True Accumulator Wrapping (2^32 / 2^16 / 2^64) &
 *                             INT16 >32-bit Intermediate Sum Overflow Verification
 *                     Part B: Fair Head-to-Head vs Strongest Production RVV 1.0
 *                             Vertical-Accumulation Baseline (llama.cpp style, ZERO vslide/vrgather)
 */
#include <klib.h>
#include <stdint.h>

extern void run_wrap_i8(const void *a, const void *b, const void *oldv, void *out);
extern void run_wrap_i4(const void *a, const void *b, const void *oldv, void *out);
extern void run_wrap_i16(const void *a, const void *b, const void *oldv, void *out);
extern void run_wrap_i16u(const void *a, const void *b, const void *oldv, void *out);

extern int32_t dot_rvv_vertical(const int8_t *w, const int8_t *x, int K);
extern int32_t dot_vqdot_m1(const int8_t *w, const int8_t *x, int K);
extern void gemv4_rvv_vertical(const int8_t *W, const int8_t *x, int32_t *out, int K);
extern void gemv16_vqdot_m4(const int8_t *W_m4, const int8_t *x, int32_t *out, int K);

static inline uint64_t rdcycle(void) {
  uint64_t c; __asm__ volatile ("rdcycle %0" : "=r"(c)); return c;
}
static inline void enable_vs(void) {
  __asm__ volatile ("li t0, 0x600; csrs mstatus, t0" ::: "t0");
}

/* Part A: True Wrapping & >32b Intermediate Sum Tests */
static void test_true_wrapping(void) {
  /* 1) INT8 -> INT32 wrapping across 0x7FFFFFFF and 0xFFFFFFFF */
  static const uint32_t a8[4] __attribute__((aligned(16))) = {
    0x80808080u, /* 4 x (-128) */
    0x7F7F7F7Fu, /* 4 x (+127) */
    0x80808080u, /* 4 x (-128) */
    0x7F807F80u  /* -128, +127, -128, +127 */
  };
  static const uint32_t b8[4] __attribute__((aligned(16))) = {
    0x80808080u, /* dot = +65536 */
    0x80808080u, /* dot = -65024 */
    0x80808080u, /* dot = +65536 */
    0x807F807Fu  /* dot = 4*(-128*127) = -65024 */
  };
  static const uint32_t o8[4] __attribute__((aligned(16))) = {
    0x7FFFFFF0u, /* +65536 wraps past INT32_MAX -> 0x8000FFF0 */
    0x80000010u, /* -65024 wraps below INT32_MIN -> 0x7FFF0210 */
    0xFFFFFF00u, /* +65536 wraps past UINT32_MAX -> 0x0000FF00 */
    0x00000005u  /* -65024 wraps below 0 -> 0xFFFF0205 */
  };
  static uint32_t r8[4] __attribute__((aligned(16)));
  static const uint32_t e8[4] = {0x8000FFF0u, 0x7FFF0210u, 0x0000FF00u, 0xFFFF0205u};
  run_wrap_i8(a8, b8, o8, r8);
  for (int i = 0; i < 4; i++) {
    if (r8[i] != e8[i]) { printf("[FAIL] wrap_i8[%d] got=0x%x exp=0x%x\n", i, r8[i], e8[i]); _halt(1); }
  }

  /* 2) INT4 -> INT16 wrapping across 0x7FFF and 0xFFFF */
  static const uint16_t a4[8] __attribute__((aligned(16))) = {
    0x8888, 0x7777, 0x8888, 0x7777, 0x8888, 0x8888, 0x7777, 0x8888
  };
  static const uint16_t b4[8] __attribute__((aligned(16))) = {
    0x8888, /* +256 */ 0x8888, /* -224 */ 0x8888, 0x8888,
    0x8888, 0x7777, /* -224 */ 0x7777, /* +196 */ 0x8888
  };
  static const uint16_t o4[8] __attribute__((aligned(16))) = {
    0x7FF0, 0x8010, 0xFFF0, 0x0010, 0x7FFF, 0x8000, 0xFFFF, 0x0000
  };
  static uint16_t r4[8] __attribute__((aligned(16)));
  static const uint16_t e4[8] = {
    (uint16_t)(0x7FF0 + 256), (uint16_t)(0x8010 - 224),
    (uint16_t)(0xFFF0 + 256), (uint16_t)(0x0010 - 224),
    (uint16_t)(0x7FFF + 256), (uint16_t)(0x8000 - 224),
    (uint16_t)(0xFFFF + 196), (uint16_t)(0x0000 + 256)
  };
  run_wrap_i4(a4, b4, o4, r4);
  for (int i = 0; i < 8; i++) {
    if (r4[i] != e4[i]) { printf("[FAIL] wrap_i4[%d] got=0x%x exp=0x%x\n", i, r4[i], e4[i]); _halt(1); }
  }

  /* 3) INT16 -> INT64:
   *    Lane 0: 4 x (-32768) x (-32768) = +4,294,967,296 (0x1_0000_0000) > 2^32!
   *            If intermediate sum were 32-bit, this would wrongly wrap to 0!
   *    Lane 1: 64-bit accumulator wrapping past 0x7FFF_FFFF_FFFF_FFFF!
   */
  static const uint64_t a16[2] __attribute__((aligned(16))) = {
    0x8000800080008000ULL, /* 4 x (-32768) */
    0x8000800080008000ULL
  };
  static const uint64_t b16[2] __attribute__((aligned(16))) = {
    0x8000800080008000ULL, /* dot = +0x1_0000_0000 (EXCEEDS 32-bit!) */
    0x8000800080008000ULL
  };
  static const uint64_t o16[2] __attribute__((aligned(16))) = {
    0x0000000000000000ULL,
    0x7FFFFFFFFFFFFFF0ULL  /* +0x1_0000_0000 wraps past INT64_MAX! */
  };
  static uint64_t r16[2] __attribute__((aligned(16)));
  run_wrap_i16(a16, b16, o16, r16);
  if (r16[0] != 0x0000000100000000ULL || r16[1] != 0x80000000FFFFFFF0ULL) {
    printf("[FAIL] wrap_i16 got=(0x%lx, 0x%lx)\n", (unsigned long)r16[0], (unsigned long)r16[1]);
    _halt(1);
  }

  /* 4) INT16 Unsigned max: 4 x 65535 x 65535 = 17,179,344,900 = 0x3_FFF8_0004 > 2^34! */
  static const uint64_t au16[2] __attribute__((aligned(16))) = {~0ULL, ~0ULL};
  static const uint64_t ou16[2] __attribute__((aligned(16))) = {0ULL, 0xFFFFFFFFFFFFFF00ULL};
  run_wrap_i16u(au16, au16, ou16, r16);
  uint64_t dot_u16 = 4ULL * 65535ULL * 65535ULL; /* 0x3FFF80004 */
  if (r16[0] != dot_u16 || r16[1] != (uint64_t)(0xFFFFFFFFFFFFFF00ULL + dot_u16)) {
    printf("[FAIL] wrap_i16u got=(0x%lx, 0x%lx)\n", (unsigned long)r16[0], (unsigned long)r16[1]);
    _halt(1);
  }
  printf("[PASS] True Wrapping (INT8/2^32, INT4/2^16, INT16/2^64) & INT16 >32-bit Intermediate Sum (0x1_0000_0000 & 0x3_FFF8_0004)\n");
}

/* Part B: Fair Comparison vs Strongest Vertical-Accumulation RVV 1.0 Baseline */
#define M_DIM 16
#define MAX_K 256
static int8_t  W_row[M_DIM][MAX_K]  __attribute__((aligned(64)));
static int8_t  W_m4[MAX_K / 4][64]  __attribute__((aligned(64)));
static int8_t  x_vec[MAX_K]         __attribute__((aligned(64)));
static int32_t y_vert[M_DIM], y_vqdot[M_DIM];

static uint32_t rng = 0x12345678u;
static uint32_t nxt(void) { rng = rng * 1664525u + 1013904223u; return rng; }

static void init_mat(void) {
  for (int k = 0; k < MAX_K; k++) x_vec[k] = (int8_t)(((nxt() >> 24) & 0x7F) - 64);
  for (int r = 0; r < M_DIM; r++)
    for (int k = 0; k < MAX_K; k++)
      W_row[r][k] = (int8_t)(((nxt() >> 24) & 0x7F) - 64);
  for (int t = 0; t < MAX_K / 4; t++)
    for (int r = 0; r < M_DIM; r++)
      for (int c = 0; c < 4; c++)
        W_m4[t][4 * r + c] = W_row[r][4 * t + c];
}

int main(void) {
  enable_vs();
  test_true_wrapping();
  init_mat();

  static const int Ks[4] = {32, 64, 128, 256};
  printf("=== Fair Comparison vs Strongest Vertical-Accumulation RVV 1.0 (llama.cpp style, ZERO vslide/vrgather) ===\n");
  for (int i = 0; i < 4; i++) {
    int K = Ks[i];
    /* 1. Single-vector dot product (M=1, K) */
    int32_t d1 = dot_rvv_vertical(W_row[0], x_vec, K);
    int32_t d2 = dot_vqdot_m1(W_row[0], x_vec, K);
    if (d1 != d2) { printf("[FAIL] dot1 K=%d %d != %d\n", K, d1, d2); _halt(1); }

    uint64_t t0 = rdcycle();
    d1 = dot_rvv_vertical(W_row[0], x_vec, K);
    uint64_t c_dot_vert = rdcycle() - t0;

    t0 = rdcycle();
    d2 = dot_vqdot_m1(W_row[0], x_vec, K);
    uint64_t c_dot_vq = rdcycle() - t0;

    /* 2. GEMV M=16 x K (4-row unrolled vertical RVV vs LMUL=m4 vqdot) */
    for (int g = 0; g < 4; g++) gemv4_rvv_vertical(&W_row[4*g][0], x_vec, &y_vert[4*g], K);
    gemv16_vqdot_m4(&W_m4[0][0], x_vec, y_vqdot, K);
    for (int r = 0; r < M_DIM; r++) {
      if (y_vert[r] != y_vqdot[r]) { printf("[FAIL] gemv K=%d r=%d %d != %d\n", K, r, y_vert[r], y_vqdot[r]); _halt(1); }
    }

    t0 = rdcycle();
    for (int g = 0; g < 4; g++) gemv4_rvv_vertical(&W_row[4*g][0], x_vec, &y_vert[4*g], K);
    uint64_t c_gemv_vert = rdcycle() - t0;

    t0 = rdcycle();
    gemv16_vqdot_m4(&W_m4[0][0], x_vec, y_vqdot, K);
    uint64_t c_gemv_vq = rdcycle() - t0;

    printf("K=%d | 1D-Dot: RVV_vert=%d vqdot=%d (%d.%02dx) | GEMV(16x%d): RVV_vert=%d vqdot_m4=%d (%d.%02dx)\n",
           K, (int)c_dot_vert, (int)c_dot_vq,
           (int)((c_dot_vert * 100) / c_dot_vq) / 100, (int)((c_dot_vert * 100) / c_dot_vq) % 100,
           K, (int)c_gemv_vert, (int)c_gemv_vq,
           (int)((c_gemv_vert * 100) / c_gemv_vq) / 100, (int)((c_gemv_vert * 100) / c_gemv_vq) % 100);
  }
  printf("VQDOT_WRAP_VERT ALL PASS\n");
  return 0;
}
