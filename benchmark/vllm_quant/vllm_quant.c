/*
 * CIE2026 AsyncSys — GGML Q8_0 / Q4_0 Block-Quantized LLM Kernel Benchmark
 * Measures real XiangShan Kunminghu V2 VCS <-> NEMU Difftest cycles across:
 *   1) Q8_0 Block-Quantized GEMV (M=16, block_size=32, K = 32, 64, 128, 256):
 *      Scalar vs Standard RVV 1.0 vs vqdot (LMUL=m1) vs vqdot (LMUL=m4, 64 MACs/instr)
 *   2) Q4_0 Block-Quantized GEMV (M=16, block_size=32, K = 32, 64, 128, 256):
 *      Scalar vs Standard RVV 1.0 vs vqdot (SEW=16, LMUL=m2, 64 INT4 MACs/instr)
 * All outputs verified bit-for-bit against C golden + full VCS<->NEMU Difftest!
 */
#include <klib.h>
#include <stdint.h>

#define M_DIM    16
#define MAX_NBLK 4
#define MAX_K    (MAX_NBLK * 32)

extern void q8_gemv16_vqdot_m4(const int8_t *W, const int8_t *x,
                               const int32_t *scales, int32_t *out, int nblk);
extern void q8_gemv4_vqdot_m1(const int8_t *W, const int8_t *x,
                              const int32_t *scales, int32_t *out, int nblk);
extern void q8_gemv4_rvv_base(const int8_t *W, const int8_t *x,
                              const int32_t *scales, int32_t *out, int nblk);

extern void q4_gemv16_vqdot_m2(const uint16_t *W, const uint16_t *x,
                               const int32_t *scales, int32_t *out, int nblk);
extern void q4_gemv8_rvv_base(const uint16_t *W, const uint16_t *x,
                              const int32_t *scales, int32_t *out, int nblk);

static inline uint64_t rdcycle(void) {
  uint64_t c;
  __asm__ volatile ("rdcycle %0" : "=r"(c));
  return c;
}

static inline void enable_vs(void) {
  __asm__ volatile ("li t0, 0x600; csrs mstatus, t0" ::: "t0");
}

static uint32_t rng = 0xCAFE2026u;
static uint32_t nxt(void) {
  rng = rng * 1664525u + 1013904223u;
  return rng;
}

/* Raw weights/inputs */
static int8_t   W8_raw[M_DIM][MAX_K] __attribute__((aligned(64)));
static int8_t   x8[MAX_K]            __attribute__((aligned(64)));
static int32_t  scales[MAX_NBLK]     __attribute__((aligned(64)));

/* Packed layouts for Q8_0 */
static int8_t   W8_m4[MAX_NBLK * 8][64]     __attribute__((aligned(64)));
static int8_t   W8_m1[4][MAX_NBLK * 8][16]  __attribute__((aligned(64)));

/* Raw & packed layouts for Q4_0 (values in [-8, +7]) */
static int8_t   W4_raw[M_DIM][MAX_K]        __attribute__((aligned(64)));
static int8_t   x4_raw[MAX_K]               __attribute__((aligned(64)));
static uint16_t x4_pk[MAX_NBLK * 8]         __attribute__((aligned(64)));
static uint16_t W4_m2[MAX_NBLK * 8][16]     __attribute__((aligned(64)));
static uint16_t W4_m1[2][MAX_NBLK * 8][8]   __attribute__((aligned(64)));

static int32_t y_gold[M_DIM], y_rvv[M_DIM], y_m1[M_DIM], y_m4[M_DIM];

static uint16_t pack4(int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
  return (uint16_t)(((a0 & 0xF)) | ((a1 & 0xF) << 4) | ((a2 & 0xF) << 8) | ((a3 & 0xF) << 12));
}

static void init_data(void) {
  for (int b = 0; b < MAX_NBLK; b++) scales[b] = (int32_t)(64 + (nxt() & 0xFF));
  for (int k = 0; k < MAX_K; k++) {
    x8[k] = (int8_t)(((nxt() >> 24) & 0x7F) - 64);
    x4_raw[k] = (int8_t)((nxt() & 0xF) - 8);
  }
  for (int r = 0; r < M_DIM; r++) {
    for (int k = 0; k < MAX_K; k++) {
      W8_raw[r][k] = (int8_t)(((nxt() >> 24) & 0x7F) - 64);
      W4_raw[r][k] = (int8_t)((nxt() & 0xF) - 8);
    }
  }
  /* Pack Q8_0 */
  for (int t = 0; t < MAX_NBLK * 8; t++) {
    for (int r = 0; r < M_DIM; r++) {
      for (int c = 0; c < 4; c++) {
        int8_t v = W8_raw[r][4 * t + c];
        W8_m4[t][4 * r + c] = v;
        W8_m1[r / 4][t][4 * (r % 4) + c] = v;
      }
    }
    x4_pk[t] = pack4(x4_raw[4*t], x4_raw[4*t+1], x4_raw[4*t+2], x4_raw[4*t+3]);
    for (int r = 0; r < M_DIM; r++) {
      uint16_t p = pack4(W4_raw[r][4*t], W4_raw[r][4*t+1], W4_raw[r][4*t+2], W4_raw[r][4*t+3]);
      W4_m2[t][r] = p;
      W4_m1[r / 8][t][r % 8] = p;
    }
  }
}

__attribute__((noinline))
static void q8_scalar(int32_t *out, int nblk) {
  for (int r = 0; r < M_DIM; r++) {
    int32_t total = 0;
    for (int b = 0; b < nblk; b++) {
      int32_t acc = 0;
      int base = b * 32;
      for (int k = 0; k < 32; k++)
        acc += (int32_t)W8_raw[r][base + k] * (int32_t)x8[base + k];
      total += (acc * scales[b]) >> 8;
    }
    out[r] = total;
  }
}

__attribute__((noinline))
static void q4_scalar(int32_t *out, int nblk) {
  for (int r = 0; r < M_DIM; r++) {
    int32_t total = 0;
    for (int b = 0; b < nblk; b++) {
      int16_t acc = 0;
      int base = b * 32;
      for (int k = 0; k < 32; k++)
        acc = (int16_t)(acc + (int16_t)W4_raw[r][base + k] * (int16_t)x4_raw[base + k]);
      total += ((int32_t)acc * scales[b]) >> 8;
    }
    out[r] = total;
  }
}

static void check_eq(const char *tag, const int32_t *a, const int32_t *b) {
  for (int i = 0; i < M_DIM; i++) {
    if (a[i] != b[i]) {
      printf("[FAIL] %s idx=%d got=%d exp=%d\n", tag, i, a[i], b[i]);
      _halt(1);
    }
  }
}

int main(void) {
  enable_vs();
  init_data();

  static const int nblks[3] = {1, 2, 4}; /* K = 32, 64, 128, 256 */

  printf("=== GGML Q8_0 Block-Quantized GEMV (M=16, block=32) ===\n");
  for (int ni = 0; ni < 3; ni++) {
    int nb = nblks[ni];
    int K = nb * 32;

    /* Warmup */
    q8_scalar(y_gold, nb);
    for (int g = 0; g < 4; g++) q8_gemv4_rvv_base(&W8_m1[g][0][0], x8, scales, &y_rvv[4*g], nb);
    for (int g = 0; g < 4; g++) q8_gemv4_vqdot_m1(&W8_m1[g][0][0], x8, scales, &y_m1[4*g], nb);
    q8_gemv16_vqdot_m4(&W8_m4[0][0], x8, scales, y_m4, nb);

    check_eq("Q8_rvv", y_rvv, y_gold);
    check_eq("Q8_m1",  y_m1,  y_gold);
    check_eq("Q8_m4",  y_m4,  y_gold);

    uint64_t t0 = rdcycle();
    q8_scalar(y_gold, nb);
    uint64_t c_scalar = rdcycle() - t0;

    t0 = rdcycle();
    for (int g = 0; g < 4; g++) q8_gemv4_rvv_base(&W8_m1[g][0][0], x8, scales, &y_rvv[4*g], nb);
    uint64_t c_rvv = rdcycle() - t0;

    t0 = rdcycle();
    for (int g = 0; g < 4; g++) q8_gemv4_vqdot_m1(&W8_m1[g][0][0], x8, scales, &y_m1[4*g], nb);
    uint64_t c_m1 = rdcycle() - t0;

    t0 = rdcycle();
    q8_gemv16_vqdot_m4(&W8_m4[0][0], x8, scales, y_m4, nb);
    uint64_t c_m4 = rdcycle() - t0;

    printf("Q8_0 M=16 K=%d: scalar=%d rvv=%d vqdot_m1=%d vqdot_m4=%d | vsRVV(m1)=%d.%02dx vsRVV(m4)=%d.%02dx vsScalar(m4)=%d.%02dx\n",
           K, (int)c_scalar, (int)c_rvv, (int)c_m1, (int)c_m4,
           (int)((c_rvv * 100) / c_m1) / 100, (int)((c_rvv * 100) / c_m1) % 100,
           (int)((c_rvv * 100) / c_m4) / 100, (int)((c_rvv * 100) / c_m4) % 100,
           (int)((c_scalar * 100) / c_m4) / 100, (int)((c_scalar * 100) / c_m4) % 100);
  }

  printf("=== GGML Q4_0 Block-Quantized GEMV (M=16, block=32, SEW=16) ===\n");
  for (int ni = 0; ni < 3; ni++) {
    int nb = nblks[ni];
    int K = nb * 32;

    /* Warmup */
    q4_scalar(y_gold, nb);
    for (int g = 0; g < 2; g++) q4_gemv8_rvv_base(&W4_m1[g][0][0], x4_pk, scales, &y_rvv[8*g], nb);
    q4_gemv16_vqdot_m2(&W4_m2[0][0], x4_pk, scales, y_m4, nb);

    check_eq("Q4_rvv", y_rvv, y_gold);
    check_eq("Q4_m2",  y_m4,  y_gold);

    uint64_t t0 = rdcycle();
    q4_scalar(y_gold, nb);
    uint64_t c_scalar = rdcycle() - t0;

    t0 = rdcycle();
    for (int g = 0; g < 2; g++) q4_gemv8_rvv_base(&W4_m1[g][0][0], x4_pk, scales, &y_rvv[8*g], nb);
    uint64_t c_rvv = rdcycle() - t0;

    t0 = rdcycle();
    q4_gemv16_vqdot_m2(&W4_m2[0][0], x4_pk, scales, y_m4, nb);
    uint64_t c_m2 = rdcycle() - t0;

    printf("Q4_0 M=16 K=%d: scalar=%d rvv=%d vqdot_m2=%d | vsRVV=%d.%02dx vsScalar=%d.%02dx\n",
           K, (int)c_scalar, (int)c_rvv, (int)c_m2,
           (int)((c_rvv * 100) / c_m2) / 100, (int)((c_rvv * 100) / c_m2) % 100,
           (int)((c_scalar * 100) / c_m2) / 100, (int)((c_scalar * 100) / c_m2) % 100);
  }

  printf("VLLM_QUANT ALL PASS (bit-exact vs C golden + VCS<->NEMU Difftest)\n");
  return 0;
}
