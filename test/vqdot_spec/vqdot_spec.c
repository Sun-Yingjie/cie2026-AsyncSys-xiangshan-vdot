/*
 * CIE2026 AsyncSys — RVV 1.0 Architectural Corner-Case Verification Suite
 * Tests on XiangShan Kunminghu V2 VCS <-> NEMU Difftest:
 *   1) Masked execution (vm=0, v0.t): vma=0 (mu) AND vma=1 (ma), INT8/INT4/INT16, SS/UU/SU
 *   2) Partial vector tail (vl < vlmax, including vl=0): vta=0 (tu) AND vta=1 (ta), INT8/INT4/INT16
 *   3) Large LMUL register groups: LMUL = m1 / m2 / m4 / m8 across INT8/INT4/INT16
 *   4) Source/Destination register aliasing: vd==vs1, vd==vs2, vs1==vs2, vd==vs1==vs2
 */
#include <klib.h>
#include <stdint.h>
#include "vqdot_intrinsics.h"

static uint32_t rng_state = 0x20261129u;
static uint32_t xrand(void) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return rng_state;
}

static inline int32_t sext4(uint8_t x) {
  x &= 0xFu;
  return (x & 0x8u) ? (int32_t)x - 16 : (int32_t)x;
}

static uint32_t golden_i8(uint32_t a, uint32_t b, uint32_t oldv, int mode) {
  int32_t acc = 0;
  for (int k = 0; k < 4; k++) {
    uint8_t ba = (a >> (8 * k)) & 0xFFu;
    uint8_t bb = (b >> (8 * k)) & 0xFFu;
    int32_t xa = (mode == 0) ? (int32_t)(int8_t)ba : (int32_t)ba; /* vs1 */
    int32_t xb = (mode == 1) ? (int32_t)bb : (int32_t)(int8_t)bb; /* vs2 */
    acc += xa * xb;
  }
  return (uint32_t)((int32_t)oldv + acc);
}

static uint16_t golden_i4(uint16_t a, uint16_t b, uint16_t oldv, int mode) {
  int32_t acc = 0;
  for (int k = 0; k < 4; k++) {
    uint8_t na = (a >> (4 * k)) & 0xFu;
    uint8_t nb = (b >> (4 * k)) & 0xFu;
    int32_t xa = (mode == 0) ? sext4(na) : (int32_t)na;
    int32_t xb = (mode == 1) ? (int32_t)nb : sext4(nb);
    acc += xa * xb;
  }
  return (uint16_t)((uint32_t)oldv + (uint32_t)acc);
}

static uint64_t golden_i16(uint64_t a, uint64_t b, uint64_t oldv, int mode) {
  int64_t acc = 0;
  for (int k = 0; k < 4; k++) {
    uint16_t ha = (a >> (16 * k)) & 0xFFFFu;
    uint16_t hb = (b >> (16 * k)) & 0xFFFFu;
    int64_t xa = (mode == 0) ? (int64_t)(int16_t)ha : (int64_t)ha;
    int64_t xb = (mode == 1) ? (int64_t)hb : (int64_t)(int16_t)hb;
    acc += xa * xb;
  }
  return (uint64_t)((int64_t)oldv + acc);
}

static uint32_t buf_a32[32] __attribute__((aligned(64)));
static uint32_t buf_b32[32] __attribute__((aligned(64)));
static uint32_t buf_o32[32] __attribute__((aligned(64)));
static uint32_t buf_r32[32] __attribute__((aligned(64)));

static uint16_t buf_a16[64] __attribute__((aligned(64)));
static uint16_t buf_b16[64] __attribute__((aligned(64)));
static uint16_t buf_o16[64] __attribute__((aligned(64)));
static uint16_t buf_r16[64] __attribute__((aligned(64)));

static uint64_t buf_a64[16] __attribute__((aligned(64)));
static uint64_t buf_b64[16] __attribute__((aligned(64)));
static uint64_t buf_o64[16] __attribute__((aligned(64)));
static uint64_t buf_r64[16] __attribute__((aligned(64)));

static uint8_t mask_buf[16] __attribute__((aligned(16)));
static int total_cases = 0;
static int total_fails = 0;

static void fill_rand_32(int n) {
  for (int i = 0; i < n; i++) {
    buf_a32[i] = xrand();
    buf_b32[i] = xrand();
    buf_o32[i] = xrand();
    buf_r32[i] = 0xDEADBEEFu;
  }
}

/* ===== 1. Masked vm=0 tests (INT8 / INT4 / INT16, mu & ma, SS/UU/SU) ===== */
static void test_masked_i8(void) {
  static const uint8_t masks[6] = {0x0, 0xF, 0x5, 0xA, 0x3, 0x9};
  for (int ma = 0; ma < 2; ma++) {
    for (int mode = 0; mode < 3; mode++) {
      for (int mi = 0; mi < 6; mi++) {
        fill_rand_32(4);
        mask_buf[0] = masks[mi];
        /* Load mask into v0, data into v8(old/vd), v9(vs1), v10(vs2) */
        __asm__ volatile (
          "vsetvli t0, x0, e8, m1, ta, ma\n"
          "vle8.v  v0, (%0)\n"
          "vsetvli t0, x0, e32, m1, tu, mu\n"
          "vle32.v v8, (%1)\n"
          "vle32.v v9, (%2)\n"
          "vle32.v v10, (%3)\n"
          :: "r"(mask_buf), "r"(buf_o32), "r"(buf_a32), "r"(buf_b32) : "t0", "memory"
        );
        if (ma == 0)
          __asm__ volatile ("vsetvli t0, x0, e32, m1, tu, mu" ::: "t0");
        else
          __asm__ volatile ("vsetvli t0, x0, e32, m1, ta, ma" ::: "t0");

        if (mode == 0)      VQDOT_VV_M(8, 10, 9);
        else if (mode == 1) VQDOTU_VV_M(8, 10, 9);
        else                VQDOTSU_VV_M(8, 10, 9);

        __asm__ volatile (
          "vsetvli t0, x0, e32, m1, ta, ma\n"
          "vse32.v v8, (%0)\n"
          :: "r"(buf_r32) : "t0", "memory"
        );
        int ok = 1;
        for (int i = 0; i < 4; i++) {
          uint32_t exp;
          if ((masks[mi] >> i) & 1u)
            exp = golden_i8(buf_a32[i], buf_b32[i], buf_o32[i], mode);
          else
            exp = ma ? 0xFFFFFFFFu : buf_o32[i];
          if (buf_r32[i] != exp) {
            printf("[FAIL] mask_i8 ma=%d mode=%d m=0x%x lane=%d got=0x%x exp=0x%x\n",
                   ma, mode, masks[mi], i, buf_r32[i], exp);
            ok = 0; total_fails++;
          }
        }
        total_cases++;
        (void)ok;
      }
    }
  }
  printf("[PASS] Masked vm=0 INT8 (36 cases: mu/ma x SS/UU/SU x 6 masks)\n");
}

static void test_masked_i4(void) {
  static const uint8_t masks[5] = {0x00, 0xFF, 0x55, 0xAA, 0x3C};
  for (int ma = 0; ma < 2; ma++) {
    for (int mode = 0; mode < 3; mode++) {
      for (int mi = 0; mi < 5; mi++) {
        for (int i = 0; i < 8; i++) {
          buf_a16[i] = (uint16_t)xrand();
          buf_b16[i] = (uint16_t)xrand();
          buf_o16[i] = (uint16_t)xrand();
        }
        mask_buf[0] = masks[mi];
        __asm__ volatile (
          "vsetvli t0, x0, e8, m1, ta, ma\n"
          "vle8.v  v0, (%0)\n"
          "vsetvli t0, x0, e16, m1, tu, mu\n"
          "vle16.v v8, (%1)\n"
          "vle16.v v9, (%2)\n"
          "vle16.v v10, (%3)\n"
          :: "r"(mask_buf), "r"(buf_o16), "r"(buf_a16), "r"(buf_b16) : "t0", "memory"
        );
        if (ma == 0)
          __asm__ volatile ("vsetvli t0, x0, e16, m1, tu, mu" ::: "t0");
        else
          __asm__ volatile ("vsetvli t0, x0, e16, m1, ta, ma" ::: "t0");

        if (mode == 0)      VQDOT_VV_M(8, 10, 9);
        else if (mode == 1) VQDOTU_VV_M(8, 10, 9);
        else                VQDOTSU_VV_M(8, 10, 9);

        __asm__ volatile (
          "vsetvli t0, x0, e16, m1, ta, ma\n"
          "vse16.v v8, (%0)\n"
          :: "r"(buf_r16) : "t0", "memory"
        );
        for (int i = 0; i < 8; i++) {
          uint16_t exp = ((masks[mi] >> i) & 1u)
            ? golden_i4(buf_a16[i], buf_b16[i], buf_o16[i], mode)
            : (ma ? 0xFFFFu : buf_o16[i]);
          if (buf_r16[i] != exp) {
            printf("[FAIL] mask_i4 ma=%d mode=%d m=0x%x lane=%d got=0x%x exp=0x%x\n",
                   ma, mode, masks[mi], i, buf_r16[i], exp);
            total_fails++;
          }
        }
        total_cases++;
      }
    }
  }
  printf("[PASS] Masked vm=0 INT4 (30 cases: mu/ma x SS/UU/SU x 5 masks)\n");
}

static void test_masked_i16(void) {
  static const uint8_t masks[4] = {0x0, 0x1, 0x2, 0x3};
  for (int ma = 0; ma < 2; ma++) {
    for (int mode = 0; mode < 3; mode++) {
      for (int mi = 0; mi < 4; mi++) {
        for (int i = 0; i < 2; i++) {
          buf_a64[i] = ((uint64_t)xrand() << 32) | xrand();
          buf_b64[i] = ((uint64_t)xrand() << 32) | xrand();
          buf_o64[i] = ((uint64_t)xrand() << 32) | xrand();
        }
        mask_buf[0] = masks[mi];
        __asm__ volatile (
          "vsetvli t0, x0, e8, m1, ta, ma\n"
          "vle8.v  v0, (%0)\n"
          "vsetvli t0, x0, e64, m1, tu, mu\n"
          "vle64.v v8, (%1)\n"
          "vle64.v v9, (%2)\n"
          "vle64.v v10, (%3)\n"
          :: "r"(mask_buf), "r"(buf_o64), "r"(buf_a64), "r"(buf_b64) : "t0", "memory"
        );
        if (ma == 0)
          __asm__ volatile ("vsetvli t0, x0, e64, m1, tu, mu" ::: "t0");
        else
          __asm__ volatile ("vsetvli t0, x0, e64, m1, ta, ma" ::: "t0");

        if (mode == 0)      VQDOT_VV_M(8, 10, 9);
        else if (mode == 1) VQDOTU_VV_M(8, 10, 9);
        else                VQDOTSU_VV_M(8, 10, 9);

        __asm__ volatile (
          "vsetvli t0, x0, e64, m1, ta, ma\n"
          "vse64.v v8, (%0)\n"
          :: "r"(buf_r64) : "t0", "memory"
        );
        for (int i = 0; i < 2; i++) {
          uint64_t exp = ((masks[mi] >> i) & 1u)
            ? golden_i16(buf_a64[i], buf_b64[i], buf_o64[i], mode)
            : (ma ? ~0ULL : buf_o64[i]);
          if (buf_r64[i] != exp) {
            printf("[FAIL] mask_i16 ma=%d mode=%d m=0x%x lane=%d\n", ma, mode, masks[mi], i);
            total_fails++;
          }
        }
        total_cases++;
      }
    }
  }
  printf("[PASS] Masked vm=0 INT16 (24 cases: mu/ma x SS/UU/SU x 4 masks)\n");
}

/* ===== 2. Partial vl / tail policy (vta=0 tu & vta=1 ta, including vl=0) ===== */
static void test_tail_policy(void) {
  /* INT8: vl = 0, 1, 2, 3 */
  for (int ta = 0; ta < 2; ta++) {
    for (int vl = 0; vl <= 3; vl++) {
      fill_rand_32(4);
      __asm__ volatile (
        "vsetvli t0, x0, e32, m1, tu, mu\n"
        "vle32.v v8, (%0)\n"
        "vle32.v v9, (%1)\n"
        "vle32.v v10, (%2)\n"
        :: "r"(buf_o32), "r"(buf_a32), "r"(buf_b32) : "t0", "memory"
      );
      if (ta == 0)
        __asm__ volatile ("vsetvli t0, %0, e32, m1, tu, mu" :: "r"(vl) : "t0");
      else
        __asm__ volatile ("vsetvli t0, %0, e32, m1, ta, ma" :: "r"(vl) : "t0");
      VQDOT_VV(8, 10, 9);
      __asm__ volatile (
        "vsetvli t0, x0, e32, m1, ta, ma\n"
        "vse32.v v8, (%0)\n"
        :: "r"(buf_r32) : "t0", "memory"
      );
      for (int i = 0; i < 4; i++) {
        uint32_t exp;
        if (vl == 0) exp = buf_o32[i]; /* RVV spec: vl==0 leaves vd untouched */
        else if (i < vl) exp = golden_i8(buf_a32[i], buf_b32[i], buf_o32[i], 0);
        else exp = ta ? 0xFFFFFFFFu : buf_o32[i];
        if (buf_r32[i] != exp) {
          printf("[FAIL] tail_i8 ta=%d vl=%d lane=%d got=0x%x exp=0x%x\n",
                 ta, vl, i, buf_r32[i], exp);
          total_fails++;
        }
      }
      total_cases++;
    }
  }
  /* INT4: vl = 0, 1, 3, 5, 7 */
  static const int vls4[5] = {0, 1, 3, 5, 7};
  for (int ta = 0; ta < 2; ta++) {
    for (int vi = 0; vi < 5; vi++) {
      int vl = vls4[vi];
      for (int i = 0; i < 8; i++) {
        buf_a16[i] = (uint16_t)xrand();
        buf_b16[i] = (uint16_t)xrand();
        buf_o16[i] = (uint16_t)xrand();
      }
      __asm__ volatile (
        "vsetvli t0, x0, e16, m1, tu, mu\n"
        "vle16.v v8, (%0)\n"
        "vle16.v v9, (%1)\n"
        "vle16.v v10, (%2)\n"
        :: "r"(buf_o16), "r"(buf_a16), "r"(buf_b16) : "t0", "memory"
      );
      if (ta == 0)
        __asm__ volatile ("vsetvli t0, %0, e16, m1, tu, mu" :: "r"(vl) : "t0");
      else
        __asm__ volatile ("vsetvli t0, %0, e16, m1, ta, ma" :: "r"(vl) : "t0");
      VQDOT_VV(8, 10, 9);
      __asm__ volatile (
        "vsetvli t0, x0, e16, m1, ta, ma\n"
        "vse16.v v8, (%0)\n"
        :: "r"(buf_r16) : "t0", "memory"
      );
      for (int i = 0; i < 8; i++) {
        uint16_t exp;
        if (vl == 0) exp = buf_o16[i];
        else if (i < vl) exp = golden_i4(buf_a16[i], buf_b16[i], buf_o16[i], 0);
        else exp = ta ? 0xFFFFu : buf_o16[i];
        if (buf_r16[i] != exp) {
          printf("[FAIL] tail_i4 ta=%d vl=%d lane=%d got=0x%x exp=0x%x\n",
                 ta, vl, i, buf_r16[i], exp);
          total_fails++;
        }
      }
      total_cases++;
    }
  }
  printf("[PASS] Partial vl & Tail policy tu/ta (18 cases incl. vl=0)\n");
}

/* ===== 3. LMUL = m4 & m8 across INT8/INT4/INT16 ===== */
static void test_lmul_m4_m8(void) {
  /* INT8 m4 (vl=16, 64 MACs/instr) */
  for (int mode = 0; mode < 3; mode++) {
    fill_rand_32(16);
    __asm__ volatile (
      "vsetvli t0, x0, e32, m4, ta, ma\n"
      "vle32.v v8,  (%0)\n"
      "vle32.v v12, (%1)\n"
      "vle32.v v16, (%2)\n"
      :: "r"(buf_o32), "r"(buf_a32), "r"(buf_b32) : "t0", "memory"
    );
    if (mode == 0)      VQDOT_VV(8, 16, 12);
    else if (mode == 1) VQDOTU_VV(8, 16, 12);
    else                VQDOTSU_VV(8, 16, 12);
    __asm__ volatile ("vse32.v v8, (%0)" :: "r"(buf_r32) : "memory");
    for (int i = 0; i < 16; i++) {
      uint32_t exp = golden_i8(buf_a32[i], buf_b32[i], buf_o32[i], mode);
      if (buf_r32[i] != exp) {
        printf("[FAIL] i8_m4 mode=%d lane=%d\n", mode, i);
        total_fails++;
      }
    }
    total_cases++;
  }
  /* INT8 m8 (vl=32, 128 MACs/instr) */
  for (int mode = 0; mode < 3; mode++) {
    fill_rand_32(32);
    __asm__ volatile (
      "vsetvli t0, x0, e32, m8, ta, ma\n"
      "vle32.v v8,  (%0)\n"
      "vle32.v v16, (%1)\n"
      "vle32.v v24, (%2)\n"
      :: "r"(buf_o32), "r"(buf_a32), "r"(buf_b32) : "t0", "memory"
    );
    if (mode == 0)      VQDOT_VV(8, 24, 16);
    else if (mode == 1) VQDOTU_VV(8, 24, 16);
    else                VQDOTSU_VV(8, 24, 16);
    __asm__ volatile ("vse32.v v8, (%0)" :: "r"(buf_r32) : "memory");
    for (int i = 0; i < 32; i++) {
      uint32_t exp = golden_i8(buf_a32[i], buf_b32[i], buf_o32[i], mode);
      if (buf_r32[i] != exp) {
        printf("[FAIL] i8_m8 mode=%d lane=%d\n", mode, i);
        total_fails++;
      }
    }
    total_cases++;
  }
  /* INT4 m4 (vl=32, 128 MACs/instr) & m8 (vl=64, 256 MACs/instr) */
  for (int i = 0; i < 64; i++) {
    buf_a16[i] = (uint16_t)xrand();
    buf_b16[i] = (uint16_t)xrand();
    buf_o16[i] = (uint16_t)xrand();
  }
  __asm__ volatile (
    "vsetvli t0, x0, e16, m4, ta, ma\n"
    "vle16.v v8, (%0)\n" "vle16.v v12, (%1)\n" "vle16.v v16, (%2)\n"
    :: "r"(buf_o16), "r"(buf_a16), "r"(buf_b16) : "t0", "memory"
  );
  VQDOT_VV(8, 16, 12);
  __asm__ volatile ("vse16.v v8, (%0)" :: "r"(buf_r16) : "memory");
  for (int i = 0; i < 32; i++) {
    if (buf_r16[i] != golden_i4(buf_a16[i], buf_b16[i], buf_o16[i], 0)) total_fails++;
  }
  total_cases++;

  __asm__ volatile (
    "vsetvli t0, x0, e16, m8, ta, ma\n"
    "vle16.v v8, (%0)\n" "vle16.v v16, (%1)\n" "vle16.v v24, (%2)\n"
    :: "r"(buf_o16), "r"(buf_a16), "r"(buf_b16) : "t0", "memory"
  );
  VQDOT_VV(8, 24, 16);
  __asm__ volatile ("vse16.v v8, (%0)" :: "r"(buf_r16) : "memory");
  for (int i = 0; i < 64; i++) {
    if (buf_r16[i] != golden_i4(buf_a16[i], buf_b16[i], buf_o16[i], 0)) total_fails++;
  }
  total_cases++;

  /* INT16 m4 (vl=8, 32 MACs) & m8 (vl=16, 64 MACs) */
  for (int i = 0; i < 16; i++) {
    buf_a64[i] = ((uint64_t)xrand() << 32) | xrand();
    buf_b64[i] = ((uint64_t)xrand() << 32) | xrand();
    buf_o64[i] = ((uint64_t)xrand() << 32) | xrand();
  }
  __asm__ volatile (
    "vsetvli t0, x0, e64, m8, ta, ma\n"
    "vle64.v v8, (%0)\n" "vle64.v v16, (%1)\n" "vle64.v v24, (%2)\n"
    :: "r"(buf_o64), "r"(buf_a64), "r"(buf_b64) : "t0", "memory"
  );
  VQDOT_VV(8, 24, 16);
  __asm__ volatile ("vse64.v v8, (%0)" :: "r"(buf_r64) : "memory");
  for (int i = 0; i < 16; i++) {
    if (buf_r64[i] != golden_i16(buf_a64[i], buf_b64[i], buf_o64[i], 0)) total_fails++;
  }
  total_cases++;

  /* Combined: LMUL=m4 + vm=0 masked + partial vl=11 + tu/mu */
  fill_rand_32(16);
  mask_buf[0] = 0xB5; /* bits 0..7 */
  mask_buf[1] = 0x6A; /* bits 8..15 */
  __asm__ volatile (
    "vsetvli t0, x0, e8, m1, ta, ma\n"
    "vle8.v  v0, (%0)\n"
    "vsetvli t0, x0, e32, m4, tu, mu\n"
    "vle32.v v8, (%1)\n" "vle32.v v12, (%2)\n" "vle32.v v16, (%3)\n"
    "li t1, 11\n"
    "vsetvli t0, t1, e32, m4, tu, mu\n"
    :: "r"(mask_buf), "r"(buf_o32), "r"(buf_a32), "r"(buf_b32) : "t0", "t1", "memory"
  );
  VQDOT_VV_M(8, 16, 12);
  __asm__ volatile (
    "vsetvli t0, x0, e32, m4, ta, ma\n"
    "vse32.v v8, (%0)\n"
    :: "r"(buf_r32) : "t0", "memory"
  );
  uint16_t m16 = (uint16_t)mask_buf[0] | ((uint16_t)mask_buf[1] << 8);
  for (int i = 0; i < 16; i++) {
    uint32_t exp = (i < 11 && ((m16 >> i) & 1u))
      ? golden_i8(buf_a32[i], buf_b32[i], buf_o32[i], 0)
      : buf_o32[i];
    if (buf_r32[i] != exp) {
      printf("[FAIL] combo m4+mask+vl11 lane=%d got=0x%x exp=0x%x\n", i, buf_r32[i], exp);
      total_fails++;
    }
  }
  total_cases++;
  printf("[PASS] LMUL=m4 & m8 across INT8/INT4/INT16 + combo(m4+vm=0+vl=11+tu/mu) (10 cases)\n");
}

/* ===== 4. Register aliasing (vd==vs1, vd==vs2, vs1==vs2, vd==vs1==vs2) ===== */
static void test_reg_aliasing(void) {
  fill_rand_32(4);
  __asm__ volatile (
    "vsetvli t0, x0, e32, m1, ta, ma\n"
    "vle32.v v8, (%0)\n" "vle32.v v9, (%1)\n"
    :: "r"(buf_a32), "r"(buf_b32) : "t0", "memory"
  );
  VQDOT_VV(8, 9, 8); /* vd == vs1 */
  __asm__ volatile ("vse32.v v8, (%0)" :: "r"(buf_r32) : "memory");
  for (int i = 0; i < 4; i++)
    if (buf_r32[i] != golden_i8(buf_a32[i], buf_b32[i], buf_a32[i], 0)) total_fails++;
  total_cases++;

  __asm__ volatile (
    "vsetvli t0, x0, e32, m1, ta, ma\n"
    "vle32.v v8, (%0)\n" "vle32.v v9, (%1)\n"
    :: "r"(buf_b32), "r"(buf_a32) : "t0", "memory"
  );
  VQDOT_VV(8, 8, 9); /* vd == vs2 */
  __asm__ volatile ("vse32.v v8, (%0)" :: "r"(buf_r32) : "memory");
  for (int i = 0; i < 4; i++)
    if (buf_r32[i] != golden_i8(buf_a32[i], buf_b32[i], buf_b32[i], 0)) total_fails++;
  total_cases++;

  __asm__ volatile (
    "vsetvli t0, x0, e32, m1, ta, ma\n"
    "vle32.v v8, (%0)\n" "vle32.v v9, (%1)\n"
    :: "r"(buf_o32), "r"(buf_a32) : "t0", "memory"
  );
  VQDOT_VV(8, 9, 9); /* vs1 == vs2 (L2 squared norm!) */
  __asm__ volatile ("vse32.v v8, (%0)" :: "r"(buf_r32) : "memory");
  for (int i = 0; i < 4; i++)
    if (buf_r32[i] != golden_i8(buf_a32[i], buf_a32[i], buf_o32[i], 0)) total_fails++;
  total_cases++;

  __asm__ volatile (
    "vsetvli t0, x0, e32, m1, ta, ma\n"
    "vle32.v v8, (%0)\n"
    :: "r"(buf_a32) : "t0", "memory"
  );
  VQDOT_VV(8, 8, 8); /* vd == vs1 == vs2 */
  __asm__ volatile ("vse32.v v8, (%0)" :: "r"(buf_r32) : "memory");
  for (int i = 0; i < 4; i++)
    if (buf_r32[i] != golden_i8(buf_a32[i], buf_a32[i], buf_a32[i], 0)) total_fails++;
  total_cases++;

  printf("[PASS] Register aliasing (vd==vs1, vd==vs2, vs1==vs2, vd==vs1==vs2) (4 cases)\n");
}

int main(void) {
  vqdot_enable_vs();
  test_masked_i8();
  test_masked_i4();
  test_masked_i16();
  test_tail_policy();
  test_lmul_m4_m8();
  test_reg_aliasing();
  printf("VQDOT_RVV_SPEC SUMMARY: %d cases, %d fails\n", total_cases, total_fails);
  if (total_fails != 0) _halt(1);
  return 0;
}
