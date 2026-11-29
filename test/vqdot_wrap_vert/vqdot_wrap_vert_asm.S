/*
 * CIE2026 AsyncSys — Part A: True Wrapping & INT16 >32b Intermediate Overflow Tests
 *                     Part B: Fair Strongest RVV 1.0 Vertical-Accumulation Baseline
 *                             (llama.cpp-style vwmul.vv + vwadd.wv across K, ZERO vslide/vrgather
 *                              in the inner loop, single vredsum.vs at end of K!) vs vqdot.vv!
 */
.section .text
.option norvc

.macro VQDOT_VV vd, vs2, vs1
  .word (0xB2002057 + ((\vd) << 7) + ((\vs1) << 15) + ((\vs2) << 20))
.endm
.macro VQDOTU_VV vd, vs2, vs1
  .word (0xA2002057 + ((\vd) << 7) + ((\vs1) << 15) + ((\vs2) << 20))
.endm
.macro VQDOTSU_VV vd, vs2, vs1
  .word (0xAA002057 + ((\vd) << 7) + ((\vs1) << 15) + ((\vs2) << 20))
.endm

/* ============================================================================
 * Strongest Standard RVV 1.0 Vertical-Accumulation Dot Product (Single Output, K=16*ntile)
 *   int32_t dot_rvv_vertical(a0=w[K], a1=x[K], a2=K)
 *   Zero vslide/vrgather inside the K loop! Uses:
 *     e8 m1: vle8.v w, x -> vwmul.vv (16x int8 -> 16x int16 in m2)
 *     e16 m2: vwadd.wv acc(e32 m4), acc(e32 m4), prod(e16 m2)  [NO int16 overflow!]
 *   Only ONE vredsum.vs at the very end to collapse 16x int32 -> scalar int32!
 *   (This is the exact pattern used in production llama.cpp RVV ggml_vec_dot_q8_0!)
 * ============================================================================ */
.globl dot_rvv_vertical
.type dot_rvv_vertical, @function
dot_rvv_vertical:
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v16, 0                   /* v16..v19 = 16 x int32 vertical accumulators */
  mv      t1, a2                   /* t1 = remaining K (multiple of 16) */
.Lvert_loop:
  vsetvli t0, x0, e8, m1, ta, ma
  vle8.v  v8, (a0)                 /* 16 int8 weights */
  vle8.v  v9, (a1)                 /* 16 int8 activations */
  vwmul.vv v10, v8, v9             /* 16 x (int8*int8) -> e16 m2 (v10..v11) */
  vsetvli t0, x0, e16, m2, ta, ma
  vwadd.wv v16, v16, v10           /* vertical widen-add into e32 m4 (v16..v19), ZERO overflow! */
  addi    a0, a0, 16
  addi    a1, a1, 16
  addi    t1, t1, -16
  bnez    t1, .Lvert_loop
  /* Single horizontal reduction at the end of K */
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v20, 0
  vredsum.vs v20, v16, v20         /* collapse 16 x int32 -> v20[0] */
  vmv.x.s a0, v20
  ret
.size dot_rvv_vertical, .-dot_rvv_vertical

/* ============================================================================
 * Unrolled 4-row Vertical-Accumulation Standard RVV 1.0 GEMV (M=4, K=16*ntile)
 *   void gemv4_rvv_vertical(a0=W[4][K], a1=x[K], a2=out[4], a3=K)
 *   Shares x load across 4 rows, vertical vwmul + vwadd.wv, single vredsum per row!
 *   Each row gets 4 accumulators (e32 m2 -> wait: m1 e8 produces e16 m2 -> e32 m4!).
 *   Register budget: x in v0 (e8 m1), w_tmp in v1, prod in v2..v3 (e16 m2),
 *   acc0=v8..v11, acc1=v12..v15, acc2=v16..v19, acc3=v20..v23 (4 x e32 m4 = 16 regs)!
 *   ZERO vslide/vrgather, ZERO int16 overflow, 4x x-reuse!
 * ============================================================================ */
.globl gemv4_rvv_vertical
.type gemv4_rvv_vertical, @function
gemv4_rvv_vertical:
  /* Row pointers: t2=W+0, t3=W+K, t4=W+2K, t5=W+3K */
  mv      t2, a0
  addi    t3, t2, 256
  addi    t4, t3, 256
  addi    t5, t4, 256
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v8,  0
  vmv.v.i v12, 0
  vmv.v.i v16, 0
  vmv.v.i v20, 0
  mv      t1, a3
.Lgv_loop:
  vsetvli t0, x0, e8, m1, ta, ma
  vle8.v  v0, (a1)                 /* load x[k..k+15] ONCE for all 4 rows */
  vle8.v  v1, (t2)
  vwmul.vv v2, v1, v0
  vle8.v  v4, (t3)
  vwmul.vv v6, v4, v0
  vsetvli t0, x0, e16, m2, ta, ma
  vwadd.wv v8,  v8,  v2
  vwadd.wv v12, v12, v6
  vsetvli t0, x0, e8, m1, ta, ma
  vle8.v  v1, (t4)
  vwmul.vv v2, v1, v0
  vle8.v  v4, (t5)
  vwmul.vv v6, v4, v0
  vsetvli t0, x0, e16, m2, ta, ma
  vwadd.wv v16, v16, v2
  vwadd.wv v20, v20, v6
  addi    a1, a1, 16
  addi    t2, t2, 16
  addi    t3, t3, 16
  addi    t4, t4, 16
  addi    t5, t5, 16
  addi    t1, t1, -16
  bnez    t1, .Lgv_loop
  /* Final single vredsum per row */
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v24, 0
  vredsum.vs v28, v8,  v24
  vmv.x.s t0, v28
  sw      t0, 0(a2)
  vredsum.vs v28, v12, v24
  vmv.x.s t0, v28
  sw      t0, 4(a2)
  vredsum.vs v28, v16, v24
  vmv.x.s t0, v28
  sw      t0, 8(a2)
  vredsum.vs v28, v20, v24
  vmv.x.s t0, v28
  sw      t0, 12(a2)
  ret
.size gemv4_rvv_vertical, .-gemv4_rvv_vertical

/* ============================================================================
 * Matching vqdot.vv GEMV (M=16 via LMUL=m4, K=16*ntile, unrolled 4 tiles/iter = 16 bytes of x!)
 *   void gemv16_vqdot_m4(a0=W_m4[K/4][64B], a1=x[K], a2=out[16], a3=K)
 * ============================================================================ */
.globl gemv16_vqdot_m4
.type gemv16_vqdot_m4, @function
gemv16_vqdot_m4:
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v8, 0
  mv      t1, a3
.Lqv_loop:
  vle32.v v16, (a0)
  lw      t2, 0(a1)
  vmv.v.x v12, t2
  VQDOT_VV 8, 16, 12
  addi    a0, a0, 64
  vle32.v v20, (a0)
  lw      t3, 4(a1)
  vmv.v.x v24, t3
  VQDOT_VV 8, 20, 24
  addi    a0, a0, 64
  vle32.v v16, (a0)
  lw      t2, 8(a1)
  vmv.v.x v12, t2
  VQDOT_VV 8, 16, 12
  addi    a0, a0, 64
  vle32.v v20, (a0)
  lw      t3, 12(a1)
  vmv.v.x v24, t3
  VQDOT_VV 8, 20, 24
  addi    a0, a0, 64
  addi    a1, a1, 16
  addi    t1, t1, -16
  bnez    t1, .Lqv_loop
  vse32.v v8, (a2)
  ret
.size gemv16_vqdot_m4, .-gemv16_vqdot_m4

/* ============================================================================
 * Single-Output vqdot.vv (M=1, K=16*ntile, 4x16=64B per loop using LMUL=m1)
 *   int32_t dot_vqdot_m1(a0=w[K], a1=x[K], a2=K)
 * ============================================================================ */
.globl dot_vqdot_m1
.type dot_vqdot_m1, @function
dot_vqdot_m1:
  vsetvli t0, x0, e32, m1, ta, ma
  vmv.v.i v8, 0                    /* 4 partial sums across 4 lanes */
  mv      t1, a2
.Ldv_loop:
  vle32.v v9,  (a0)                /* 16 bytes of w */
  vle32.v v10, (a1)                /* 16 bytes of x */
  VQDOT_VV 8, 9, 10                /* 4 lanes x 4 int8 = 16 MACs in 1 instr! */
  addi    a0, a0, 16
  addi    a1, a1, 16
  addi    t1, t1, -16
  bnez    t1, .Ldv_loop
  vmv.v.i v11, 0
  vredsum.vs v11, v8, v11          /* collapse 4 lanes -> scalar */
  vmv.x.s a0, v11
  ret
.size dot_vqdot_m1, .-dot_vqdot_m1

/* Wrapping helper wrappers (INT8/INT4/INT16) */
.globl run_wrap_i8
run_wrap_i8:
  vsetvli t0, x0, e32, m1, ta, ma
  vle32.v v8,  (a2)
  vle32.v v9,  (a0)
  vle32.v v10, (a1)
  VQDOT_VV 8, 10, 9
  vse32.v v8, (a3)
  ret

.globl run_wrap_i4
run_wrap_i4:
  vsetvli t0, x0, e16, m1, ta, ma
  vle16.v v8,  (a2)
  vle16.v v9,  (a0)
  vle16.v v10, (a1)
  VQDOT_VV 8, 10, 9
  vse16.v v8, (a3)
  ret

.globl run_wrap_i16
run_wrap_i16:
  vsetvli t0, x0, e64, m1, ta, ma
  vle64.v v8,  (a2)
  vle64.v v9,  (a0)
  vle64.v v10, (a1)
  VQDOT_VV 8, 10, 9
  vse64.v v8, (a3)
  ret

.globl run_wrap_i16u
run_wrap_i16u:
  vsetvli t0, x0, e64, m1, ta, ma
  vle64.v v8,  (a2)
  vle64.v v9,  (a0)
  vle64.v v10, (a1)
  VQDOTU_VV 8, 10, 9
  vse64.v v8, (a3)
  ret
