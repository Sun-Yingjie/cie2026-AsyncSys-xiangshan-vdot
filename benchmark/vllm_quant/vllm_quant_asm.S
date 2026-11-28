/*
 * CIE2026 AsyncSys — GGML Q8_0 / Q4_0 Block-Quantized LLM Linear Projection Kernels
 * Compares:
 *   1) Standard RVV 1.0 baseline (M=4 tile, K variable, block_size=32)
 *   2) vqdot.vv LMUL=m1 (M=4 outputs per pass, 16 MACs/instr)
 *   3) vqdot.vv LMUL=m4 (M=16 outputs per pass, 64 MACs/instr, 4x x-reuse + ILP)
 *   4) INT4 Q4_0 block-quantized (SEW=16, LMUL=m2, M=16 outputs per pass, 64 INT4 MACs/instr,
 *      block_size=32 -> max |acc|=2048 << 32767, ZERO 16-bit overflow!)
 */
.section .text
.option norvc

.macro VQDOT_VV vd, vs2, vs1
  .word (0xB2002057 + ((\vd) << 7) + ((\vs1) << 15) + ((\vs2) << 20))
.endm

/* ============================================================================
 * 1. INT8 Q8_0 Block Dot-Product: M=4 outputs, K=32 (1 GGML block)
 *    void q8_blk32_vqdot_m1(a0=Wblk_packed[8][16B], a1=x[32B], a2=out[4])
 *    Wblk_packed[t][4*r + c] = W[r][4*t + c] for t=0..7, r=0..3, c=0..3
 * ============================================================================ */
.globl q8_blk32_vqdot_m1
.type q8_blk32_vqdot_m1, @function
q8_blk32_vqdot_m1:
  vsetvli t0, x0, e32, m1, ta, ma
  vmv.v.i v8, 0
  li      t1, 8
1:
  vle32.v v12, (a0)
  lw      t2, 0(a1)
  vmv.v.x v10, t2
  VQDOT_VV 8, 12, 10
  addi    a0, a0, 16
  addi    a1, a1, 4
  addi    t1, t1, -1
  bnez    t1, 1b
  vse32.v v8, (a2)
  ret
.size q8_blk32_vqdot_m1, .-q8_blk32_vqdot_m1

/* ============================================================================
 * 2. INT8 Q8_0 Block Dot-Product with LMUL=m4: M=16 outputs, K=32 (1 GGML block)
 *    void q8_blk32_vqdot_m4(a0=Wblk_m4[8][64B], a1=x[32B], a2=out[16])
 *    16 outputs computed in parallel via single LMUL=m4 vqdot.vv (64 MACs/instr!)
 *    Amortizes lw + vmv.v.x broadcast 4x and hides 3-cycle bypass2 latency!
 * ============================================================================ */
.globl q8_blk32_vqdot_m4
.type q8_blk32_vqdot_m4, @function
q8_blk32_vqdot_m4:
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v8, 0                    /* v8..v11 = 16 x int32 accumulators */
  li      t1, 8                    /* 8 tiles x 4 bytes = 32 elements */
1:
  vle32.v v16, (a0)                /* v16..v19 = 16 rows x 4 weights = 64B */
  lw      t2, 0(a1)                /* x[4t..4t+3] */
  vmv.v.x v12, t2                  /* v12..v15 = broadcast to 16 lanes */
  VQDOT_VV 8, 16, 12               /* 64 INT8 MACs -> 16 INT32 accumulators! */
  addi    a0, a0, 64
  addi    a1, a1, 4
  addi    t1, t1, -1
  bnez    t1, 1b
  vse32.v v8, (a2)
  ret
.size q8_blk32_vqdot_m4, .-q8_blk32_vqdot_m4

/* ============================================================================
 * 3. INT8 Q8_0 Full Multi-Block GEMV (LMUL=m4, M=16, K=32*nblk, per-block int32 scale)
 *    void q8_gemv16_vqdot_m4(a0=W_m4, a1=x, a2=scales_q8[nblk], a3=out[16], a4=nblk)
 *    Per block b: acc_total[0..15] += (blk_dot[0..15] * scales_q8[b]) >> 8
 * ============================================================================ */
.globl q8_gemv16_vqdot_m4
.type q8_gemv16_vqdot_m4, @function
q8_gemv16_vqdot_m4:
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v24, 0                   /* v24..v27 = global scaled accumulator (16 x int32) */
.Lblk_m4:
  vmv.v.i v8, 0                    /* v8..v11  = block raw dot accumulator */
  li      t1, 8
.Ltile_m4:
  vle32.v v16, (a0)
  lw      t2, 0(a1)
  vmv.v.x v12, t2
  VQDOT_VV 8, 16, 12
  addi    a0, a0, 64
  addi    a1, a1, 4
  addi    t1, t1, -1
  bnez    t1, .Ltile_m4
  /* Per-block dequant scale & accumulate: v24 += (v8 * scale) >> 8 */
  lw      t3, 0(a2)
  vmul.vx v8, v8, t3
  vsra.vi v8, v8, 8
  vadd.vv v24, v24, v8
  addi    a2, a2, 4
  addi    a4, a4, -1
  bnez    a4, .Lblk_m4
  vse32.v v24, (a3)
  ret
.size q8_gemv16_vqdot_m4, .-q8_gemv16_vqdot_m4

/* ============================================================================
 * 4. INT8 Q8_0 Full Multi-Block GEMV (LMUL=m1, M=4 per call, called 4x for M=16)
 *    void q8_gemv4_vqdot_m1(a0=W_m1, a1=x, a2=scales_q8[nblk], a3=out[4], a4=nblk)
 * ============================================================================ */
.globl q8_gemv4_vqdot_m1
.type q8_gemv4_vqdot_m1, @function
q8_gemv4_vqdot_m1:
  vsetvli t0, x0, e32, m1, ta, ma
  vmv.v.i v24, 0
.Lblk_m1:
  vmv.v.i v8, 0
  li      t1, 8
.Ltile_m1:
  vle32.v v12, (a0)
  lw      t2, 0(a1)
  vmv.v.x v10, t2
  VQDOT_VV 8, 12, 10
  addi    a0, a0, 16
  addi    a1, a1, 4
  addi    t1, t1, -1
  bnez    t1, .Ltile_m1
  lw      t3, 0(a2)
  vmul.vx v8, v8, t3
  vsra.vi v8, v8, 8
  vadd.vv v24, v24, v8
  addi    a2, a2, 4
  addi    a4, a4, -1
  bnez    a4, .Lblk_m1
  vse32.v v24, (a3)
  ret
.size q8_gemv4_vqdot_m1, .-q8_gemv4_vqdot_m1

/* ============================================================================
 * 5. Standard RVV 1.0 Baseline Multi-Block Q8_0 GEMV (M=4 per call)
 *    void q8_gemv4_rvv_base(a0=W_m1, a1=x, a2=scales_q8[nblk], a3=out[4], a4=nblk)
 * ============================================================================ */
.globl q8_gemv4_rvv_base
.type q8_gemv4_rvv_base, @function
q8_gemv4_rvv_base:
  vsetvli t0, x0, e32, m1, ta, ma
  vmv.v.i v24, 0
.Lblk_base:
  vsetvli t0, x0, e32, m1, ta, ma
  vmv.v.i v8, 0
  li      t1, 8
.Ltile_base:
  vsetvli t0, x0, e32, m1, ta, ma
  vle32.v v12, (a0)
  lw      t2, 0(a1)
  vmv.v.x v10, t2
  vsetvli t0, x0, e8, m1, ta, ma
  vwmul.vv v16, v12, v10
  vsetvli t0, x0, e16, m2, ta, ma
  vslide1down.vx v18, v16, x0
  vadd.vv v20, v16, v18
  li      t3, 2
  vslidedown.vx v22, v20, t3
  vadd.vv v14, v20, v22
  vid.v   v28
  vsll.vi v28, v28, 2
  vrgather.vv v26, v14, v28
  li      t4, 4
  vsetvli t0, t4, e16, m1, ta, ma
  vwadd.vx v30, v26, x0
  vsetvli t0, t4, e32, m1, ta, ma
  vadd.vv v8, v8, v30
  addi    a0, a0, 16
  addi    a1, a1, 4
  addi    t1, t1, -1
  bnez    t1, .Ltile_base
  vsetvli t0, x0, e32, m1, ta, ma
  lw      t3, 0(a2)
  vmul.vx v8, v8, t3
  vsra.vi v8, v8, 8
  vadd.vv v24, v24, v8
  addi    a2, a2, 4
  addi    a4, a4, -1
  bnez    a4, .Lblk_base
  vse32.v v24, (a3)
  ret
.size q8_gemv4_rvv_base, .-q8_gemv4_rvv_base

/* ============================================================================
 * 6. INT4 Q4_0 Block-Quantized GEMV (SEW=16, LMUL=m2: M=16 outputs, K=32*nblk)
 *    void q4_gemv16_vqdot_m2(a0=W4_m2[nblk*8][32B], a1=x4[nblk*16B], a2=scales_q8[nblk], a3=out[16], a4=nblk)
 *    Each tile: 16 rows x 4 int4 weights = 32B (1 vle16.v m2); x4 tile = 16 bits (lhu + vmv.v.x).
 *    8 tiles = 32 int4 elements (1 GGML Q4_0 block): max |acc| = 32*64 = 2048 << 32767 -> ZERO overflow!
 *    End of block: widen e16 m2 -> e32 m4, multiply per-block scale >> 8, accumulate into int32!
 * ============================================================================ */
.globl q4_gemv16_vqdot_m2
.type q4_gemv16_vqdot_m2, @function
q4_gemv16_vqdot_m2:
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v24, 0                   /* v24..v27 = global 16 x int32 scaled acc */
.Lq4_blk:
  vsetvli t0, x0, e16, m2, ta, ma
  vmv.v.i v8, 0                    /* v8..v9 = block 16 x int16 raw acc */
  li      t1, 8                    /* 8 tiles x 4 int4 = 32 elements */
.Lq4_tile:
  vle16.v v12, (a0)                /* 16 rows x 4 int4 = 32 bytes */
  lhu     t2, 0(a1)                /* 4 packed int4 activations (16 bits) */
  vmv.v.x v10, t2                  /* broadcast to 16 x e16 lanes */
  VQDOT_VV 8, 12, 10               /* 64 INT4 MACs in ONE instruction! */
  addi    a0, a0, 32
  addi    a1, a1, 2
  addi    t1, t1, -1
  bnez    t1, .Lq4_tile
  /* Widen block int16 sum -> int32 (e16 m2 -> e32 m4), scale & accumulate */
  vwadd.vx v16, v8, x0             /* v16..v19 = sext32(v8..v9) */
  vsetvli t0, x0, e32, m4, ta, ma
  lw      t3, 0(a2)
  vmul.vx v16, v16, t3
  vsra.vi v16, v16, 8
  vadd.vv v24, v24, v16
  addi    a2, a2, 4
  addi    a4, a4, -1
  bnez    a4, .Lq4_blk
  vse32.v v24, (a3)
  ret
.size q4_gemv16_vqdot_m2, .-q4_gemv16_vqdot_m2

/* ============================================================================
 * 7. Standard RVV 1.0 INT4 Q4_0 Baseline (M=8 outputs per call, called 2x for M=16)
 *    void q4_gemv8_rvv_base(a0=W4_m1[nblk*8][16B], a1=x4[nblk*16B], a2=scales_q8[nblk], a3=out[8], a4=nblk)
 *    Unpacks 4 nibbles via shift+sign-extend -> e16 m1, multiplies & accumulates per block,
 *    then widens e16 m1 -> e32 m2, scales >> 8, accumulates into int32.
 * ============================================================================ */
.globl q4_gemv8_rvv_base
.type q4_gemv8_rvv_base, @function
q4_gemv8_rvv_base:
  vsetvli t0, x0, e32, m2, ta, ma
  vmv.v.i v24, 0                   /* v24..v25 = 8 x int32 global acc */
.Lq4b_blk:
  vsetvli t0, x0, e16, m1, ta, ma
  vmv.v.i v8, 0                    /* v8 = 8 x int16 block acc */
  li      t1, 8
.Lq4b_tile:
  vle16.v v12, (a0)                /* 8 lanes x 4 nibbles */
  lhu     t2, 0(a1)
  vmv.v.x v10, t2
  /* nibble 0: (x << 12) >> 12 */
  vsll.vi v14, v12, 12
  vsra.vi v14, v14, 12
  vsll.vi v15, v10, 12
  vsra.vi v15, v15, 12
  vmacc.vv v8, v14, v15
  /* nibble 1: (x << 8) >> 12 */
  vsll.vi v14, v12, 8
  vsra.vi v14, v14, 12
  vsll.vi v15, v10, 8
  vsra.vi v15, v15, 12
  vmacc.vv v8, v14, v15
  /* nibble 2: (x << 4) >> 12 */
  vsll.vi v14, v12, 4
  vsra.vi v14, v14, 12
  vsll.vi v15, v10, 4
  vsra.vi v15, v15, 12
  vmacc.vv v8, v14, v15
  /* nibble 3: x >> 12 */
  vsra.vi v14, v12, 12
  vsra.vi v15, v10, 12
  vmacc.vv v8, v14, v15
  addi    a0, a0, 16
  addi    a1, a1, 2
  addi    t1, t1, -1
  bnez    t1, .Lq4b_tile
  vwadd.vx v16, v8, x0             /* e16 m1 -> e32 m2 */
  vsetvli t0, x0, e32, m2, ta, ma
  lw      t3, 0(a2)
  vmul.vx v16, v16, t3
  vsra.vi v16, v16, 8
  vadd.vv v24, v24, v16
  addi    a2, a2, 4
  addi    a4, a4, -1
  bnez    a4, .Lq4b_blk
  vse32.v v24, (a3)
  ret
.size q4_gemv8_rvv_base, .-q4_gemv8_rvv_base
