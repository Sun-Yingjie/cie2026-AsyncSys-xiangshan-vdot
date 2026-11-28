.section .text
.option norvc

.macro VQDOT_VV vd, vs2, vs1
  .word (0xB2002057 + ((\vd) << 7) + ((\vs1) << 15) + ((\vs2) << 20))
.endm

/* 1. Empirical L1D Streaming Load Bandwidth Roof (nbytes multiple of 256B) */
.globl roof_l1d_stream
roof_l1d_stream:
  vsetvli t0, x0, e32, m4, ta, ma
  mv      t1, a1
.Ll1_loop:
  vle32.v v8,  (a0)
  addi    a0, a0, 64
  vle32.v v12, (a0)
  addi    a0, a0, 64
  vle32.v v16, (a0)
  addi    a0, a0, 64
  vle32.v v20, (a0)
  addi    a0, a0, 64
  addi    t1, t1, -256
  bnez    t1, .Ll1_loop
  ret

/* 2. Empirical Compute Roof: vqdot INT8 (LMUL=m4, 2 independent accs, 64 MACs/instr) */
.globl roof_compute_vqdot_i8
roof_compute_vqdot_i8:
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v8,  0
  vmv.v.i v12, 0
  vmv.v.i v16, 1
  vmv.v.i v20, 2
  mv      t1, a0
.Lci8_loop:
  VQDOT_VV 8,  16, 20
  VQDOT_VV 12, 16, 20
  VQDOT_VV 8,  16, 20
  VQDOT_VV 12, 16, 20
  addi    t1, t1, -4
  bnez    t1, .Lci8_loop
  ret

/* 3. Empirical Compute Roof: vqdot INT4 (SEW=16, LMUL=m2, 2 independent accs, 64 INT4 MACs/instr) */
.globl roof_compute_vqdot_i4
roof_compute_vqdot_i4:
  vsetvli t0, x0, e16, m2, ta, ma
  vmv.v.i v8,  0
  vmv.v.i v10, 0
  vmv.v.i v12, 1
  vmv.v.i v14, 2
  mv      t1, a0
.Lci4_loop:
  VQDOT_VV 8,  12, 14
  VQDOT_VV 10, 12, 14
  VQDOT_VV 8,  12, 14
  VQDOT_VV 10, 12, 14
  addi    t1, t1, -4
  bnez    t1, .Lci4_loop
  ret

/* 4. Empirical Compute Roof: Strong Standard RVV 1.0 Vertical (vwmul + vwadd.wv, 16 MACs/pair) */
.globl roof_compute_rvv_vert
roof_compute_rvv_vert:
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v16, 0
  vmv.v.i v20, 0
  vsetvli t0, x0, e8, m1, ta, ma
  vmv.v.i v8, 1
  vmv.v.i v9, 2
  mv      t1, a0
.Lcrvv_loop:
  vsetvli t0, x0, e8, m1, ta, ma
  vwmul.vv v10, v8, v9
  vwmul.vv v12, v8, v9
  vsetvli t0, x0, e16, m2, ta, ma
  vwadd.wv v16, v16, v10
  vwadd.wv v20, v20, v12
  addi    t1, t1, -2
  bnez    t1, .Lcrvv_loop
  ret

/* 5a. Decode GEMV (B=1, M=16, K=8*n): vqdot LMUL=m1 (4 rows at a time, single-acc RAW chain)
 *     void gemv4_vqdot_m1(a0=W_m1, a1=x, a2=out[4], a3=K) */
.globl gemv4_vqdot_m1
gemv4_vqdot_m1:
  vsetvli t0, x0, e32, m1, ta, ma
  vmv.v.i v8, 0
  mv      t1, a3
.Lgvm1:
  vle32.v v9,  (a0)
  lw      t2, 0(a1)
  vmv.v.x v10, t2
  VQDOT_VV 8, 9, 10
  addi    a0, a0, 16
  addi    a1, a1, 4
  addi    t1, t1, -4
  bnez    t1, .Lgvm1
  vse32.v v8, (a2)
  ret

/* 5b. Decode GEMV (B=1, M=16, K=8*n): vqdot LMUL=m4 (unrolled 2 tiles, 16 rows simultaneously)
 *     void gemv16_vqdot_m4(a0=W_m4, a1=x, a2=out[16], a3=K) */
.globl gemv16_vqdot_m4
gemv16_vqdot_m4:
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v8, 0
  mv      t1, a3
.Lgv16:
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
  addi    a1, a1, 8
  addi    t1, t1, -8
  bnez    t1, .Lgv16
  vse32.v v8, (a2)
  ret

/* 6a. Prefill Batched GEMM INT8 (B=4 tokens! M=16, K=4*n): 4x weight reuse, 4 indep m4 accs!
 *     void gemm16x4_vqdot_m4(a0=W_m4, a1=X[4][stride], a2=Out[4][16], a3=K, a4=x_stride) */
.globl gemm16x4_vqdot_m4
gemm16x4_vqdot_m4:
  mv      t2, a1
  add     t3, t2, a4
  add     t4, t3, a4
  add     t5, t4, a4
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v8,  0
  vmv.v.i v12, 0
  vmv.v.i v16, 0
  vmv.v.i v20, 0
  mv      t1, a3
.Lgm_loop:
  vle32.v v24, (a0)
  lw      t6, 0(t2)
  vmv.v.x v28, t6
  VQDOT_VV 8,  24, 28
  lw      t6, 0(t3)
  vmv.v.x v28, t6
  VQDOT_VV 12, 24, 28
  lw      t6, 0(t4)
  vmv.v.x v28, t6
  VQDOT_VV 16, 24, 28
  lw      t6, 0(t5)
  vmv.v.x v28, t6
  VQDOT_VV 20, 24, 28
  addi    a0, a0, 64
  addi    t2, t2, 4
  addi    t3, t3, 4
  addi    t4, t4, 4
  addi    t5, t5, 4
  addi    t1, t1, -4
  bnez    t1, .Lgm_loop
  vse32.v v8,  (a2)
  addi    a2, a2, 64
  vse32.v v12, (a2)
  addi    a2, a2, 64
  vse32.v v16, (a2)
  addi    a2, a2, 64
  vse32.v v20, (a2)
  ret

/* 6b. Prefill Batched GEMM INT4 (B=4 tokens! SEW=16, LMUL=m2, M=16, K=4*n): OI ≈ 5.61 MAC/B!
 *     void gemm16x4_vqdot_i4(a0=W4_m2, a1=X4[4][K/4], a2=Out16[4][16], a3=K, a4=x4_stride_bytes) */
.globl gemm16x4_vqdot_i4
gemm16x4_vqdot_i4:
  mv      t2, a1
  add     t3, t2, a4
  add     t4, t3, a4
  add     t5, t4, a4
  vsetvli t0, x0, e16, m2, ta, ma
  vmv.v.i v8,  0
  vmv.v.i v10, 0
  vmv.v.i v12, 0
  vmv.v.i v14, 0
  mv      t1, a3
.Lgm4_loop:
  vle16.v v16, (a0)
  lhu     t6, 0(t2)
  vmv.v.x v18, t6
  VQDOT_VV 8,  16, 18
  lhu     t6, 0(t3)
  vmv.v.x v20, t6
  VQDOT_VV 10, 16, 20
  lhu     t6, 0(t4)
  vmv.v.x v22, t6
  VQDOT_VV 12, 16, 22
  lhu     t6, 0(t5)
  vmv.v.x v24, t6
  VQDOT_VV 14, 16, 24
  addi    a0, a0, 32
  addi    t2, t2, 2
  addi    t3, t3, 2
  addi    t4, t4, 2
  addi    t5, t5, 2
  addi    t1, t1, -4
  bnez    t1, .Lgm4_loop
  vse16.v v8,  (a2)
  addi    a2, a2, 32
  vse16.v v10, (a2)
  addi    a2, a2, 32
  vse16.v v12, (a2)
  addi    a2, a2, 32
  vse16.v v14, (a2)
  ret

/* 7. Strong Vertical-Accumulation RVV 1.0 GEMV (M=4, arbitrary row stride a4) */
.globl gemv4_rvv_vert_s
gemv4_rvv_vert_s:
  mv      t2, a0
  add     t3, t2, a4
  add     t4, t3, a4
  add     t5, t4, a4
  vsetvli t0, x0, e32, m4, ta, ma
  vmv.v.i v8,  0
  vmv.v.i v12, 0
  vmv.v.i v16, 0
  vmv.v.i v20, 0
  mv      t1, a3
.Lgvs_loop:
  vsetvli t0, x0, e8, m1, ta, ma
  vle8.v  v0, (a1)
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
  bnez    t1, .Lgvs_loop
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

/* 8. INT4 Decode GEMV (SEW=16, LMUL=m2, M=16, K=4*n) */
.globl gemv16_vqdot_i4
gemv16_vqdot_i4:
  vsetvli t0, x0, e16, m2, ta, ma
  vmv.v.i v8, 0
  mv      t1, a3
.Lg4_loop:
  vle16.v v12, (a0)
  lhu     t2, 0(a1)
  vmv.v.x v10, t2
  VQDOT_VV 8, 12, 10
  addi    a0, a0, 32
  addi    a1, a1, 2
  addi    t1, t1, -4
  bnez    t1, .Lg4_loop
  vse16.v v8, (a2)
  ret
