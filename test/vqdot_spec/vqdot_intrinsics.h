/*
 * CIE2026 AsyncSys — vqdot C/Inline-Assembly Intrinsics Header
 * Reusable zero-dependency macros for custom RVV quad-widening dot-product
 * instructions (vqdot.vv / vqdotu.vv / vqdotsu.vv), supporting both
 * unmasked (vm=1) and v0-masked (vm=0, v0.t) execution across SEW=16/32/64
 * and LMUL=m1/m2/m4/m8.
 *
 * Encoding (OP-V, opcode=0x57, funct3=010 OPMVV):
 *   funct6[31:26] | vm[25] | vs2[24:20] | vs1[19:15] | 010 | vd[11:7] | 1010111
 *   vqdot.vv   (SS): funct6 = 0b101100 (0x2C) -> vm=1: 0xB2002057, vm=0: 0xB0002057
 *   vqdotu.vv  (UU): funct6 = 0b101000 (0x28) -> vm=1: 0xA2002057, vm=0: 0xA0002057
 *   vqdotsu.vv (SU): funct6 = 0b101010 (0x2A) -> vm=1: 0xAA002057, vm=0: 0xA8002057
 */
#ifndef __VQDOT_INTRINSICS_H__
#define __VQDOT_INTRINSICS_H__

#include <stdint.h>

#define VQDOT_ENC(base, vd, vs2, vs1) \
  ((uint32_t)(base) | (((uint32_t)(vd) & 31u) << 7) | \
   (((uint32_t)(vs1) & 31u) << 15) | (((uint32_t)(vs2) & 31u) << 20))

#define VQDOT_STR1(x) #x
#define VQDOT_STR(x)  VQDOT_STR1(x)

/* Unmasked (vm=1): vd += dot4(vs2, vs1) */
#define VQDOT_VV(vd, vs2, vs1) \
  __asm__ volatile (".word " VQDOT_STR(0xB2002057 + ((vd)<<7) + ((vs1)<<15) + ((vs2)<<20)) ::: "memory")

#define VQDOTU_VV(vd, vs2, vs1) \
  __asm__ volatile (".word " VQDOT_STR(0xA2002057 + ((vd)<<7) + ((vs1)<<15) + ((vs2)<<20)) ::: "memory")

#define VQDOTSU_VV(vd, vs2, vs1) \
  __asm__ volatile (".word " VQDOT_STR(0xAA002057 + ((vd)<<7) + ((vs1)<<15) + ((vs2)<<20)) ::: "memory")

/* Masked (vm=0, v0.t): active lanes where v0[i]==1 execute vd[i] += dot4(vs2[i], vs1[i]) */
#define VQDOT_VV_M(vd, vs2, vs1) \
  __asm__ volatile (".word " VQDOT_STR(0xB0002057 + ((vd)<<7) + ((vs1)<<15) + ((vs2)<<20)) ::: "memory")

#define VQDOTU_VV_M(vd, vs2, vs1) \
  __asm__ volatile (".word " VQDOT_STR(0xA0002057 + ((vd)<<7) + ((vs1)<<15) + ((vs2)<<20)) ::: "memory")

#define VQDOTSU_VV_M(vd, vs2, vs1) \
  __asm__ volatile (".word " VQDOT_STR(0xA8002057 + ((vd)<<7) + ((vs1)<<15) + ((vs2)<<20)) ::: "memory")

static inline void vqdot_enable_vs(void) {
  __asm__ volatile ("li t0, 0x600; csrs mstatus, t0" ::: "t0", "memory");
}

#endif /* __VQDOT_INTRINSICS_H__ */
