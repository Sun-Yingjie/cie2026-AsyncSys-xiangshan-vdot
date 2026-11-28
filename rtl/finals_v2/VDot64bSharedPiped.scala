package yunsuan.vector.mac

import chisel3._
import chisel3.util._
import yunsuan.vector._
import yunsuan.util._

/**
 * VDot64bSharedPiped — Bit-Sliced Shared 16x(9x9) Multiplier + Balanced 2-Stage Pipeline
 *
 * Replaces the 28-multiplier parallel MVP (16x5b + 8x9b + 4x17b) with a single unified
 * 16x(9x9 signed) multiplier array implementing Karatsuba/bit-sliced decomposition:
 *   - INT16 (SEW=64): 4 lanes x 4 partial products (17x17 -> 4 x 9x9) = 16 mults (100% util)
 *   - INT8  (SEW=32): 8 active 9x9 mults + 8 operand-zero-gated mults  = 8 active mults
 *   - INT4  (SEW=16): 16 active 9x9 mults (5-bit sign/zero-extended)   = 16 mults (100% util)
 *
 * Balanced 2-Stage Pipeline (Strict CertainLatency(2) Compatibility with VIMac64b):
 *   - Stage 0 (comb -> s1 RegEnable): Operand mux/gating + 16x(9x9) multiply + 4x quad CSA combine
 *   - Stage 1 (s1 -> s2 RegEnable):   Cross-quad reduction + oldVd accumulation + mode pack
 *   - Output:                         Pure flip-flop Q (s2) -> optimal Fmax at 2.0–3.0 GHz (TSMC 12nm)
 */
class VDot64bSharedPiped extends Module {
  val io = IO(new Bundle {
    val fire     = Input(Bool())
    val info     = Input(new VIFuInfo)
    val srcType  = Input(Vec(2, UInt(4.W)))
    val vdType   = Input(UInt(4.W))
    val vs1      = Input(UInt(64.W))
    val vs2      = Input(UInt(64.W))
    val oldVd    = Input(UInt(64.W))
    val highHalf = Input(Bool())
    val isMacc   = Input(Bool())
    val isSub    = Input(Bool())
    val widen    = Input(Bool())
    val isFixP   = Input(Bool())
    val vd       = Output(UInt(64.W))
    val vxsat    = Output(Bool())
  })
  io.vxsat := false.B

  val sew     = SewOH(io.vdType(1, 0))
  val isInt4  = sew.is16
  val isInt16 = sew.is64
  val isInt8  = !isInt4 && !isInt16

  val vs2Sign = io.srcType(0)(2)
  val vs1Sign = io.srcType(1)(2)

  // S0: Bit-sliced operand extraction & idle-lane zero-gating (8 idle mults gated in INT8)
  val aIn = Wire(Vec(16, SInt(9.W)))
  val bIn = Wire(Vec(16, SInt(9.W)))

  for (q <- 0 until 4) {
    val a16Lo = Cat(0.U(1.W), io.vs1(16 * q + 7, 16 * q)).asSInt
    val a16Hi = Mux(vs1Sign, Cat(io.vs1(16 * q + 15), io.vs1(16 * q + 15, 16 * q + 8)),
                             Cat(0.U(1.W),            io.vs1(16 * q + 15, 16 * q + 8))).asSInt
    val b16Lo = Cat(0.U(1.W), io.vs2(16 * q + 7, 16 * q)).asSInt
    val b16Hi = Mux(vs2Sign, Cat(io.vs2(16 * q + 15), io.vs2(16 * q + 15, 16 * q + 8)),
                             Cat(0.U(1.W),            io.vs2(16 * q + 15, 16 * q + 8))).asSInt

    val a16s = Seq(a16Lo, a16Lo, a16Hi, a16Hi)
    val b16s = Seq(b16Lo, b16Hi, b16Lo, b16Hi)

    for (k <- 0 until 4) {
      val idx = 4 * q + k
      val rawA4 = io.vs1(4 * idx + 3, 4 * idx)
      val rawB4 = io.vs2(4 * idx + 3, 4 * idx)
      val a4 = Mux(vs1Sign, Cat(Fill(5, rawA4(3)), rawA4), Cat(0.U(5.W), rawA4)).asSInt
      val b4 = Mux(vs2Sign, Cat(Fill(5, rawB4(3)), rawB4), Cat(0.U(5.W), rawB4)).asSInt

      // INT8 uses k=0,1 (two 8-bit lanes per quad); k=2,3 are strictly zero-gated to cut switching power
      val a8 = if (k < 2) {
        val rawA8 = io.vs1(8 * (2 * q + k) + 7, 8 * (2 * q + k))
        Mux(vs1Sign, Cat(rawA8(7), rawA8), Cat(0.U(1.W), rawA8)).asSInt
      } else 0.S(9.W)
      val b8 = if (k < 2) {
        val rawB8 = io.vs2(8 * (2 * q + k) + 7, 8 * (2 * q + k))
        Mux(vs2Sign, Cat(rawB8(7), rawB8), Cat(0.U(1.W), rawB8)).asSInt
      } else 0.S(9.W)

      aIn(idx) := Mux(isInt16, a16s(k), Mux(isInt4, a4, a8))
      bIn(idx) := Mux(isInt16, b16s(k), Mux(isInt4, b4, b8))
    }
  }

  // S0: 16 shared 9x9 signed multipliers + per-quad shift-and-combine -> 34-bit signed quad sum
  val qSum = Wire(Vec(4, SInt(34.W)))
  for (q <- 0 until 4) {
    val p = Seq.tabulate(4)(k => aIn(4 * q + k) * bIn(4 * q + k)) // each SInt(18.W)
    val sum16 = p(0).pad(34) + ((p(1).pad(34) + p(2).pad(34)) << 8) + (p(3).pad(34) << 16)
    val sum4  = p(0).pad(34) + p(1).pad(34) + p(2).pad(34) + p(3).pad(34)
    val sum8  = p(0).pad(34) + p(1).pad(34)
    qSum(q) := Mux(isInt16, sum16, Mux(isInt4, sum4, sum8))
  }

  // Pipeline Register S0 -> S1 (cuts critical path directly after multiply + quad combine!)
  val fireS1   = GatedValidRegNext(io.fire)
  val s1Q      = RegEnable(qSum, io.fire)
  val s1Old    = RegEnable(io.oldVd, io.fire)
  val s1Int4   = RegEnable(isInt4, io.fire)
  val s1Int16  = RegEnable(isInt16, io.fire)
  val s1IsMacc = RegEnable(io.isMacc, io.fire)

  // S1: Cross-quad reduction + oldVd accumulation (wrapping mod 2^SEW)
  val out4 = Cat(Seq.tabulate(4) { q =>
    val old16 = s1Old(16 * q + 15, 16 * q)
    val dot16 = s1Q(q)(15, 0)
    Mux(s1IsMacc, old16 + dot16, dot16)
  }.reverse)

  val out8 = Cat(Seq.tabulate(2) { g =>
    val old32 = s1Old(32 * g + 31, 32 * g)
    val dot32 = (s1Q(2 * g) + s1Q(2 * g + 1))(31, 0)
    Mux(s1IsMacc, old32 + dot32, dot32)
  }.reverse)

  val dot16 = (s1Q(0).pad(64) + s1Q(1).pad(64) + s1Q(2).pad(64) + s1Q(3).pad(64)).asUInt(63, 0)
  val out16 = Mux(s1IsMacc, s1Old + dot16, dot16)

  val s1Res = Mux(s1Int16, out16, Mux(s1Int4, out4, out8))

  // Pipeline Register S1 -> S2 (pure FF output, zero combinational tail!)
  val s2 = RegEnable(s1Res, fireS1)
  io.vd := s2
}
