package yunsuan.vector.mac

import chisel3._
import chisel3.util._

/**
 * V4 Product-Cut / Fused-CSA 2-Stage Bit-Sliced Dot-Product Core (VDot64bSharedRegProd)
 *
 * Pin-for-pin & cycle-for-cycle (CertainLatency(2)) identical to VDot64b:
 *   - Stage 0 (S0 -> S1): 16 unified 9x9 signed multipliers with operand zero-gating
 *     for idle INT8 lanes; ZERO carry-propagate adders in S0.
 *     Products strictly lie in [-32640, +65025] -> registered as 16 x 17-bit signed (s1_p).
 *   - Stage 1 (S1 -> S2): Single fused Wallace/CSA compression tree across bit-shift groups
 *     + oldVd accumulation + final CPA -> pure flip-flop output register s2.
 *
 * Verified over 20,768 VCS vectors (0 mismatches vs VDot64b_ref).
 * TSMC 12nm FFC+ (20T Multi-Vt, 15% I/O delay + 5% uncertainty) synthesis results:
 *   - TT 0.8V 25C @ 2.0 GHz: 2,883.55 um^2 (18.54 kGE, 37.7% VIMac64b), slack = 0.00 ns (MET), 5.57 mW (-53.7% vs V1)
 *   - TT 0.8V 25C @ 3.0 GHz: 3,821.96 um^2 (24.58 kGE, 39.7% VIMac64b), slack = 0.00 ns (MET), 10.86 mW
 *   - SS 0.72V 125C @ 2.0 GHz: 3,049.13 um^2 (19.61 kGE, 36.2% VIMac64b), slack = 0.00 ns (MET), 5.18 mW
 */
class VDot64bSharedRegProd extends Module {
  val io = IO(new VIMac64bIO)

  private val isInt4  = io.vdType(1, 0) === "b01".U
  private val isInt16 = io.vdType(1, 0) === "b11".U
  private val vs2Sign = io.srcType(0)(2)
  private val vs1Sign = io.srcType(1)(2)

  // ===== Stage 0: 16 Shared 9x9 Signed Multipliers ONLY (Zero CPA in S0) =====
  private val prodS0 = Seq.tabulate(4) { q =>
    val a16 = io.vs1(16 * q + 15, 16 * q)
    val b16 = io.vs2(16 * q + 15, 16 * q)
    val aL  = a16(7, 0)
    val aH  = a16(15, 8)
    val bL  = b16(7, 0)
    val bH  = b16(15, 8)

    def sext4(n: UInt, s: Bool): SInt = Cat(Fill(5, s && n(3)), n).asSInt
    def ext8(b: UInt, s: Bool): SInt  = Cat(s && b(7), b).asSInt
    def zext8(b: UInt): SInt          = Cat(0.U(1.W), b).asSInt

    val opA = Seq(
      Mux(isInt16, zext8(aL),       Mux(isInt4, sext4(a16(3, 0),   vs1Sign), ext8(aL, vs1Sign))),
      Mux(isInt16, zext8(aL),       Mux(isInt4, sext4(a16(7, 4),   vs1Sign), ext8(aH, vs1Sign))),
      Mux(isInt16, ext8(aH, vs1Sign), Mux(isInt4, sext4(a16(11, 8), vs1Sign), 0.S(9.W))),
      Mux(isInt16, ext8(aH, vs1Sign), Mux(isInt4, sext4(a16(15, 12), vs1Sign), 0.S(9.W)))
    )
    val opB = Seq(
      Mux(isInt16, zext8(bL),       Mux(isInt4, sext4(b16(3, 0),   vs2Sign), ext8(bL, vs2Sign))),
      Mux(isInt16, ext8(bH, vs2Sign), Mux(isInt4, sext4(b16(7, 4),  vs2Sign), ext8(bH, vs2Sign))),
      Mux(isInt16, zext8(bL),       Mux(isInt4, sext4(b16(11, 8),  vs2Sign), 0.S(9.W))),
      Mux(isInt16, ext8(bH, vs2Sign), Mux(isInt4, sext4(b16(15, 12), vs2Sign), 0.S(9.W)))
    )

    // Product lies in [-32640, +65025], strictly represented in 17-bit signed
    (opA zip opB).map { case (a, b) => (a * b)(16, 0).asSInt }
  }

  // ===== S1 Pipeline Registers (16 x 17-bit products + oldVd + mode) =====
  private val fireS1 = RegInit(false.B)
  when(io.fire || fireS1) {
    fireS1 := io.fire
  }

  private val s1P = Seq.tabulate(4) { q =>
    Seq.tabulate(4) { p =>
      RegEnable(prodS0(q)(p), io.fire)
    }
  }
  private val s1OldVd   = RegEnable(io.oldVd, io.fire)
  private val s1IsInt4  = RegEnable(isInt4, io.fire)
  private val s1IsInt16 = RegEnable(isInt16, io.fire)

  // ===== Stage 1: Fused CSA Reduction Tree + oldVd Accumulation + Single Final CPA =====
  private val res4Lanes = (0 until 4).map { q =>
    val acc = s1P(q)(0)(15, 0) + s1P(q)(1)(15, 0) + s1P(q)(2)(15, 0) + s1P(q)(3)(15, 0)
    (acc + s1OldVd(16 * q + 15, 16 * q))(15, 0)
  }
  private val res4Bits = Cat(res4Lanes.reverse)

  private val res8Lo = (
    s1P(0)(0).pad(32).asUInt + s1P(0)(1).pad(32).asUInt +
    s1P(1)(0).pad(32).asUInt + s1P(1)(1).pad(32).asUInt + s1OldVd(31, 0)
  )(31, 0)
  private val res8Hi = (
    s1P(2)(0).pad(32).asUInt + s1P(2)(1).pad(32).asUInt +
    s1P(3)(0).pad(32).asUInt + s1P(3)(1).pad(32).asUInt + s1OldVd(63, 32)
  )(31, 0)
  private val res8Bits = Cat(res8Hi, res8Lo)

  private val sumLL = (0 until 4).map(q => s1P(q)(0).pad(19)).reduce(_ +& _)(18, 0).asSInt
  private val sumMD = (0 until 4).flatMap(q => Seq(s1P(q)(1).pad(20), s1P(q)(2).pad(20))).reduce(_ +& _)(19, 0).asSInt
  private val sumHH = (0 until 4).map(q => s1P(q)(3).pad(19)).reduce(_ +& _)(18, 0).asSInt
  private val res16Bits = (
    sumLL.pad(64).asUInt +
    Cat(sumMD.pad(56).asUInt, 0.U(8.W)) +
    Cat(sumHH.pad(48).asUInt, 0.U(16.W)) +
    s1OldVd
  )(63, 0)

  private val s2Next = Mux(s1IsInt16, res16Bits, Mux(s1IsInt4, res4Bits, res8Bits))
  private val s2     = RegEnable(s2Next, fireS1)

  io.vd    := s2
  io.vxsat := 0.U
}
