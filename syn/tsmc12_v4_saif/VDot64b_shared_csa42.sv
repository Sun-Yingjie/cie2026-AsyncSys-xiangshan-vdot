// CIE2026 AsyncSys — V4b Explicit 4:2 Carry-Save Redundant Pipeline Dot-Product Core (VDot64b_shared_csa)
// Mirrors XiangShan native VIMac64b wallaceOut_mid_reg philosophy:
//   S0: 16 shared 9x9 multipliers + unified 4:2 Carry-Save Compressor (2 FA levels, ZERO carry propagation!)
//       -> registers s1_sum[0:3], s1_carry[0:3] (34-bit carry-save redundant representation)
//   S1: Cross-quad CSA reduction + oldVd accumulation + single final CPA -> s2
module VDot64b(
  input         clock,
  input         reset,
  input         io_fire,
  input  [3:0]  io_srcType_0,
  input  [3:0]  io_srcType_1,
  input  [3:0]  io_vdType,
  input  [63:0] io_vs1,
  input  [63:0] io_vs2,
  input  [63:0] io_oldVd,
  output [63:0] io_vd
);
  wire isInt4  = (io_vdType[1:0] == 2'b01);
  wire isInt16 = (io_vdType[1:0] == 2'b11);
  wire vs2Sign = io_srcType_0[2];
  wire vs1Sign = io_srcType_1[2];

  wire signed [8:0]  opA  [0:3][0:3];
  wire signed [8:0]  opB  [0:3][0:3];
  wire signed [16:0] prod [0:3][0:3];
  wire [33:0] csa_sum_s0   [0:3];
  wire [33:0] csa_carry_s0 [0:3];

  genvar q, p;
  generate
    for (q = 0; q < 4; q = q + 1) begin : gen_quad
      wire [15:0] a16 = io_vs1[16*q +: 16];
      wire [15:0] b16 = io_vs2[16*q +: 16];
      wire [7:0]  aL  = a16[7:0];
      wire [7:0]  aH  = a16[15:8];
      wire [7:0]  bL  = b16[7:0];
      wire [7:0]  bH  = b16[15:8];

      assign opA[q][0] = isInt16 ? $signed({1'b0, aL}) :
                         isInt4  ? $signed({{5{vs1Sign & a16[3]}}, a16[3:0]}) :
                                   $signed({vs1Sign & aL[7], aL});
      assign opB[q][0] = isInt16 ? $signed({1'b0, bL}) :
                         isInt4  ? $signed({{5{vs2Sign & b16[3]}}, b16[3:0]}) :
                                   $signed({vs2Sign & bL[7], bL});

      assign opA[q][1] = isInt16 ? $signed({1'b0, aL}) :
                         isInt4  ? $signed({{5{vs1Sign & a16[7]}}, a16[7:4]}) :
                                   $signed({vs1Sign & aH[7], aH});
      assign opB[q][1] = isInt16 ? $signed({vs2Sign & bH[7], bH}) :
                         isInt4  ? $signed({{5{vs2Sign & b16[7]}}, b16[7:4]}) :
                                   $signed({vs2Sign & bH[7], bH});

      assign opA[q][2] = isInt16 ? $signed({vs1Sign & aH[7], aH}) :
                         isInt4  ? $signed({{5{vs1Sign & a16[11]}}, a16[11:8]}) :
                                   9'sd0;
      assign opB[q][2] = isInt16 ? $signed({1'b0, bL}) :
                         isInt4  ? $signed({{5{vs2Sign & b16[11]}}, b16[11:8]}) :
                                   9'sd0;

      assign opA[q][3] = isInt16 ? $signed({vs1Sign & aH[7], aH}) :
                         isInt4  ? $signed({{5{vs1Sign & a16[15]}}, a16[15:12]}) :
                                   9'sd0;
      assign opB[q][3] = isInt16 ? $signed({vs2Sign & bH[7], bH}) :
                         isInt4  ? $signed({{5{vs2Sign & b16[15]}}, b16[15:12]}) :
                                   9'sd0;

      for (p = 0; p < 4; p = p + 1) begin : gen_mul
        wire signed [17:0] full_p = opA[q][p] * opB[q][p];
        assign prod[q][p] = full_p[16:0];
      end

      // Unified mode-aligned 4 operands (in INT8, prod[2]=prod[3]=0 via operand zero-gating!)
      wire [33:0] t0 = {{17{prod[q][0][16]}}, prod[q][0]};
      wire [33:0] t1 = isInt16 ? {{9{prod[q][1][16]}},  prod[q][1], 8'b0}  : {{17{prod[q][1][16]}}, prod[q][1]};
      wire [33:0] t2 = isInt16 ? {{9{prod[q][2][16]}},  prod[q][2], 8'b0}  : {{17{prod[q][2][16]}}, prod[q][2]};
      wire [33:0] t3 = isInt16 ? {{1{prod[q][3][16]}},  prod[q][3], 16'b0} : {{17{prod[q][3][16]}}, prod[q][3]};

      // Explicit 4:2 Carry-Save Compressor (2 levels of 3:2 CSA, ZERO carry-propagate chain!)
      wire [33:0] s_a = t0 ^ t1 ^ t2;
      wire [33:0] c_a = ((t0 & t1) | (t1 & t2) | (t0 & t2)) << 1;
      assign csa_sum_s0[q]   = s_a ^ c_a ^ t3;
      assign csa_carry_s0[q] = ((s_a & c_a) | (c_a & t3) | (s_a & t3)) << 1;
    end
  endgenerate

  // ===== S1 Carry-Save Redundant Pipeline Registers =====
  reg        fireS1_last_r;
  reg [33:0] s1_sum   [0:3];
  reg [33:0] s1_carry [0:3];
  reg [63:0] s1_oldVd;
  reg        s1_isInt4;
  reg        s1_isInt16;

  always @(posedge clock or posedge reset) begin
    if (reset)
      fireS1_last_r <= 1'b0;
    else if (io_fire | fireS1_last_r)
      fireS1_last_r <= io_fire;
  end

  integer iq;
  always @(posedge clock) begin
    if (io_fire) begin
      for (iq = 0; iq < 4; iq = iq + 1) begin
        s1_sum[iq]   <= csa_sum_s0[iq];
        s1_carry[iq] <= csa_carry_s0[iq];
      end
      s1_oldVd   <= io_oldVd;
      s1_isInt4  <= isInt4;
      s1_isInt16 <= isInt16;
    end
  end

  // ===== Stage 1: Resolve Carry-Save + Cross-Quad Reduction + oldVd Accumulation =====
  wire [15:0] res4_0 = s1_sum[0][15:0] + s1_carry[0][15:0] + s1_oldVd[15:0];
  wire [15:0] res4_1 = s1_sum[1][15:0] + s1_carry[1][15:0] + s1_oldVd[31:16];
  wire [15:0] res4_2 = s1_sum[2][15:0] + s1_carry[2][15:0] + s1_oldVd[47:32];
  wire [15:0] res4_3 = s1_sum[3][15:0] + s1_carry[3][15:0] + s1_oldVd[63:48];
  wire [63:0] res4Bits = {res4_3, res4_2, res4_1, res4_0};

  wire [31:0] res8_lo = s1_sum[0][31:0] + s1_carry[0][31:0] + s1_sum[1][31:0] + s1_carry[1][31:0] + s1_oldVd[31:0];
  wire [31:0] res8_hi = s1_sum[2][31:0] + s1_carry[2][31:0] + s1_sum[3][31:0] + s1_carry[3][31:0] + s1_oldVd[63:32];
  wire [63:0] res8Bits = {res8_hi, res8_lo};

  // Sign-extend sum & carry cleanly before cross-quad INT16 reduction:
  // Note: 34-bit 2s-complement sum_q + carry_q (mod 2^34) equals exact signed 34-bit prod16!
  // Watch out: bit 33 of (sum + carry) is the true sign bit of prod16, NOT individual sign bits of sum & carry!
  // Let us verify via 34-bit modular add per quad OR preserve 36-bit CSA width so bit 35..34 absorb overflow!
  wire signed [33:0] q0_16 = s1_sum[0] + s1_carry[0];
  wire signed [33:0] q1_16 = s1_sum[1] + s1_carry[1];
  wire signed [33:0] q2_16 = s1_sum[2] + s1_carry[2];
  wire signed [33:0] q3_16 = s1_sum[3] + s1_carry[3];
  wire [63:0] res16Bits = {{30{q0_16[33]}}, q0_16} + {{30{q1_16[33]}}, q1_16}
                        + {{30{q2_16[33]}}, q2_16} + {{30{q3_16[33]}}, q3_16}
                        + s1_oldVd;

  wire [63:0] s2_next = s1_isInt16 ? res16Bits : (s1_isInt4 ? res4Bits : res8Bits);

  reg [63:0] s2;
  always @(posedge clock) begin
    if (fireS1_last_r)
      s2 <= s2_next;
  end
  assign io_vd = s2;
endmodule
