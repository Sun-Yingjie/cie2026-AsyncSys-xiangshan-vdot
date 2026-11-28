// CIE2026 AsyncSys — Balanced 2-Stage Bit-Sliced Shared Dot-Product Core (VDot64b_shared_piped)
// Pin-for-pin & cycle-for-cycle (CertainLatency(2)) identical to VDot64b.
// Key microarchitecture improvements over v1 VDot64b:
//   1) Bit-sliced multiplier sharing: 16 shared 9x9 signed multipliers replace 28 separate
//      multipliers (4x17x17 + 8x9x9 + 16x5x5), with operand zero-gating for idle INT8 lanes.
//   2) True balanced 2-stage pipeline:
//        Stage 0 (S0->S1): 16x(9x9) multiply + per-quad local partial-product combine -> s1_q[0:3]
//        Stage 1 (S1->S2): cross-quad reduction + oldVd accumulation + SEW mux -> s2 (pure FF output)
//      Eliminates v1's unbalanced 100%-S0 / 0%-S1 bottleneck while preserving exact 2-cycle latency.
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

  // ===== Stage 0: 16 Shared 9x9 Multipliers + Per-Quad Local Combine =====
  wire signed [8:0]  opA [0:3][0:3];
  wire signed [8:0]  opB [0:3][0:3];
  wire signed [17:0] prod [0:3][0:3];
  wire signed [33:0] q_val_s0 [0:3];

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
        assign prod[q][p] = opA[q][p] * opB[q][p];
      end

      // Per-quad local combination (no cross-quad carry, no 64-bit oldVd carry in S0)
      wire signed [18:0] p01     = {prod[q][0][17], prod[q][0]} + {prod[q][1][17], prod[q][1]};
      wire signed [18:0] p23     = {prod[q][2][17], prod[q][2]} + {prod[q][3][17], prod[q][3]};
      wire signed [19:0] sum4_q  = {p01[18], p01} + {p23[18], p23};

      wire signed [18:0] mid16   = {prod[q][1][17], prod[q][1]} + {prod[q][2][17], prod[q][2]};
      wire signed [33:0] s_hh    = {prod[q][3][17:0], 16'b0};
      wire signed [33:0] s_md    = {{7{mid16[18]}},    mid16, 8'b0};
      wire signed [33:0] s_ll    = {{16{prod[q][0][17]}}, prod[q][0]};
      wire signed [33:0] prod16  = s_hh + s_md + s_ll;

      assign q_val_s0[q] = isInt16 ? prod16 :
                           isInt4  ? {{14{sum4_q[19]}}, sum4_q} :
                                     {{15{p01[18]}}, p01};
    end
  endgenerate

  // ===== S1 Pipeline Registers =====
  reg        fireS1_last_r;
  reg signed [33:0] s1_q [0:3];
  reg [63:0] s1_oldVd;
  reg        s1_isInt4;
  reg        s1_isInt16;

  always @(posedge clock or posedge reset) begin
    if (reset)
      fireS1_last_r <= 1'b0;
    else if (io_fire | fireS1_last_r)
      fireS1_last_r <= io_fire;
  end

  always @(posedge clock) begin
    if (io_fire) begin
      s1_q[0]    <= q_val_s0[0];
      s1_q[1]    <= q_val_s0[1];
      s1_q[2]    <= q_val_s0[2];
      s1_q[3]    <= q_val_s0[3];
      s1_oldVd   <= io_oldVd;
      s1_isInt4  <= isInt4;
      s1_isInt16 <= isInt16;
    end
  end

  // ===== Stage 1: Cross-Quad Reduction + oldVd Accumulation + Mode Mux =====
  wire [15:0] res4_0 = s1_q[0][15:0] + s1_oldVd[15:0];
  wire [15:0] res4_1 = s1_q[1][15:0] + s1_oldVd[31:16];
  wire [15:0] res4_2 = s1_q[2][15:0] + s1_oldVd[47:32];
  wire [15:0] res4_3 = s1_q[3][15:0] + s1_oldVd[63:48];
  wire [63:0] res4Bits = {res4_3, res4_2, res4_1, res4_0};

  wire [31:0] res8_lo = s1_q[0][31:0] + s1_q[1][31:0] + s1_oldVd[31:0];
  wire [31:0] res8_hi = s1_q[2][31:0] + s1_q[3][31:0] + s1_oldVd[63:32];
  wire [63:0] res8Bits = {res8_hi, res8_lo};

  wire signed [35:0] s16_01 = {{2{s1_q[0][33]}}, s1_q[0]} + {{2{s1_q[1][33]}}, s1_q[1]};
  wire signed [35:0] s16_23 = {{2{s1_q[2][33]}}, s1_q[2]} + {{2{s1_q[3][33]}}, s1_q[3]};
  wire signed [36:0] dot16  = {s16_01[35], s16_01} + {s16_23[35], s16_23};
  wire [63:0] res16Bits     = {{27{dot16[36]}}, dot16} + s1_oldVd;

  wire [63:0] s2_next = s1_isInt16 ? res16Bits : (s1_isInt4 ? res4Bits : res8Bits);

  // ===== S2 Output Register (Pure FF output) =====
  reg [63:0] s2;
  always @(posedge clock) begin
    if (fireS1_last_r)
      s2 <= s2_next;
  end
  assign io_vd = s2;
endmodule
