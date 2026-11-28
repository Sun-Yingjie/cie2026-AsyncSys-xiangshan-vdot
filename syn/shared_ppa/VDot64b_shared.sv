// CIE2026 AsyncSys — Bit-Sliced Multi-Precision Shared Dot-Product Core (VDot64b_shared)
// Pin-for-pin compatible with VDot64b (SEW=16 INT4 / SEW=32 INT8 / SEW=64 INT16, 2-stage pipeline).
// Replaces 28 discrete multipliers (4x17x17 + 8x9x9 + 16x5x5) with 16 shared 9x9 signed
// bit-sliced multipliers + operand zero-gating for idle lanes in INT8 mode.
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

  // Unified 4 quads x 4 lanes = 16 shared 9x9 signed multipliers
  wire signed [8:0]  opA [0:3][0:3];
  wire signed [8:0]  opB [0:3][0:3];
  wire signed [17:0] prod [0:3][0:3];

  genvar q, p;
  generate
    for (q = 0; q < 4; q = q + 1) begin : gen_quad
      wire [15:0] a16 = io_vs1[16*q +: 16];
      wire [15:0] b16 = io_vs2[16*q +: 16];
      wire [7:0]  aL  = a16[7:0];
      wire [7:0]  aH  = a16[15:8];
      wire [7:0]  bL  = b16[7:0];
      wire [7:0]  bH  = b16[15:8];

      // p=0: INT16->(aL*bL), INT8->(aL*bL), INT4->(nibble0)
      assign opA[q][0] = isInt16 ? $signed({1'b0, aL}) :
                         isInt4  ? $signed({{5{vs1Sign & a16[3]}}, a16[3:0]}) :
                                   $signed({vs1Sign & aL[7], aL});
      assign opB[q][0] = isInt16 ? $signed({1'b0, bL}) :
                         isInt4  ? $signed({{5{vs2Sign & b16[3]}}, b16[3:0]}) :
                                   $signed({vs2Sign & bL[7], bL});

      // p=1: INT16->(aL*bH), INT8->(aH*bH), INT4->(nibble1)
      assign opA[q][1] = isInt16 ? $signed({1'b0, aL}) :
                         isInt4  ? $signed({{5{vs1Sign & a16[7]}}, a16[7:4]}) :
                                   $signed({vs1Sign & aH[7], aH});
      assign opB[q][1] = isInt16 ? $signed({vs2Sign & bH[7], bH}) :
                         isInt4  ? $signed({{5{vs2Sign & b16[7]}}, b16[7:4]}) :
                                   $signed({vs2Sign & bH[7], bH});

      // p=2: INT16->(aH*bL), INT4->(nibble2), INT8->zero-gated (power saving)
      assign opA[q][2] = isInt16 ? $signed({vs1Sign & aH[7], aH}) :
                         isInt4  ? $signed({{5{vs1Sign & a16[11]}}, a16[11:8]}) :
                                   9'sd0;
      assign opB[q][2] = isInt16 ? $signed({1'b0, bL}) :
                         isInt4  ? $signed({{5{vs2Sign & b16[11]}}, b16[11:8]}) :
                                   9'sd0;

      // p=3: INT16->(aH*bH), INT4->(nibble3), INT8->zero-gated (power saving)
      assign opA[q][3] = isInt16 ? $signed({vs1Sign & aH[7], aH}) :
                         isInt4  ? $signed({{5{vs1Sign & a16[15]}}, a16[15:12]}) :
                                   9'sd0;
      assign opB[q][3] = isInt16 ? $signed({vs2Sign & bH[7], bH}) :
                         isInt4  ? $signed({{5{vs2Sign & b16[15]}}, b16[15:12]}) :
                                   9'sd0;

      for (p = 0; p < 4; p = p + 1) begin : gen_mul
        assign prod[q][p] = opA[q][p] * opB[q][p];
      end
    end
  endgenerate

  // INT4: 4 x 16-bit lanes
  wire [15:0] pre4 [0:3];
  generate
    for (q = 0; q < 4; q = q + 1) begin : gen_red4
      wire [15:0] sum01 = prod[q][0][15:0] + prod[q][1][15:0];
      wire [15:0] sum23 = prod[q][2][15:0] + prod[q][3][15:0];
      assign pre4[q] = (sum01 + sum23) + io_oldVd[16*q +: 16];
    end
  endgenerate
  wire [63:0] pre4Bits = {pre4[3], pre4[2], pre4[1], pre4[0]};

  // INT8: 2 x 32-bit lanes (reuses prod[q][0] & prod[q][1])
  wire signed [31:0] p8_0 = {{14{prod[0][0][17]}}, prod[0][0]} + {{14{prod[0][1][17]}}, prod[0][1]};
  wire signed [31:0] p8_1 = {{14{prod[1][0][17]}}, prod[1][0]} + {{14{prod[1][1][17]}}, prod[1][1]};
  wire signed [31:0] p8_2 = {{14{prod[2][0][17]}}, prod[2][0]} + {{14{prod[2][1][17]}}, prod[2][1]};
  wire signed [31:0] p8_3 = {{14{prod[3][0][17]}}, prod[3][0]} + {{14{prod[3][1][17]}}, prod[3][1]};
  wire [31:0] pre8_lo = $unsigned(p8_0 + p8_1) + io_oldVd[31:0];
  wire [31:0] pre8_hi = $unsigned(p8_2 + p8_3) + io_oldVd[63:32];
  wire [63:0] pre8Bits = {pre8_hi, pre8_lo};

  // INT16: 1 x 64-bit lane (recombines 4 bit-sliced 9x9 products per 16x16 mul)
  wire signed [35:0] prod16 [0:3];
  generate
    for (q = 0; q < 4; q = q + 1) begin : gen_red16
      wire signed [18:0] mid_sum = {prod[q][1][17], prod[q][1]} + {prod[q][2][17], prod[q][2]};
      wire signed [35:0] s_hh = {{2{prod[q][3][17]}}, prod[q][3], 16'b0};
      wire signed [35:0] s_md = {{9{mid_sum[18]}},    mid_sum,    8'b0};
      wire signed [35:0] s_ll = {{18{prod[q][0][17]}}, prod[q][0]};
      assign prod16[q] = s_hh + s_md + s_ll;
    end
  endgenerate
  wire signed [37:0] sum16_01 = {{2{prod16[0][35]}}, prod16[0]} + {{2{prod16[1][35]}}, prod16[1]};
  wire signed [37:0] sum16_23 = {{2{prod16[2][35]}}, prod16[2]} + {{2{prod16[3][35]}}, prod16[3]};
  wire signed [38:0] dot16    = {sum16_01[37], sum16_01} + {sum16_23[37], sum16_23};
  wire [63:0] pre16Bits       = {{25{dot16[38]}}, dot16} + io_oldVd;

  wire [63:0] pre = isInt16 ? pre16Bits : (isInt4 ? pre4Bits : pre8Bits);

  // Identical 2-stage gated pipeline (129 sequential cells, CertainLatency(2))
  reg        fireS1_last_r;
  reg [63:0] s1;
  reg [63:0] s2;
  always @(posedge clock or posedge reset) begin
    if (reset)
      fireS1_last_r <= 1'b0;
    else if (io_fire | fireS1_last_r)
      fireS1_last_r <= io_fire;
  end
  always @(posedge clock) begin
    if (io_fire)       s1 <= pre;
    if (fireS1_last_r) s2 <= s1;
  end
  assign io_vd = s2;
endmodule
