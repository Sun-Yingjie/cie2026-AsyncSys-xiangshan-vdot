// CIE2026 AsyncSys — V4a Carry-Save / Product-Cut 2-Stage Bit-Sliced Dot-Product Core
// S0: 16 shared 9x9 signed multipliers (operand zero-gated for idle INT8 lanes) -> s1_p[0:3][0:3] (17b signed)
// S1: Single fused CSA/Wallace compression across shifted partial products + oldVd + final CPA -> s2
// Pin-for-pin & cycle-for-cycle (CertainLatency(2)) identical to VDot64b.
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

  // ===== Stage 0: 16 Shared 9x9 Multipliers ONLY (Zero Carry-Propagate Adders in S0!) =====
  // Range check: opA, opB in [-128, 255] => prod in [-32640, +65025], strictly fits in signed [16:0] ([-65536, +65535])
  wire signed [8:0]  opA  [0:3][0:3];
  wire signed [8:0]  opB  [0:3][0:3];
  wire signed [16:0] prod [0:3][0:3];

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
    end
  endgenerate

  // ===== S1 Pipeline Registers (16 x 17b products + oldVd + mode) =====
  reg        fireS1_last_r;
  reg signed [16:0] s1_p [0:3][0:3];
  reg [63:0] s1_oldVd;
  reg        s1_isInt4;
  reg        s1_isInt16;

  always @(posedge clock or posedge reset) begin
    if (reset)
      fireS1_last_r <= 1'b0;
    else if (io_fire | fireS1_last_r)
      fireS1_last_r <= io_fire;
  end

  integer iq, ip;
  always @(posedge clock) begin
    if (io_fire) begin
      for (iq = 0; iq < 4; iq = iq + 1)
        for (ip = 0; ip < 4; ip = ip + 1)
          s1_p[iq][ip] <= prod[iq][ip];
      s1_oldVd   <= io_oldVd;
      s1_isInt4  <= isInt4;
      s1_isInt16 <= isInt16;
    end
  end

  // ===== Stage 1: Fused CSA Compression Tree + Single Final CPA =====
  // INT4: 4 independent 16-bit lanes
  wire [15:0] res4_0 = s1_p[0][0][15:0] + s1_p[0][1][15:0] + s1_p[0][2][15:0] + s1_p[0][3][15:0] + s1_oldVd[15:0];
  wire [15:0] res4_1 = s1_p[1][0][15:0] + s1_p[1][1][15:0] + s1_p[1][2][15:0] + s1_p[1][3][15:0] + s1_oldVd[31:16];
  wire [15:0] res4_2 = s1_p[2][0][15:0] + s1_p[2][1][15:0] + s1_p[2][2][15:0] + s1_p[2][3][15:0] + s1_oldVd[47:32];
  wire [15:0] res4_3 = s1_p[3][0][15:0] + s1_p[3][1][15:0] + s1_p[3][2][15:0] + s1_p[3][3][15:0] + s1_oldVd[63:48];
  wire [63:0] res4Bits = {res4_3, res4_2, res4_1, res4_0};

  // INT8: 2 independent 32-bit lanes (s1_p[*][2..3] are zero-gated)
  wire [31:0] res8_lo = {{15{s1_p[0][0][16]}}, s1_p[0][0]} + {{15{s1_p[0][1][16]}}, s1_p[0][1]}
                      + {{15{s1_p[1][0][16]}}, s1_p[1][0]} + {{15{s1_p[1][1][16]}}, s1_p[1][1]}
                      + s1_oldVd[31:0];
  wire [31:0] res8_hi = {{15{s1_p[2][0][16]}}, s1_p[2][0]} + {{15{s1_p[2][1][16]}}, s1_p[2][1]}
                      + {{15{s1_p[3][0][16]}}, s1_p[3][0]} + {{15{s1_p[3][1][16]}}, s1_p[3][1]}
                      + s1_oldVd[63:32];
  wire [63:0] res8Bits = {res8_hi, res8_lo};

  // INT16: 1x 64-bit lane via fused multi-operand CSA + single 64-bit CPA
  // Group identical bit-shift weights first (DC merges all into a single Wallace CSA tree + 1 CPA)
  wire signed [18:0] sum_ll = {{2{s1_p[0][0][16]}}, s1_p[0][0]} + {{2{s1_p[1][0][16]}}, s1_p[1][0]}
                            + {{2{s1_p[2][0][16]}}, s1_p[2][0]} + {{2{s1_p[3][0][16]}}, s1_p[3][0]};
  wire signed [19:0] sum_md = {{3{s1_p[0][1][16]}}, s1_p[0][1]} + {{3{s1_p[0][2][16]}}, s1_p[0][2]}
                            + {{3{s1_p[1][1][16]}}, s1_p[1][1]} + {{3{s1_p[1][2][16]}}, s1_p[1][2]}
                            + {{3{s1_p[2][1][16]}}, s1_p[2][1]} + {{3{s1_p[2][2][16]}}, s1_p[2][2]}
                            + {{3{s1_p[3][1][16]}}, s1_p[3][1]} + {{3{s1_p[3][2][16]}}, s1_p[3][2]};
  wire signed [18:0] sum_hh = {{2{s1_p[0][3][16]}}, s1_p[0][3]} + {{2{s1_p[1][3][16]}}, s1_p[1][3]}
                            + {{2{s1_p[2][3][16]}}, s1_p[2][3]} + {{2{s1_p[3][3][16]}}, s1_p[3][3]};
  wire [63:0] res16Bits = {{45{sum_ll[18]}}, sum_ll}
                        + {{36{sum_md[19]}}, sum_md, 8'b0}
                        + {{29{sum_hh[18]}}, sum_hh, 16'b0}
                        + s1_oldVd;

  wire [63:0] s2_next = s1_isInt16 ? res16Bits : (s1_isInt4 ? res4Bits : res8Bits);

  reg [63:0] s2;
  always @(posedge clock) begin
    if (fireS1_last_r)
      s2 <= s2_next;
  end
  assign io_vd = s2;
endmodule
