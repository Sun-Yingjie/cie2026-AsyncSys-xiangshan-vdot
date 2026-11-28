`timescale 1ns/1ps
module tb_saif;
  reg clock = 0;
  reg reset = 1;
  reg io_fire = 0;
  reg [3:0] io_srcType_0 = 4'b0100, io_srcType_1 = 4'b0100, io_vdType = 4'b0110;
  reg [63:0] io_vs1 = 0, io_vs2 = 0, io_oldVd = 0;
  wire [63:0] io_vd;

  VDot64b u_dut (
    .clock(clock), .reset(reset), .io_fire(io_fire),
    .io_srcType_0(io_srcType_0), .io_srcType_1(io_srcType_1), .io_vdType(io_vdType),
    .io_vs1(io_vs1), .io_vs2(io_vs2), .io_oldVd(io_oldVd), .io_vd(io_vd)
  );

  always #0.25 clock = ~clock; // 2.0 GHz (0.50 ns period)

  integer i, mode, seed;
  initial begin
    if (!$value$plusargs("MODE=%d", mode)) mode = 2; // 1=INT4, 2=INT8, 3=INT16, 0=IDLE_GATED
    seed = 32'h20261129 + mode * 17;
    $dumpfile("act.vcd");
    $dumpvars(0, u_dut);
    repeat(4) @(posedge clock);
    reset = 0;
    for (i = 0; i < 600; i = i + 1) begin
      @(negedge clock);
      if (mode == 0) begin
        // Non-vdot cycle with operand zero-gating (fire=0, operands=0)
        io_fire = 1'b0;
        io_vdType = 4'b0110;
        io_vs1 = 64'd0; io_vs2 = 64'd0; io_oldVd = 64'd0;
      end else begin
        io_fire = 1'b1;
        io_vdType = (mode == 1) ? 4'b0101 : ((mode == 3) ? 4'b0111 : 4'b0110);
        io_srcType_0 = (mode == 1) ? 4'b0101 : ((mode == 3) ? 4'b0111 : 4'b0110);
        io_srcType_1 = io_srcType_0;
        io_vs1   = {$random(seed), $random(seed)};
        io_vs2   = {$random(seed), $random(seed)};
        io_oldVd = {$random(seed), $random(seed)};
      end
    end
    @(posedge clock);
    $finish;
  end
endmodule
