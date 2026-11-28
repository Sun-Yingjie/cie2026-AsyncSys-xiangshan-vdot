`timescale 1ns/1ps
module tb_equiv;
  reg clock = 0;
  reg reset = 1;
  reg io_fire = 0;
  reg [3:0] io_srcType_0 = 0, io_srcType_1 = 0, io_vdType = 2;
  reg [63:0] io_vs1 = 0, io_vs2 = 0, io_oldVd = 0;
  wire [63:0] vd_ref, vd_shr;

  always #5 clock = ~clock;

  VDot64b_ref u_ref (
    .clock(clock), .reset(reset), .io_fire(io_fire),
    .io_srcType_0(io_srcType_0), .io_srcType_1(io_srcType_1), .io_vdType(io_vdType),
    .io_vs1(io_vs1), .io_vs2(io_vs2), .io_oldVd(io_oldVd), .io_vd(vd_ref)
  );
  VDot64b u_shr (
    .clock(clock), .reset(reset), .io_fire(io_fire),
    .io_srcType_0(io_srcType_0), .io_srcType_1(io_srcType_1), .io_vdType(io_vdType),
    .io_vs1(io_vs1), .io_vs2(io_vs2), .io_oldVd(io_oldVd), .io_vd(vd_shr)
  );

  integer i, m, s, ci, cj, errs;
  reg [63:0] corners [0:7];
  reg [63:0] rng = 64'h2026_1129_CAFE_BABE;
  function [63:0] nxt_rng(input [63:0] x);
    nxt_rng = {x[62:0], x[63] ^ x[62] ^ x[60] ^ x[59]};
  endfunction

  initial begin
    $display("START tb_equiv2");
    errs = 0;
    corners[0] = 64'h0000_0000_0000_0000;
    corners[1] = 64'hFFFF_FFFF_FFFF_FFFF;
    corners[2] = 64'h8000_8000_8000_8000;
    corners[3] = 64'h7FFF_7FFF_7FFF_7FFF;
    corners[4] = 64'h8080_8080_8080_8080;
    corners[5] = 64'h7F7F_7F7F_7F7F_7F7F;
    corners[6] = 64'h8888_8888_8888_8888;
    corners[7] = 64'h7777_7777_7777_7777;

    repeat(3) @(posedge clock);
    reset = 0;
    @(negedge clock);

    for (m = 1; m <= 3; m = m + 1) begin
      for (s = 0; s < 4; s = s + 1) begin
        for (ci = 0; ci < 8; ci = ci + 1) begin
          for (cj = 0; cj < 8; cj = cj + 1) begin
            io_fire = 1;
            io_srcType_0 = {1'b0, s[0], 2'b0};
            io_srcType_1 = {1'b0, s[1], 2'b0};
            io_vdType    = m[3:0];
            io_vs1       = corners[ci];
            io_vs2       = corners[cj];
            io_oldVd     = corners[(ci+cj)&7];
            @(posedge clock); @(negedge clock);
            io_fire = 0;
            @(posedge clock); #1;
            if (vd_ref !== vd_shr) begin
              $display("CORNER MISMATCH m=%0d s=%0d a=%h b=%h o=%h ref=%h shr=%h",
                       m, s, io_vs1, io_vs2, io_oldVd, vd_ref, vd_shr);
              errs = errs + 1;
              if (errs >= 5) $fatal(1, "FAIL");
            end
            @(negedge clock);
          end
        end
      end
    end
    $display("CORNERS DONE errs=%0d", errs);

    for (i = 0; i < 20000; i = i + 1) begin
      io_fire = 1;
      rng = nxt_rng(rng); io_vs1 = rng;
      rng = nxt_rng(rng); io_vs2 = rng;
      rng = nxt_rng(rng); io_oldVd = rng;
      io_srcType_0 = {1'b0, rng[0], 2'b0};
      io_srcType_1 = {1'b0, rng[1], 2'b0};
      io_vdType    = (i % 3) + 1;
      @(posedge clock); #1;
      if (i >= 2 && vd_ref !== vd_shr) begin
        $display("RAND MISMATCH i=%0d ref=%h shr=%h", i, vd_ref, vd_shr);
        errs = errs + 1;
        if (errs >= 5) $fatal(1, "FAIL");
      end
      @(negedge clock);
    end
    $display("EQUIV_PASS: 20768 vectors, errs=%0d", errs);
    if (errs != 0) $fatal(1, "FAIL");
    $finish;
  end
endmodule
