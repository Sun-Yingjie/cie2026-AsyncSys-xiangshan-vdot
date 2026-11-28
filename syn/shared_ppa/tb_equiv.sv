`timescale 1ns/1ps
module tb_equiv;
  reg clock = 0;
  reg reset = 1;
  reg io_fire = 0;
  reg [3:0] io_srcType_0, io_srcType_1, io_vdType;
  reg [63:0] io_vs1, io_vs2, io_oldVd;
  wire [63:0] vd_ref, vd_shr;

  always #1 clock = ~clock;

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

  integer i, errs;
  reg [63:0] corners [0:7];

  task automatic run_vec(input [3:0] s0, input [3:0] s1, input [3:0] vdt,
                         input [63:0] a, input [63:0] b, input [63:0] o);
    begin
      @(negedge clock);
      io_fire = 1; io_srcType_0 = s0; io_srcType_1 = s1; io_vdType = vdt;
      io_vs1 = a; io_vs2 = b; io_oldVd = o;
      @(posedge clock);
      @(negedge clock);
      io_fire = 0;
      @(posedge clock);
      #0.2;
      if (vd_ref !== vd_shr) begin
        $display("MISMATCH! vdt=%h s0=%h s1=%h a=%h b=%h o=%h ref=%h shr=%h",
                 vdt, s0, s1, a, b, o, vd_ref, vd_shr);
        errs = errs + 1;
        if (errs >= 10) $fatal(1, "Too many mismatches");
      end
    end
  endtask

  initial begin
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

    for (int m = 1; m <= 3; m++) begin
      for (int s = 0; s < 4; s++) begin
        for (int ci = 0; ci < 8; ci++) begin
          for (int cj = 0; cj < 8; cj++) begin
            run_vec({1'b0, s[0], 2'b0}, {1'b0, s[1], 2'b0}, m[3:0],
                    corners[ci], corners[cj], corners[(ci+cj)&7]);
          end
        end
      end
    end

    for (i = 0; i < 100000; i = i + 1) begin
      @(negedge clock);
      io_fire = 1;
      io_srcType_0 = {1'b0, $urandom() & 1, 2'b0};
      io_srcType_1 = {1'b0, $urandom() & 1, 2'b0};
      io_vdType    = ($urandom() % 3) + 1;
      io_vs1       = {$urandom(), $urandom()};
      io_vs2       = {$urandom(), $urandom()};
      io_oldVd     = {$urandom(), $urandom()};
      @(posedge clock);
      #0.2;
      if (i >= 2 && vd_ref !== vd_shr) begin
        $display("STREAM MISMATCH at i=%0d ref=%h shr=%h", i, vd_ref, vd_shr);
        errs = errs + 1;
        if (errs >= 10) $fatal(1, "Too many mismatches");
      end
    end

    $display("EQUIV_TEST_DONE: 100768 vectors, errs=%0d", errs);
    if (errs != 0) $fatal(1, "FAILED");
    $finish;
  end
endmodule
