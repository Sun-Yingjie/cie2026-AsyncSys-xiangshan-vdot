# CIE2026 AsyncSys — TSMC 12nm FFC+ (20T SVT+LVT Multi-Vt) PPA & Signoff Synthesis
set lib_svt "/mnt/TSMC12_rw/12nm_dclib/tcbn12ffcplusbwp20p90cpd_100c"
set lib_lvt "/mnt/TSMC12_rw/12nm_dclib/tcbn12ffcplusbwp20p90cpdlvt_100c"
set search_path [list . /team/asc/sun.yingjie/Desktop/vdot/syn_modes /team/asc/sun.yingjie/Desktop/vdot/syn_shared /team/asc/sun.yingjie/Desktop/vdot/xs-env/XiangShan/build/rtl $lib_svt $lib_lvt]
set hdlin_enable_v2001_naming true

# Query NAND2 reference cell area in TSMC 12nm 20T SVT library
set target_library [list "${lib_svt}/tcbn12ffcplusbwp20p90cpdtt0p8v25c.db" "${lib_lvt}/tcbn12ffcplusbwp20p90cpdlvttt0p8v25c.db"]
set link_library [concat "*" $target_library]
read_db "${lib_svt}/tcbn12ffcplusbwp20p90cpdtt0p8v25c.db"
redirect nand2_ref.rpt {
  foreach c [get_lib_cells -quiet tcbn12ffcplusbwp20p90cpdtt0p8v25c/ND2D1*] {
    puts "REF_CELL [get_attribute $c full_name] area=[get_attribute $c area]"
  }
}

proc run_syn {corner svfiles top rpt period io_frac} {
  global lib_svt lib_lvt
  if {$corner eq "TT"} {
    set ::target_library [list "${lib_svt}/tcbn12ffcplusbwp20p90cpdtt0p8v25c.db" "${lib_lvt}/tcbn12ffcplusbwp20p90cpdlvttt0p8v25c.db"]
  } else {
    set ::target_library [list "${lib_svt}/tcbn12ffcplusbwp20p90cpdssgnp0p72v125c.db" "${lib_lvt}/tcbn12ffcplusbwp20p90cpdlvtssgnp0p72v125c.db"]
  }
  set ::link_library [concat "*" $::target_library]
  analyze -format sverilog -define SYNTHESIS $svfiles
  elaborate $top
  current_design $top
  link
  create_clock -name clk -period $period [get_ports clock]
  set_clock_uncertainty [expr {$period * 0.05}] [get_clocks clk]
  set_false_path -from [get_ports reset]
  set io_d [expr {$period * $io_frac}]
  set in_ports [remove_from_collection [all_inputs] [get_ports {clock reset}]]
  set_input_delay  $io_d -clock clk $in_ports
  set_output_delay $io_d -clock clk [all_outputs]
  compile_ultra -no_autoungroup
  report_area -hierarchy > ${rpt}.area.rpt
  report_timing -delay max -max_paths 3 > ${rpt}.timing.rpt
  report_power -hierarchy > ${rpt}.power.rpt
  puts "=== DONE_${rpt} ==="
  remove_design -all
}

set f_int4  "/team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot_int4.sv"
set f_int8  "/team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot_int8.sv"
set f_int16 "/team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot_int16.sv"
set f_orig  "/team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot64b_all.sv"
set f_shr   "/team/asc/sun.yingjie/Desktop/vdot/syn_shared/VDot64b_shared.sv"
set f_piped "/team/asc/sun.yingjie/Desktop/vdot/syn_shared/VDot64b_shared_piped.sv"

# 1. TT 0.8V 25C @ 2.0 GHz (0.50ns, 15% I/O delay = 0.075ns) — Kunminghu V2 Nominal Target
run_syn TT [list $f_int4]  VDot64b t12_tt_2g_int4   0.50 0.15
run_syn TT [list $f_int8]  VDot64b t12_tt_2g_int8   0.50 0.15
run_syn TT [list $f_int16] VDot64b t12_tt_2g_int16  0.50 0.15
run_syn TT [list $f_orig]  VDot64b t12_tt_2g_orig   0.50 0.15
run_syn TT [list $f_shr]   VDot64b t12_tt_2g_shr    0.50 0.15
run_syn TT [list $f_piped] VDot64b t12_tt_2g_piped  0.50 0.15

# 2. TT 0.8V 25C @ 3.0 GHz (0.333ns, 15% I/O delay = 0.050ns) — Kunminghu V2 Peak Target (Fmax Stress!)
run_syn TT [list $f_int8]  VDot64b t12_tt_3g_int8   0.333 0.15
run_syn TT [list $f_orig]  VDot64b t12_tt_3g_orig   0.333 0.15
run_syn TT [list $f_shr]   VDot64b t12_tt_3g_shr    0.333 0.15
run_syn TT [list $f_piped] VDot64b t12_tt_3g_piped  0.333 0.15

# 3. SS 0.72V 125C Worst-Case Signoff Corner @ 2.0 GHz (0.50ns, 15% I/O delay)
run_syn SS [list $f_orig]  VDot64b t12_ss_2g_orig   0.50 0.15
run_syn SS [list $f_piped] VDot64b t12_ss_2g_piped  0.50 0.15

quit
