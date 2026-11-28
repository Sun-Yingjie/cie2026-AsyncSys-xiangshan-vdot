set libdir "/mnt/shared/pdk/SMIC/0.18um/db"
set search_path ". /team/asc/sun.yingjie/Desktop/vdot/syn_modes $libdir"
set target_library "scc018ug_uhd_rvt_tt_v1p8_25c_ccs.db"
set link_library "* $target_library"
set hdlin_enable_v2001_naming true

proc syn_run {svfile rpt period io_delay} {
  analyze -format sverilog -define SYNTHESIS [list $svfile]
  elaborate VDot64b
  current_design VDot64b
  link
  create_clock -name clk -period $period [get_ports clock]
  set_clock_uncertainty 0.1 [get_clocks clk]
  set_false_path -from [get_ports reset]
  if {$io_delay > 0.0} {
    set in_ports [remove_from_collection [all_inputs] [get_ports {clock reset}]]
    set_input_delay  $io_delay -clock clk $in_ports
    set_output_delay $io_delay -clock clk [all_outputs]
  }
  compile_ultra -no_autoungroup
  report_area -hierarchy > ${rpt}.area.rpt
  report_timing -delay max -max_paths 3 > ${rpt}.timing.rpt
  report_power -hierarchy > ${rpt}.power.rpt
  puts "=== DONE_${rpt} ==="
  remove_design -all
}

# Part A: Unconstrained I/O (legacy apples-to-apples) + Power
syn_run /team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot_int4.sv   leg_int4       2.0 0.0
syn_run /team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot_int8.sv   leg_int8       2.0 0.0
syn_run /team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot_int16.sv  leg_int16      2.0 0.0
syn_run /team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot64b_all.sv leg_all_orig   2.0 0.0
syn_run VDot64b_shared.sv                                           leg_all_shr    2.0 0.0
syn_run VDot64b_shared_piped.sv                                     leg_all_piped  2.0 0.0

# Part B: REALISTIC I/O-constrained timing (set_input_delay=0.3ns, set_output_delay=0.3ns)
# Evaluates TRUE critical path of S0 (inputs->s1) and S1 (s1->s2) at 2.0ns (Fmax probe) & 4.0ns (250MHz)
syn_run /team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot_int8.sv   io_int8_2ns    2.0 0.3
syn_run /team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot64b_all.sv io_orig_2ns    2.0 0.3
syn_run VDot64b_shared.sv                                           io_shr_2ns     2.0 0.3
syn_run VDot64b_shared_piped.sv                                     io_piped_2ns   2.0 0.3

syn_run /team/asc/sun.yingjie/Desktop/vdot/syn_modes/VDot64b_all.sv io_orig_4ns    4.0 0.3
syn_run VDot64b_shared_piped.sv                                     io_piped_4ns   4.0 0.3
quit
