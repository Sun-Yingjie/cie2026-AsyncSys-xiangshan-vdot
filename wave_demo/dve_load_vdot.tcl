# ==============================================================================
# AsyncSys · CIE2026 RISC-V 大赛 — Synopsys DVE 一键波形加载脚本
# 目标 VPD: /team/asc/sun.yingjie/Desktop/vdot/wave_demo/simv.vpd
# 用法: dve -full64 -vpd simv.vpd -do dve_load_vdot.tcl &
# ==============================================================================

set BASE "tb_top.sim.cpu.l_soc.core_with_l2.core.backend.inner_vfExuBlock.exus.Vimac"

# 创建波形窗口并分组加载核心观测信号
gui_open_window Wave
set wv [gui_get_current_window -types Wave]

set g_ctrl [gui_create_group -name "1_VIMacU_Control_and_SEW"]
gui_add_signal -group $g_ctrl [list \
  "${BASE}.clock" \
  "${BASE}.io_in_valid" \
  "${BASE}.io_in_bits_ctrl_fuOpType" \
  "${BASE}.io_in_bits_ctrl_vpu_vsew" \
  "${BASE}.io_out_valid" \
  "${BASE}.io_in_bits_ctrlPipe_2_vpu_vsew" \
]

set g_d0 [gui_create_group -name "2_VDot64b_Lane0_Pipeline"]
gui_add_signal -group $g_d0 [list \
  "${BASE}.vdots_0.io_fire" \
  "${BASE}.vdots_0.io_vdType" \
  "${BASE}.vdots_0.io_vs1" \
  "${BASE}.vdots_0.io_vs2" \
  "${BASE}.vdots_0.io_oldVd" \
  "${BASE}.vdots_0.s1" \
  "${BASE}.vdots_0.s2" \
  "${BASE}.vdots_0.io_vd" \
]

set g_out [gui_create_group -name "3_VDot64b_Lane1_and_Mgu_Output"]
gui_add_signal -group $g_out [list \
  "${BASE}.vdots_1.io_oldVd" \
  "${BASE}.vdots_1.io_vd" \
  "${BASE}.io_out_bits_res_data" \
]

gui_list_add_group -id $wv -after { } [list $g_ctrl $g_d0 $g_out]

# 自动缩放到 vqdot 核心演示窗口（cycle 1758..1775, 仿真时间 3516..3552 ns）
# 窗口内同时呈现：
#   1) 乱序零气泡三精度动态切换 (INT8 -> INT4 -> INT16 -> INT8, cyc 1759..1762)
#   2) bypass2 精确 3 周期背靠背依赖链前递 (cyc 1759 -> 1762 -> 1765 -> 1768 -> 1771)
#   3) vm=0 掩码写回 (cyc 1771 -> 1773, vdots_0=[60,40] 经 Mgu 保留 lane1=36, lane3=-56)
gui_zoom -window $wv -rect {3514 0 3554 100}
