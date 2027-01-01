# Phase 14 64-multiplier build. Start from an empty build directory.
set root [file normalize [file join [file dirname [info script]] ../..]]
set ip [file join $root work/phase4/ip-generated/sdram_controller_hs.v]
if {![file exists $ip]} {error "Run tools/phase6/selected_release.py materialize first"}
create_project -name phase7_uart_burst -dir [pwd] -pn GW2AR-LV18QN88C8/I7 -device_version C
set_device -device_version C GW2AR-LV18QN88C8/I7
foreach source {
    rtl/v2/target_pkg.sv
    hardware/phase14/pll72.v
    hardware/phase14/host72.sv
    rtl/phase14/scratchpad.sv
    rtl/phase14/array.sv
    rtl/phase14/short_rows.sv
    rtl/phase12/post.sv
    rtl/phase14/mirror.sv
    rtl/phase14/compact_issue.sv
    rtl/phase14/stream_engine.sv
    rtl/phase10/fast_dma.sv
    rtl/phase14/fast_core.sv
    rtl/phase14/fast_uart_command.sv
    rtl/phase9/uart_burst_bridge.sv
    rtl/phase14/fast_sequencer.sv
    rtl/phase7/softmax.sv
    rtl/phase14/hs_sdram_burst_port.sv
    rtl/v2/sdram_refresh.sv
    rtl/v2/uart_rx.sv
    rtl/v2/uart_tx.sv
} {add_file [file join $root $source]}
add_file $ip
add_file [file join $root hardware/phase4_sdram/tiled_host.cst]
add_file [file join $root hardware/phase4_sdram/bist.sdc]
set_option -top_module phase7_uart_burst_tiled_host
set_option -verilog_std sysv2017
set_option -output_base_name phase7_uart_burst
run all
exit
