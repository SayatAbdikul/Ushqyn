# Phase 7 compatibility build. Start from an empty build directory.
set root [file normalize [file join [file dirname [info script]] ../..]]
set ip [file join $root work/phase4/ip-generated/sdram_controller_hs.v]
if {![file exists $ip]} {error "Run tools/phase6/selected_release.py materialize first"}
create_project -name phase7_uart_burst -dir [pwd] -pn GW2AR-LV18QN88C8/I7 -device_version C
set_device -device_version C GW2AR-LV18QN88C8/I7
foreach source {
    rtl/v2/target_pkg.sv
    hardware/phase6/selected_pll27.v
    hardware/phase7/host.sv
    rtl/v2/requantizer.sv
    rtl/v2/scratchpad.sv
    rtl/phase6/selected_engine.sv
    rtl/v2/tile_dma.sv
    rtl/v2/tiled_core.sv
    rtl/phase7/uart_burst_command.sv
    rtl/phase7/uart_burst_bridge.sv
    rtl/phase7/tile_sequencer.sv
    rtl/phase7/softmax.sv
    rtl/v2/hs_sdram_burst_port.sv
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
