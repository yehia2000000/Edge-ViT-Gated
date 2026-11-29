# Edge-ViT-Gated - Vivado out-of-context synthesis + place & route of the HLS RTL
# Non-project mode: no run manager, everything runs in this one process.
#   vivado -mode batch -source vivado_impl.tcl                    300 MHz
#   vivado -mode batch -source vivado_impl.tcl -tclargs 250MHz

set clock_mhz 300
foreach a $argv {
    if {[regexp {^([0-9.]+)MHz$} $a -> f]} { set clock_mhz $f }
}
set period [format %.3f [expr {1000.0 / $clock_mhz}]]
set part   xczu9eg-ffvb1156-2-e
set top    ViT_compute
set root   [file normalize [file dirname [info script]]]
set rtl    $root/vitis_hls_project/solution1/syn/verilog
set out    $root/vivado_impl

if {![file isdirectory $rtl]} {
    puts "ERROR: $rtl not found - run csynth first (vitis_hls -f vitis_hls.tcl)"
    exit 1
}
file mkdir $out
set_param general.maxThreads 8
puts "== $top on $part at $clock_mhz MHz (period $period ns)"

create_project -in_memory -part $part

# HLS sometimes emits IP cores (floating point, dividers) as *_ip.tcl scripts
set ip_tcls [glob -nocomplain $rtl/*_ip.tcl]
foreach t $ip_tcls { source $t }
if {[llength [get_ips -quiet]] > 0} {
    generate_target all [get_ips]
    synth_ip [get_ips]
}

read_verilog [glob $rtl/*.v]
set xdc $out/clock.xdc
set fh [open $xdc w]
puts $fh "create_clock -period $period -name ap_clk \[get_ports ap_clk\]"
close $fh
read_xdc -mode out_of_context $xdc

# $readmemh in the generated RTL uses relative .dat paths
cd $rtl

synth_design -top $top -part $part -mode out_of_context
write_checkpoint -force $out/post_synth.dcp
report_utilization -file $out/utilization_synth.rpt

opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force $out/post_route.dcp

report_utilization -file $out/utilization.rpt
report_timing_summary -file $out/timing.rpt
report_power -file $out/power.rpt

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "== done: clock $clock_mhz MHz, WNS = $wns ns, Fmax ~ [format %.1f [expr {1000.0 / ($period - $wns)}]] MHz"
puts "== reports: $out/utilization.rpt  $out/timing.rpt  $out/power.rpt"