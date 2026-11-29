# vivado_saif_power.tcl - power of the routed design with switching activity from the RTL
# simulation (run_rtl_sim.ps1 -> vitis_hls_project/solution1/sim/saif/vit_rtl.saif).
#
#   vivado -mode batch -source vivado_saif_power.tcl
#
# Needs vivado_impl/post_route.dcp from vivado_impl.tcl (same RTL as the simulation).
# Writes vivado_impl/power_saif.rpt; check "Design Nets Matched" in its summary: activity
# from RTL simulation maps by net name onto the netlist, so not every net matches, and the
# unmatched ones keep the default (vectorless) activity.

set root [file normalize [file dirname [info script]]]
set dcp  $root/vivado_impl/post_route.dcp
set saif $root/vitis_hls_project/solution1/sim/saif/vit_rtl.saif
foreach f [list $dcp $saif] {
    if {![file exists $f]} { puts "ERROR: $f not found"; exit 1 }
}

set strip [file dirname $saif]/strip_path.txt
if {![file exists $strip]} { puts "ERROR: $strip not found (written by run_rtl_sim.ps1)"; exit 1 }
set fh [open $strip r]; set strip_path [string trim [read $fh]]; close $fh

open_checkpoint $dcp
# the SAIF hierarchy starts at the testbench top; strip it down to the DUT instance
read_saif -strip_path $strip_path $saif
report_power -file $root/vivado_impl/power_saif.rpt
puts "== done: $root/vivado_impl/power_saif.rpt"
