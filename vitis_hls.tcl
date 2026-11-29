# Edge-ViT-Gated - Vitis HLS 2022.2 batch script
#
#   vitis_hls -f vitis_hls.tcl                      C synthesis only (default), 300 MHz
#   vitis_hls -f vitis_hls.tcl -tclargs csynth 100MHz   C synthesis at another clock (also "10ns")
#   vitis_hls -f vitis_hls.tcl -tclargs impl        csynth + Vivado synthesis and place & route
#        (out of context). Post-route timing and resources: vitis_hls_project/solution1/impl/
#        report/verilog/export_impl.rpt. Takes 1-3 hours.
#   vitis_hls -f vitis_hls.tcl -tclargs csim        C simulation on data/synth (or DATA_DIR)
#   vitis_hls -f vitis_hls.tcl -tclargs csim data/foreman gated 6
#   vitis_hls -f vitis_hls.tcl -tclargs cosim data/synth gated 2 12
#        RTL co-simulation of 2 frames, each stopped after layer 0 (DEBUG_ID 12).
#        Transaction 1 is dense (frame 0), transaction 2 is gated (frame 1); run it again
#        with "full" instead of "gated" to get the dense latency of frame 1 for comparison
#        (frame 0 also loads the one-time weights, so compare transaction 2 with 2).
#        Not tried here; a full 12-layer cosim would take many hours.
#        Reuses the existing csynth if there is one (no project reset).
#   vitis_hls -f vitis_hls.tcl -tclargs cosim_setup data/hall gated 2 12
#        Same, but only prepares the RTL simulation (cosim_design -setup, -trace_level all, so
#        internal signals stay visible for a SAIF). Reuses the existing csynth if there is one
#        (no project reset). The simulation is then run by hand with a SAIF script.
#
# The testbench reads its data from an absolute path, so csim works from any run directory.

# Vitis HLS may put its own options ("-f vitis_hls.tcl -tclargs ...") in argv, so look for
# the step name and take the arguments after it.
set step csynth
set clock 300MHz
set rest {}
for {set i 0} {$i < [llength $argv]} {incr i} {
    if {[lsearch -exact {csim csynth cosim cosim_setup impl} [lindex $argv $i]] >= 0} {
        set step [lindex $argv $i]
        set rest [lrange $argv [expr {$i + 1}] end]
        break
    }
}
# an argument like 100MHz or 10ns sets the clock
set idx [lsearch -regexp $rest {^[0-9.]+(MHz|ns)$}]
if {$idx >= 0} {
    set clock [lindex $rest $idx]
    set rest [lreplace $rest $idx $idx]
    regexp {^([0-9.]+)ns$} $clock -> clock      ;# create_clock takes a period in ns as a plain number
}
set data   [file normalize [expr {[llength $rest] > 0 ? [lindex $rest 0] : "data/synth"}]]
set mode   [expr {[llength $rest] > 1 ? [lindex $rest 1] : "gated"}]
set frames [expr {[llength $rest] > 2 ? [lindex $rest 2] : 6}]
set dbg    [expr {[llength $rest] > 3 ? [lindex $rest 3] : 0}]
puts "step=$step clock=$clock data=$data mode=$mode frames=$frames debug_id=$dbg"

# cosim and cosim_setup keep an existing csynth (the RTL that went through place & route)
set keep [expr {[lsearch -exact {cosim cosim_setup} $step] >= 0 && [file isdirectory vitis_hls_project/solution1/syn/verilog]}]
if {$keep} {
    puts "reusing the existing csynth in vitis_hls_project/solution1"
    open_project vitis_hls_project
    open_solution "solution1" -flow_target vitis
} else {
    open_project -reset vitis_hls_project
    set_top ViT_compute
    foreach f {add attention conv gelu layernorm linear token_gate ViT_compute} {
        add_files src/$f.cpp
    }
    add_files -tb testbench/vit_tb.cpp -cflags "-Wno-unknown-pragmas" -csimflags "-Wno-unknown-pragmas"
    add_files -tb testbench/token_classify.hpp

    open_solution -reset "solution1" -flow_target vitis
    set_part {xczu9eg-ffvb1156-2-e}
    create_clock -period $clock -name default
    config_export -format ip_catalog -rtl verilog -version 1.0.0 -vivado_clock $clock
    config_interface -m_axi_alignment_byte_size 64 -m_axi_latency 64 -m_axi_max_widen_bitwidth 512
    config_rtl -register_reset_num 3
}

switch $step {
    csim   { csim_design -argv "$data $mode $frames $dbg" }
    csynth { csynth_design }
    cosim  {
        if {!$keep} { csynth_design }
        # -disable_deadlock_detection -disable_dependency_check: the 2022.2 testbench generator crashes (error 11) while
        # writing the dataflow deadlock monitors and the dependence checks of this design (truncated autotb.v)
        cosim_design -O -disable_deadlock_detection -disable_dependency_check -disable_binary_tv -argv "$data $mode $frames $dbg" -trace_level none
    }
    cosim_setup {
        if {!$keep} { csynth_design }
        cosim_design -O -setup -disable_deadlock_detection -disable_dependency_check -disable_binary_tv -argv "$data $mode $frames $dbg" -trace_level all
        puts "== RTL simulation prepared in vitis_hls_project/solution1/sim/verilog (not run)"
    }
    impl   { csynth_design ; export_design -flow impl -rtl verilog -format ip_catalog }
    default { puts "unknown step $step (csim | csynth | cosim | cosim_setup | impl)" }
}
exit
