# run_rtl_sim.ps1 - RTL simulation of ViT_compute with xsim, without the Vitis HLS cosim
# launcher, recording switching activity (SAIF) for Vivado power analysis.
#
# Why: in Vitis HLS 2022.2 the cosim testbench generator crashes on this design (error 11)
# after it has written the test vectors and most of the testbench, so no run script is
# produced. This script takes what was generated and runs the simulation itself:
#   RTL      vitis_hls_project\solution1\syn\verilog   (*.v, *.dat)
#   bench    vitis_hls_project\solution1\sim\verilog   (ViT_compute.autotb.v, AESL_*.v)
#   vectors  vitis_hls_project\solution1\sim\tv\cdatafile
# Steps: copy RTL + bench into sim\saif (next to sim\verilog, so the bench's ../tv/ paths
# resolve), close the bench module if the generator left it open, set the bench clock to the
# implementation clock, compile (xvlog), elaborate (xelab -debug typical), simulate (xsim)
# with log_saif on the whole DUT.
#
# Run from the Edge-ViT-Gated folder, after
#   vitis_hls -f vitis_hls.tcl -tclargs cosim_setup data/hall gated 2 12
# with
#   powershell -ExecutionPolicy Bypass -File run_rtl_sim.ps1
# Options: -Vivado F:\Xilinx\Vivado\2022.2   -ClockMHz 275
#          -NoSaif: plain simulation (no SAIF, no debug visibility, much faster) in its own
#                   folder sim\nosaif with its own copy of the vectors, so it can run next to
#                   a SAIF run; prints the simulated time every -ChunkUs microseconds of
#                   simulated time and stops after -MaxMs ms (the clock keeps running in a
#                   hung design, so a hang shows as time passing without 'RTL Simulation : k / 2').
#          -Probe:  like -NoSaif (own folder sim\probe), but elaborated with debug visibility;
#                   after every chunk it prints which submodules of the kernel are running
#                   (ap_start = 1), one level down for each of them, so a hang shows the module
#                   it is stuck in. Slower than -NoSaif, much faster than the SAIF run.
# Results: SAIF run   sim\saif\vit_rtl.saif, sim\saif\xsim.log, RTL outputs sim\tv\rtldatafile
#          -NoSaif    sim\nosaif\verilog\xsim.log, RTL outputs sim\nosaif\tv\rtldatafile
#          -Probe     sim\probe\verilog\xsim.log

param(
    [string]$Vivado = "F:\Xilinx\Vivado\2022.2",
    [double]$ClockMHz = 275,
    [switch]$NoSaif,
    [switch]$Probe,
    [int]$ChunkUs = 200,
    [int]$MaxMs = 60
)
$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$sol  = Join-Path $root "vitis_hls_project\solution1"
$simv = Join-Path $sol "sim\verilog"
$syn  = Join-Path $sol "syn\verilog"
$tv   = Join-Path $sol "sim\tv"
$plain = $NoSaif -or $Probe                         # no SAIF: own tree, own copy of the vectors
if ($plain) {
    $base  = Join-Path $sol ($(if ($Probe) { "sim\probe" } else { "sim\nosaif" }))   # <name>\verilog + <name>\tv
    $run   = Join-Path $base "verilog"
    $tvrun = Join-Path $base "tv"
} else {
    $base  = Join-Path $sol "sim\saif"
    $run   = $base
    $tvrun = $tv
}
$bin  = Join-Path $Vivado "bin"

foreach ($t in "xvlog.bat", "xelab.bat", "xsim.bat") {
    if (-not (Test-Path (Join-Path $bin $t))) { throw "$t not found in $bin - pass -Vivado <Vivado install folder>" }
}
if (-not (Test-Path (Join-Path $simv "ViT_compute.autotb.v"))) { throw "no testbench - run cosim_setup first" }
if (-not (Test-Path (Join-Path $tv "cdatafile\ref.tcl")))   { throw "no test vectors - run cosim_setup first" }
if (-not (Test-Path (Join-Path $syn "ViT_compute.v")))      { throw "no RTL in $syn - run csynth first" }

# never delete the folder of a simulation that is still running (its xsimk.exe lives there)
$busy = @(Get-Process xsimk -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and $_.Path.StartsWith($base, [StringComparison]::OrdinalIgnoreCase) })
if ($busy.Count -gt 0) {
    throw "a simulation is still running in $base (xsimk.exe, PID $($busy[0].Id)) - let it finish, or use -NoSaif"
}

Write-Host "== preparing $run"
if (Test-Path $base) { Remove-Item -Recurse -Force $base }
New-Item -ItemType Directory $run | Out-Null
if ($plain) {
    New-Item -ItemType Directory (Join-Path $tvrun "cdatafile") | Out-Null
    Copy-Item (Join-Path $tv "cdatafile\*") (Join-Path $tvrun "cdatafile")
}
New-Item -ItemType Directory -Force (Join-Path $tvrun "rtldatafile") | Out-Null
Copy-Item (Join-Path $syn "*") $run                 # RTL and the .dat files its $readmemh loads
Copy-Item (Join-Path $simv "*.v") $run -Force       # testbench and AXI memory models

# --- testbench fixes ---------------------------------------------------------------------
$tb = Join-Path $run "ViT_compute.autotb.v"
$text = Get-Content $tb -Raw
# Vitis HLS names the bench module through a macro: `define AUTOTB_TOP <name> ... module `AUTOTB_TOP;
$m = [regex]::Match($text, '(?m)^\s*`define\s+AUTOTB_TOP\s+(\w+)')
if (-not $m.Success) { $m = [regex]::Match($text, '(?m)^\s*module\s+(\w+)') }
if (-not $m.Success) {
    $first = (Select-String -Path $tb -Pattern "module" | Select-Object -First 3 | ForEach-Object { $_.Line }) -join " | "
    throw "cannot find the testbench top module name in ViT_compute.autotb.v (lines with 'module': $first)"
}
$top = $m.Groups[1].Value
if ($text -notmatch '\$finish') {
    Write-Host "   WARNING: the testbench has no `$finish - the simulation will not end by itself"
}
$d = [regex]::Match($text, '(?m)^\s*`define\s+AUTOTB_DUT_INST\s+(\w+)')
$dut = if ($d.Success) { $d.Groups[1].Value } else { "AESL_inst_ViT_compute" }
$opened = ([regex]::Matches($text, '(?m)^\s*module\s')).Count
$closed = ([regex]::Matches($text, '(?m)^\s*endmodule\b')).Count
if ($opened -gt $closed) {
    $text = $text.TrimEnd() + "`r`n`r`nendmodule`r`n"
    Write-Host "   the generator stopped before 'endmodule' - added it"
}
$half = [math]::Round(1000.0 / $ClockMHz / 2.0, 3)
$text = [regex]::Replace($text, '(`define\s+AUTOTB_CLOCK_PERIOD_DIV2\s+)[0-9.]+', ('${1}' + $half))
Set-Content -Path $tb -Value $text -Encoding ascii
Write-Host "   testbench top: $top, DUT instance: $dut, clock $ClockMHz MHz (half period $half ns)"

# --- project file ------------------------------------------------------------------------
$glbl = Join-Path $Vivado "data\verilog\src\glbl.v"
$prj = @()
foreach ($f in Get-ChildItem $run -Filter *.v) {
    $kind = if ($f.Name -like "AESL_*" -or $f.Name -like "*.autotb.v") { "sv" } else { "verilog" }
    $prj += "$kind xil_defaultlib `"$($f.FullName -replace '\\', '/')`""
}
$prj += "verilog xil_defaultlib `"$($glbl -replace '\\', '/')`""
Set-Content -Path (Join-Path $run "vit.prj") -Value $prj -Encoding ascii

# --- simulation script ------------------------------------------------------------------
$nchunks = [math]::Ceiling($MaxMs * 1000.0 / $ChunkUs)
if ($Probe) {
    # which submodules run (ap_start = 1) after each chunk, and one level below each of them
    $tcl = @'
set dut __DUT__
proc kids_of {s} {
    if {[catch {current_scope $s; get_scopes} gs]} { return {} }
    set out {}
    foreach g $gs {
        if {[string index $g 0] ne "/"} { set g "$s/$g" }
        lappend out $g
    }
    return $out
}
proc running {scopes} {
    set a {}
    foreach s $scopes {
        if {![catch {get_value -radix bin $s/ap_start} v] && [string index $v end] eq "1"} { lappend a $s }
    }
    return $a
}
set kids {}
foreach s [kids_of $dut] {
    if {![catch {get_value -radix bin $s/ap_start}]} { lappend kids $s }
}
puts "== probing [llength $kids] submodules of $dut"
set t0 [clock seconds]
for {set i 1} {$i <= __N__} {incr i} {
    if {[catch {run __CHUNK__ us} msg]} { puts "== run stopped: $msg"; break }
    set now [current_time]
    set names {}
    foreach s [running $kids] {
        set sub {}
        foreach g [running [kids_of $s]] { lappend sub [file tail $g] }
        lappend names "[file tail $s]([join $sub ,])"
    }
    puts "== [clock format [clock seconds] -format %H:%M:%S]  simulated $now  wall [expr {[clock seconds] - $t0}] s  running: [join $names { }]"
    flush stdout
    if {[info exists last] && $now eq $last} { break }
    set last $now
}
quit
'@
    $tcl = $tcl.Replace("__DUT__", "/$top/$dut").Replace("__N__", "$nchunks").Replace("__CHUNK__", "$ChunkUs")
} elseif ($NoSaif) {
    # run in slices and print the simulated time, so the speed is visible
    $tcl = @(
        "set t0 [clock seconds]",
        "for {set i 1} {`$i <= $nchunks} {incr i} {",
        "    if {[catch {run $ChunkUs us} msg]} { puts `"== run stopped: `$msg`"; break }",
        "    set now [current_time]",
        "    puts `"== [clock format [clock seconds] -format %H:%M:%S]  simulated `$now  wall [expr {[clock seconds] - `$t0}] s`"",
        "    flush stdout",
        "    if {[info exists last] && `$now eq `$last} { break }",
        "    set last `$now",
        "}",
        "quit"
    )
} else {
    $tcl = @(
        "set dut /$top/$dut",
        "puts `"== SAIF on `$dut`"",
        "open_saif vit_rtl.saif",
        "log_saif [get_objects -r `$dut/*]",
        "run all",
        "close_saif",
        "puts `"== SAIF written: vit_rtl.saif`"",
        "quit"
    )
}
Set-Content -Path (Join-Path $run "run.tcl") -Value $tcl -Encoding ascii
# hierarchy of the DUT inside the SAIF, read by vivado_saif_power.tcl (read_saif -strip_path)
Set-Content -Path (Join-Path $run "strip_path.txt") -Value "$top/$dut" -Encoding ascii

# --- compile, elaborate, simulate --------------------------------------------------------
Push-Location $run
# the Xilinx tools print warnings on stderr; do not let PowerShell turn them into errors
$ErrorActionPreference = "Continue"
try {
    Write-Host "== xvlog (compile, a few minutes)"
    & (Join-Path $bin "xvlog.bat") -prj vit.prj --log xvlog.log | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "xvlog failed - see $run\xvlog.log" }

    Write-Host "== xelab (elaborate, can take 10-30 minutes)"
    $debug = if ($NoSaif -and -not $Probe) { "off" } else { "typical" }
    & (Join-Path $bin "xelab.bat") "xil_defaultlib.$top" "xil_defaultlib.glbl" -debug $debug -relax -mt auto `
        -L unisims_ver -L xpm -s vit_rtl --log xelab.log | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "xelab failed - see $run\xelab.log" }

    Write-Host "== xsim (simulation: hours; progress lines 'RTL Simulation : k / 2' appear in $run\xsim.log)"
    & (Join-Path $bin "xsim.bat") vit_rtl -tclbatch run.tcl --log xsim.log
    if ($LASTEXITCODE -ne 0) { throw "xsim failed - see $run\xsim.log" }
} finally {
    Pop-Location
}
Write-Host "== done. RTL outputs: $tvrun\rtldatafile"
Write-Host "   next: python scripts\tv_compare.py $tvrun"
if (-not $plain) {
    Write-Host "   then: vivado -mode batch -source vivado_saif_power.tcl"
}
