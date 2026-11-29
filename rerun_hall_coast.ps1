# rerun_hall_coast.ps1 - re-encode Hall Monitor and Coastguard with ONE reference frame
# (-refs 1, like Akiyo, News, Container and Foreman), decode them with the modified JM
# (writes mb_info.txt) and run policy_eval.py on them.
#
# Why: hall_cavlc.264 was encoded with 3 reference frames (x264 default), and the
# Coastguard bitstream is missing. The paper says every P-frame refers to the frame
# before it, and the COPIED rule (mv = 0, cbp = 0) assumes it.
#
# 1. Edit $JM below (the same folder as in run_videos.ps1, the one with ldecod.exe).
# 2. Check the .y4m names in $Y4M ("dir F:\thesis_imp\videos") and fix $CLIPS if needed.
# 3. From the Edge-ViT-Gated folder:
#      powershell -ExecutionPolicy Bypass -File rerun_hall_coast.ps1
# 4. Send hall_out.txt, hall_rl_out.txt, coastguard_out.txt and the x264 lines it prints.
#
# The old Hall / Coastguard files are MOVED (not deleted) to a folder old_refs3_<date>.

$JM    = "F:\thesis_imp\Edge-ViT-Gated"                  # folder that contains ldecod.exe
$Y4M   = "F:\thesis_imp\videos"               # folder with the original *.y4m files
$PRJ   = "F:\thesis_imp\Edge-ViT-Gated"
$CLIPS = [ordered]@{ "hall" = "hall_monitor_cif.y4m"; "coastguard" = "coastguard_cif.y4m" }

if (-not (Test-Path (Join-Path $JM "ldecod.exe"))) { Write-Host "ldecod.exe not found in $JM - edit `$JM"; exit 1 }
foreach ($c in $CLIPS.Keys) {
    $src = Join-Path $Y4M $CLIPS[$c]
    if (-not (Test-Path $src)) { Write-Host "missing $src - fix `$Y4M or `$CLIPS"; exit 1 }
}

# 1. backup the old files of both clips (only files in the project root)
$BK = Join-Path $PRJ ("old_refs3_" + (Get-Date -Format "yyyyMMdd_HHmm"))
New-Item -ItemType Directory -Force $BK | Out-Null
Get-ChildItem $PRJ -File | Where-Object { $_.Name -match '^(hall|coast|mb_info_hall|mb_info_coast)' -and $_.Extension -ne '.y4m' } |
    ForEach-Object { Write-Host "backup: $($_.Name)"; Move-Item $_.FullName $BK }

foreach ($c in $CLIPS.Keys) {
    $src = Join-Path $Y4M $CLIPS[$c]
    $bit = Join-Path $PRJ "$c.264"
    $dec = Join-Path $PRJ "${c}_dec.yuv"

    Write-Host "==== $c : encode (1 reference frame) ===="
    ffmpeg -y -loglevel error -i $src -c:v libx264 -profile:v baseline -bf 0 -g 12 -refs 1 -crf 23 $bit
    Set-Location $PRJ
    python scripts\x264_info.py $bit

    Write-Host "==== $c : decode (modified JM) ===="
    Set-Location $JM
    if (Test-Path mb_info.txt) { Rename-Item mb_info.txt ("mb_info_backup_" + (Get-Date -Format "HHmmss") + ".txt") }
    .\ldecod.exe -i $bit -o $dec
    if (-not (Test-Path mb_info.txt)) { Write-Host "ldecod did not write mb_info.txt for $c - stopped"; Set-Location $PRJ; exit 1 }
    Move-Item -Force mb_info.txt (Join-Path $PRJ "mb_info_$c.txt")
    Set-Location $PRJ

    Write-Host "==== $c : policy_eval ===="
    python scripts\policy_eval.py --yuv "${c}_dec.yuv" --mb-info "mb_info_$c.txt" --frames 60 --max-age 3 --shift-mode vel --csv "$c.csv" | Tee-Object -Variable out
    $out | Out-File -Encoding utf8 "${c}_out.txt"
}

# reuse depth on Hall (Section 5.3): reuse only in the first 4, 8 or 12 layers
Write-Host "==== hall : reuse depth ===="
python scripts\policy_eval.py --yuv hall_dec.yuv --mb-info mb_info_hall.txt --frames 60 --max-age 3 --shift-mode vel --policies A --reuse-layers 4 8 12 --csv hall_rl.csv | Tee-Object -Variable out
$out | Out-File -Encoding utf8 hall_rl_out.txt

Set-Location $PRJ
Write-Host "done - send hall_out.txt, hall_rl_out.txt, coastguard_out.txt"
