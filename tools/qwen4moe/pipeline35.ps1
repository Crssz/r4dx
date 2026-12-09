#requires -Version 5.1
<#
.SYNOPSIS
  Unattended rest of the Qwen4-35B trellis45 run (docs/qwen4moe-trellis425.md section 6), after the capture:
  wait for the oracle queue -> K4/K5 manifests -> alloc35 (4.5) -> r4dx-convert -> gate35 TP1 + TP2 -> KL vs the fp32 reference.
  Every step is skipped when its output already exists, so the script can simply be started again. Log: <Root>\pipeline35.log

.EXAMPLE
  Start-Process -WindowStyle Hidden powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','tools\qwen4moe\pipeline35.ps1'
#>
param(
    [string]$Root = "E:\models\r4dx\q4abl",
    [string]$ModelDir = "E:\models\orcarouter\Qwen4-35B-A3B-abliterated",
    [string]$Sidecar = "D:\models\r4dx\qwen4-35b-a3b-abl.r4dx-ngram",
    [string]$Container = "E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx"
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Repo
$Py = "D:\venvs\r4dx-rocm10\Scripts\python.exe"
$Log = Join-Path $Root "pipeline35.log"
function Say([string]$m) { $l = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m; Add-Content -LiteralPath $Log -Value $l -Encoding utf8; Write-Host $l }
function Run([string]$what, [scriptblock]$b) {
    Say "START $what"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $ErrorActionPreference = "Continue"
    & $b 2>&1 | ForEach-Object { "$_" } | Add-Content -LiteralPath $Log -Encoding utf8
    $rc = $LASTEXITCODE; $ErrorActionPreference = "Stop"
    if ($rc -ne 0) { Say "FAIL $what (exit $rc)"; throw "$what failed" }
    Say ("DONE {0} in {1:N0} s" -f $what, $sw.Elapsed.TotalSeconds)
}

try {
    Say "pipeline35 started (pid $PID)"
    # 1. oracle queue: 40 layers x K4/K5
    while ($true) {
        $n = @(Get-ChildItem (Join-Path $Root "queue") -Filter "*.done").Count
        if ($n -ge 80) { break }
        Start-Sleep 120
    }
    Say "oracle: 80/80 jobs done"

    # 2. manifests
    foreach ($k in 4, 5) {
        $d = Join-Path $Root "oracle-k$k"
        if (-not (Test-Path (Join-Path $d "weights_override.json"))) {
            Run "manifest K$k" { & $Py -I tools\quant2\qwen4moe\oracle_q4.py manifest --out-dir $d --K $k --classes experts --model-dir $ModelDir }
        }
    }

    # 3. allocation
    $mix = Join-Path $Root "mix45"
    if (-not (Test-Path (Join-Path $mix "weights_override.json"))) {
        Run "alloc35 (avg K 4.5)" { & $Py -I tools\reference\qwen4moe\alloc35.py --src (Join-Path $Root "oracle-k4") --src (Join-Path $Root "oracle-k5") --out-dir $mix --target-bpw 4.5 }
    }

    # 4. convert (nothing else reads the disk heavily now)
    if (-not (Test-Path $Container)) {
        Run "r4dx-convert -> $Container" {
            & build\win-hip\src\convert\r4dx-convert.exe --input $ModelDir --output $Container --trellis-from (Join-Path $mix "weights_override.json") `
                --layouts mxfp8 --dense-layouts w8a16 --shared-layouts w8a16 --lm-head w8a16 --keep-bf16 '^mtp\.' --no-bf16 `
                --mtp on --vision on --ngram-sidecar $Sidecar --threads 32
        }
    }

    # 5. gates: TP1 (GPU 1) then TP2, against the bf16 goldens
    $env:R4DX_DIRECT_STORAGE = "0"
    $stem = [IO.Path]::GetFileNameWithoutExtension($Container)
    foreach ($tp in 1, 2) {
        $out = Join-Path $Root "gate\$stem-tp$tp"
        if (-not (Test-Path (Join-Path $out "kl_raw.json"))) {
            Run "gate35 TP$tp" { & powershell -NoProfile -ExecutionPolicy Bypass -File tools\qwen4moe\gate35.ps1 -Container $Container -Layout trellis -Tp $tp }
        }
    }

    # 6. the same dumps against the fp32 reference (noise floor), when it exists; the all-MXFP8 floor too
    $fp32 = Join-Path $Root "ref-fp32\golden"
    if (Test-Path (Join-Path $fp32 "raw_thai_prose.meta.json")) {
        $env:HIP_VISIBLE_DEVICES = ""
        $chat = Join-Path $Repo "tools\reference\kl_corpus\chat_qwen4.json"
        foreach ($dir in @((Join-Path $Root "gate\$stem-tp1"), (Join-Path $Root "gate\full-mx-stages"))) {
            if (-not (Test-Path $dir)) { continue }
            Run "kl vs fp32: $dir" {
                & $Py -I tools\reference\kl_report.py --ref-dir $fp32 --test-dir $dir --tokens $chat --use-score-mask --out (Join-Path $dir "kl32_chat.json")
                & $Py -I tools\reference\kl_report.py --ref-dir $fp32 --test-dir $dir --tokens (Join-Path $dir "tokens_qwen4_raw.json") --out (Join-Path $dir "kl32_raw.json")
            }
        }
        Run "kl bf16 golden vs fp32 (reference noise)" {
            & $Py -I tools\reference\kl_report.py --ref-dir $fp32 --test-dir (Join-Path $Root "cap\golden") --tokens $chat --use-score-mask --out (Join-Path $Root "ref-fp32\kl_bf16_chat.json")
        }
        # 7. the adjusted gate: relative to the 8-bit floor of the same dense format
        # anchored on the bf16 original vs fp32 (user decision 2026-12-09): limits = bf16 + 0.012 / -2 pts / +0.020
        $floor = Join-Path $Root "gate\bf16-ref"
        New-Item -ItemType Directory -Force $floor | Out-Null
        Copy-Item (Join-Path $Root "ref-fp32\kl_bf16_chat.json") (Join-Path $floor "kl32_chat.json") -Force
        Copy-Item (Join-Path $Root "ref-fp32\kl_bf16_raw.json") (Join-Path $floor "kl32_raw.json") -Force
        $ErrorActionPreference = "Continue"
        & $Py -I tools\reference\qwen4moe\gate_check35.py --test (Join-Path $Root "gate\$stem-tp1") --floor $floor 2>&1 |
            ForEach-Object { "$_" } | Add-Content -LiteralPath $Log -Encoding utf8
        $verdict = $LASTEXITCODE; $ErrorActionPreference = "Stop"
        Say ("GATE {0}" -f $(if ($verdict -eq 0) { "PASS" } elseif ($verdict -eq 1) { "FAIL" } else { "INCOMPLETE" }))
    } else { Say "fp32 reference not ready; skipped the fp32 KL reports" }
    Say "pipeline35 finished"
} catch {
    Say "pipeline35 stopped: $_"
    exit 1
}
