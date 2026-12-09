#requires -Version 5.1
<#
.SYNOPSIS
  The 3.25 bpw routed-expert build of Qwen4-35B-A3B-abliterated, reusing the trellis45 run's Hessians (cap\hessian) and its
  K4 / K5 oracle outputs: K3 oracle (one worker per GPU) -> K3 manifest -> alloc35 (menu K3/K4/K5, 3.25, L0/L39 from K4)
  -> r4dx-convert (same dense int8 / MTP / vision layout as trellis45) -> gate35 TP1 + TP2 vs fp32 -> smoke.
  Every step is skipped when its output exists, so the script can be started again. Log: <Root>\pipeline325.log

.EXAMPLE
  Start-Process -WindowStyle Hidden powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','tools\qwen4moe\pipeline325.ps1'
#>
param(
    [string]$Root = "E:\models\r4dx\q4abl",
    [string]$ModelDir = "E:\models\orcarouter\Qwen4-35B-A3B-abliterated",
    [string]$Sidecar = "D:\models\r4dx\qwen4-35b-a3b-abl.r4dx-ngram",
    [string]$Container = "E:\models\r4dx\qwen4-35b-a3b-abl-trellis325.r4dx",
    [double]$Bpw = 3.25
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Repo
$Py = "D:\venvs\r4dx-rocm10\Scripts\python.exe"
$Log = Join-Path $Root "pipeline325.log"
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
    Say "pipeline325 started (pid $PID)"
    # 1. K3 oracle: one worker per GPU over the 40 (layer, K3) jobs
    $q = Join-Path $Root "queue"
    if (@(Get-ChildItem $q -Filter "L*.K3.done").Count -lt 40) {
        Say "START oracle K3 (2 workers)"
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $workers = foreach ($g in 1, 0) {
            $cmd = "`$env:HIP_VISIBLE_DEVICES='$g'; `$env:R4DX_ALLOW_GPU0='1'; & '$Py' -I tools\quant2\qwen4moe\oracle_queue.py --root '$Root' --Ks 3 --tag gpu$g *> '$Root\oracle325.gpu$g.log'"
            Start-Process powershell -WindowStyle Hidden -PassThru -WorkingDirectory $Repo -ArgumentList '-NoProfile', '-Command', $cmd
        }
        $workers | Wait-Process
        $n = @(Get-ChildItem $q -Filter "L*.K3.done").Count
        if ($n -lt 40) { Say "FAIL oracle K3: $n/40 jobs done (see $q\L*.K3.log)"; throw "oracle K3 incomplete" }
        Say ("DONE oracle K3 in {0:N0} s" -f $sw.Elapsed.TotalSeconds)
    }

    # 2. K3 manifest
    $k3 = Join-Path $Root "oracle-k3"
    if (-not (Test-Path (Join-Path $k3 "weights_override.json"))) {
        Run "manifest K3" { & $Py -I tools\quant2\qwen4moe\oracle_q4.py manifest --out-dir $k3 --K 3 --classes experts --model-dir $ModelDir }
    }

    # 3. allocation: K3 floor, L0 / L39 start at K4, single-rung upgrades over K3/K4/K5
    $mix = Join-Path $Root ("mix{0}" -f ($Bpw * 100))
    if (-not (Test-Path (Join-Path $mix "weights_override.json"))) {
        Run "alloc35 (avg K $Bpw)" {
            & $Py -I tools\reference\qwen4moe\alloc35.py --src $k3 --src (Join-Path $Root "oracle-k4") --src (Join-Path $Root "oracle-k5") `
                --out-dir $mix --target-bpw $Bpw --pin 0,39 --pin-k 4
        }
    }

    # 4. convert
    if (-not (Test-Path $Container)) {
        Run "r4dx-convert -> $Container" {
            & build\win-hip\src\convert\r4dx-convert.exe --input $ModelDir --output $Container --trellis-from (Join-Path $mix "weights_override.json") `
                --layouts mxfp8 --dense-layouts w8a16 --shared-layouts w8a16 --lm-head w8a16 --keep-bf16 '^mtp\.' --no-bf16 `
                --mtp on --vision on --ngram-sidecar $Sidecar --threads 32
        }
    }

    # 5. gates vs fp32, TP1 (one card) and TP2
    $env:R4DX_DIRECT_STORAGE = "0"
    $stem = [IO.Path]::GetFileNameWithoutExtension($Container)
    foreach ($tp in 1, 2) {
        $out = Join-Path $Root "gate\$stem-tp$tp"
        if (-not (Test-Path (Join-Path $out "kl_raw.json"))) {
            Run "gate35 TP$tp" { & powershell -NoProfile -ExecutionPolicy Bypass -File tools\qwen4moe\gate35.ps1 -Container $Container -Golden (Join-Path $Root "ref-fp32\golden") -Out $out -Tp $tp }
        }
        foreach ($n in "kl_chat", "kl_raw") {
            $j = Get-Content (Join-Path $out "$n.json") -Raw | ConvertFrom-Json
            Say ("TP{0} {1}: KL {2:N4} top-1 {3:N2}%" -f $tp, $n, $j.overall.mean_kl, $j.overall.top1_agreement_pct)
        }
    }

    # 6. greedy smoke + refusal probe (TP1 / TP2)
    $smoke = Join-Path $Root "smoke325"
    if (-not (Test-Path (Join-Path $smoke "smoke.log"))) {
        New-Item -ItemType Directory -Force (Join-Path $smoke "prompts") | Out-Null
        Copy-Item (Join-Path $Root "smoke\prompts\*.txt") (Join-Path $smoke "prompts") -Force
        Run "smoke35" { & powershell -NoProfile -ExecutionPolicy Bypass -File tools\qwen4moe\smoke35.ps1 -Container $Container -Out $smoke }
    }
    Say "pipeline325 finished"
} catch {
    Say "pipeline325 stopped: $_"
    exit 1
}
