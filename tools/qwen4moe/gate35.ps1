#requires -Version 5.1
<#
.SYNOPSIS
  Quality gate of a Qwen4-35B-A3B r4dx container against the bf16 goldens capture35.py fused into the Hessian pass
  (docs/qwen4moe-trellis425.md section 5): KL / top-1 on the chat corpus' assistant tokens (kl_corpus\chat_qwen4.json,
  score_mask) and on the raw segments (tokens_qwen4.json; goldens named raw_<segment>).

  Gate: chat KL <= 0.012 and top-1 >= 97 %; raw KL < 0.042 (report).

.EXAMPLE
  .\tools\qwen4moe\gate35.ps1 -Container E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx
  .\tools\qwen4moe\gate35.ps1 -Container ... -Tp 2
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Container,
    [string]$Layout = "trellis",
    [string]$Golden = "E:\models\r4dx\q4abl\cap\golden",
    [string]$Out = "",
    [int]$Tp = 1,
    [string]$Device = "1",
    [string]$Stages = "",  # "0,1": two-stage layer split over both cards (R4DX_Q4_DEVICES), for a container larger than one card
    [int]$TailRows = 0     # > 0: decode-path KL, the last N rows of every segment fed one token at a time through DecodeStep
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Repo
$Py = "D:\venvs\r4dx-rocm10\Scripts\python.exe"
$Tool = "build\win-hip\tests\model\tool_teacher_forced_logprobs.exe"
if (-not $Out) { $Out = Join-Path "E:\models\r4dx\q4abl\gate" ("{0}-{1}" -f [IO.Path]::GetFileNameWithoutExtension($Container), $(if ($Stages) { "stages" } else { "tp$Tp" })) }
New-Item -ItemType Directory -Force -Path $Out | Out-Null

$chat = Join-Path $Repo "tools\reference\kl_corpus\chat_qwen4.json"
$raw = Join-Path $Out "tokens_qwen4_raw.json"
& $Py -I -c @"
import json
d = json.load(open(r'$Repo\tools\reference\kl_corpus\tokens_qwen4.json', encoding='utf-8'))
for s in d['segments']: s['name'] = 'raw_' + s['name']
json.dump(d, open(r'$raw', 'w', encoding='utf-8'))
"@
if ($LASTEXITCODE -ne 0) { throw "raw tokens file" }

$saved = $env:HIP_VISIBLE_DEVICES; $savedDev = $env:R4DX_Q4_DEVICES
try {
    if ($Tp -eq 2 -or $Stages) { Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue } else { $env:HIP_VISIBLE_DEVICES = $Device }
    if ($Stages) { $env:R4DX_Q4_DEVICES = $Stages }
    foreach ($tk in @($chat, $raw)) {
        $targs = @("--model", $Container, "--layout", $Layout, "--tokens", $tk, "--out-dir", $Out, "--max-ctx", "8192", "--vision", "off", "--quiet")
        if ($Tp -eq 2) { $targs += @("--tp", "2") }
        if ($TailRows -gt 0) { $targs += @("--tail-rows", "$TailRows", "--tail-path", "decode") }
        Write-Host "[gate35] $Tool $($targs -join ' ')"
        $ErrorActionPreference = "Continue"
        & $Tool @targs 2>&1 | ForEach-Object { "$_" } | Select-Object -Last 4
        $rc = $LASTEXITCODE; $ErrorActionPreference = "Stop"
        if ($rc -ne 0) { throw "tool failed on $tk" }
    }
} finally { $env:HIP_VISIBLE_DEVICES = $saved; $env:R4DX_Q4_DEVICES = $savedDev }

$env:HIP_VISIBLE_DEVICES = ""
& $Py -I tools\reference\kl_report.py --ref-dir $Golden --test-dir $Out --tokens $chat --use-score-mask --out (Join-Path $Out "kl_chat.json") | Select-Object -Last 12
& $Py -I tools\reference\kl_report.py --ref-dir $Golden --test-dir $Out --tokens $raw --out (Join-Path $Out "kl_raw.json") | Select-Object -Last 12
$env:HIP_VISIBLE_DEVICES = $saved
Write-Host "[gate35] reports: $Out\kl_chat.json, $Out\kl_raw.json"


