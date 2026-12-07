# IQR smoke (docs/qwen4moe-iqr.md): the kernel test, then a TP1 r4dx-server on one device with an IQR container and a
# few greedy chat prompts. Results go to $Out (one text file); the server log next to it.
#   powershell -ExecutionPolicy Bypass -File tools\qwen4moe\rad\iqr_smoke.ps1 [-Model ...] [-Device 1]
param(
  [string]$Model = "E:\models\r4dx\qwen4-35b-a3b-iq4r.r4dx",
  [int]$Device = 1,
  [int]$Tp = 1,          # 2: both GPUs (HIP_VISIBLE_DEVICES cleared, -Device ignored)
  [int]$Port = 8091,
  [string]$Out = "E:\models\r4dx\q4moe\iqr\smoke.txt",
  [switch]$SkipKernelTest,
  [string]$Dflash = "",   # a DFlash2 drafter container: --dflash <it> --dflash-k 5 --dflash-p-min 0.3
  [switch]$Vision
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
if (Get-Process r4dx-server -ErrorAction SilentlyContinue) { throw "an r4dx-server is running: stop it first" }
New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
$log = [IO.Path]::ChangeExtension($Out, ".server.log")
"IQR smoke $(Get-Date -Format s)  model $Model  device $Device" | Set-Content $Out -Encoding utf8
if ($Tp -eq 2) { $env:HIP_VISIBLE_DEVICES = $null } else { $env:HIP_VISIBLE_DEVICES = "$Device" }
Remove-Item Env:R4DX_Q4_NGRAM_PATH -ErrorAction SilentlyContinue  # the container names its own sidecar

if (-not $SkipKernelTest) {
  "`n== test_iqr_gemm" | Add-Content $Out
  $t = & .\build\win-hip\tests\kernels\test_iqr_gemm.exe 2>&1 | Out-String
  $t | Add-Content $Out
  if ($LASTEXITCODE -ne 0) { "kernel test FAILED: not starting the server" | Add-Content $Out; exit 1 }
}

$sargs = @("--model", $Model, "--tp", "$Tp", "--tokenizer-dir", "E:\models\OpenUncensored\Qwen4-35B-A3B-Uncensored\tokenizer-compat",
          "--dialect", "qwen4_moe", "--vision", $(if ($Vision) { "on" } else { "off" }), "--max-ctx", "32768", "--port", "$Port")
if ($Dflash) { $sargs += @("--dflash", $Dflash, "--dflash-k", "5", "--dflash-p-min", "0.3") }
"args: $($sargs -join ' ')" | Add-Content $Out
$p = Start-Process -FilePath .\build\win-hip\src\server\r4dx-server.exe -ArgumentList $sargs -PassThru -NoNewWindow `
       -RedirectStandardError $log -RedirectStandardOutput ($log + ".out")
try {
  $ready = $false
  for ($i = 0; $i -lt 600 -and -not $p.HasExited; $i++) {
    Start-Sleep 1
    try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 | Out-Null; $ready = $true; break } catch {}
  }
  if (-not $ready) { "server not ready (exited: $($p.HasExited)); see $log" | Add-Content $Out; exit 1 }
  "load: $i s" | Add-Content $Out
  $prompts = @(
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number, iteratively.",
    "Explain in three sentences why the sky is blue.",
    "List the first ten prime numbers."
  )
  foreach ($q in $prompts) {
    $body = @{ model = "x"; temperature = 0; max_tokens = 300; messages = @(@{ role = "user"; content = $q }) } | ConvertTo-Json -Depth 5
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 600
    $ms = $sw.ElapsedMilliseconds
    $m = $r.choices[0].message
    "`n== $q  ($ms ms, $($r.usage.completion_tokens) tokens)" | Add-Content $Out
    if ($m.reasoning_content) { "[reasoning] $($m.reasoning_content)" | Add-Content $Out }
    "$($m.content)" | Add-Content $Out
  }
} finally {
  if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
  Get-Content $log -Tail 40 | Add-Content $Out
}
"`nDONE" | Add-Content $Out
