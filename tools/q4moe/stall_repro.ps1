# Repro for the qwen4moe intermittent slow decode mode (docs/qwen4moe-perf-next.md, "Intermittent slow mode").
# The symptom: about 1 process in 10 decodes at ~43 tok/s instead of ~135, with an 11 ms PLE wait.
# This script runs N separate bench processes. Each one loads the model, prefills -Tokens and decodes -Decode
# greedy tokens, with R4DX_Q4_PROFILE=1 so the mean per-step breakdown is printed.
# One line per run goes to $Out\runs.tsv; the full logs are kept as $Out\run_NN.log.
#
#   .\tools\q4moe\stall_repro.ps1 -Runs 20 -Tp 2
param(
  [int]$Runs = 20,
  [int]$Tp = 2,
  [int]$Tokens = 4096,
  [int]$Decode = 512,
  [string]$Container = "E:\models\r4dx\qwen4-35b-a3b-uncensored-mxfp8-head8-mtp-vision.r4dx",
  [string]$Out = "E:\models\r4dx\q4moe\stalls\repro",
  [hashtable]$Env = @{},
  [string]$Drive = "E:"
)
$ErrorActionPreference = "Stop"
Set-Location C:\Users\pay20\dev\r4dx
New-Item -ItemType Directory -Force $Out | Out-Null
if (Get-Process r4dx-server -ErrorAction SilentlyContinue) { throw "r4dx-server is running: stop it first" }
$exe = ".\build\win-hip\tests\model\qwen4moe\tool_q4moe_prefill_bench.exe"
if (-not (Test-Path $exe)) { $exe = (Get-ChildItem build\win-hip -Recurse -Filter tool_q4moe_prefill_bench.exe | Select-Object -First 1).FullName }
$env:HIP_VISIBLE_DEVICES = if ($Tp -eq 2) { $null } else { "1" }
$env:R4DX_Q4_PROFILE = "1"
foreach ($k in $Env.Keys) { Set-Item "env:$k" $Env[$k] }
$ErrorActionPreference = "Continue"  # the bench writes progress to stderr
$tsv = Join-Path $Out "runs.tsv"
if (-not (Test-Path $tsv)) { "run`tstart`tdecode_tok_s`tttft_s`tprofile" | Out-File -Encoding utf8 $tsv }
for ($r = 1; $r -le $Runs; $r++) {
  $log = Join-Path $Out ("run_{0:D2}.log" -f $r)
  $t0 = Get-Date
  # Sample, once a second while the bench runs, the processes reading the most bytes and the E: drive's reads/s.
  $ioLog = Join-Path $Out ("run_{0:D2}.io.txt" -f $r)
  $sampler = Start-Job -ArgumentList $ioLog, $Drive -ScriptBlock {
    param($path, $drv)
    while ($true) {
      $c = Get-Counter -Counter '\Process(*)\IO Read Bytes/sec', "\LogicalDisk($drv)\Disk Reads/sec", "\LogicalDisk($drv)\Avg. Disk sec/Read" -ErrorAction SilentlyContinue
      $t = (Get-Date).ToString('HH:mm:ss')
      $disk = ($c.CounterSamples | Where-Object Path -like "*logicaldisk($($drv.ToLower()))*" | ForEach-Object { "{0}={1:N4}" -f ($_.Path -replace '.*\\', ''), $_.CookedValue }) -join ' '
      $top = $c.CounterSamples | Where-Object { $_.Path -like '*\process(*' -and $_.InstanceName -notin '_total', 'idle' -and $_.CookedValue -gt 1MB } |
        Sort-Object CookedValue -Descending | Select-Object -First 4 | ForEach-Object { "{0} {1:N0}MB/s" -f $_.InstanceName, ($_.CookedValue / 1MB) }
      "$t | $disk | $($top -join ', ')" | Out-File -Append -Encoding utf8 $path
    }
  }
  # cmd redirection: PowerShell's own would wrap the stderr lines at the console width
  cmd /c "`"$exe`" --container `"$Container`" --tp $Tp --tokens $Tokens --segment $Tokens --decode $Decode --warmup 1 > `"$log`" 2>&1"
  Stop-Job $sampler; Remove-Job $sampler
  $txt = Get-Content $log -Raw
  $dec = if ($txt -match 'decode at ctx \d+: \d+ tok in [\d.]+ s = ([\d.]+) tok/s') { $Matches[1] } else { "?" }
  $ttft = if ($txt -match 'TTFT \(prefill \d+ tok\): ([\d.]+) s') { $Matches[1] } else { "?" }
  $prof = (Select-String -Path $log -Pattern 'decode profile, mean of' | Select-Object -Last 1).Line -replace '^.*\(ms\): ', ''
  "$r`t$($t0.ToString('s'))`t$dec`t$ttft`t$prof" | Out-File -Append -Encoding utf8 $tsv
  Write-Host "run $r : decode $dec tok/s, ttft $ttft s"
}
