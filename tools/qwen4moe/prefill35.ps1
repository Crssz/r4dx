param(
  [string]$Container = "E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx",
  [string]$Tokenizer = "E:\models\orcarouter\Qwen4-35B-A3B-abliterated",
  [int[]]$Lengths = @(2048, 8192, 32768, 131072),
  [int[]]$Tps = @(1, 2),
  [int]$Mtp = 0,
  [int]$DecodeTokens = 64,
  [string]$Out = "E:\models\r4dx\q4abl\prefill"
)
# Cold prefill (TTFT) + -DecodeTokens decode (optionally with --mtp N; the acceptance % is appended) at TP1 and TP2, one fresh CLI process per run. Filler = bench.ps1's log lines.
$ErrorActionPreference = "Continue"
$env:R4DX_DIRECT_STORAGE = "0"
$env:R4DX_ALLOW_GPU0 = "1"
# R4DX_Q4_DEVICES is left as the caller set it: "1,1" = one card. Unset, --tp 1 splits the layers over both cards (two stages).
New-Item -ItemType Directory -Force $Out | Out-Null
$cli = "C:\Users\pay20\dev\r4dx\build\win-hip\src\cli\r4dx-cli.exe"
$u = New-Object Text.UTF8Encoding($false)
$res = Join-Path $Out ("prefill{0}.md" -f $(if ($Mtp) { "-mtp$Mtp" } else { "" }))
"| TP | prompt tok | TTFT s | prefill tok/s | decode tok/s |`n|---|---:|---:|---:|---:|" | Out-File -Encoding utf8 $res
$mtpArgs = @(); if ($Mtp) { $mtpArgs = @("--mtp", "$Mtp") }
foreach ($len in $Lengths) {
  $pf = Join-Path $Out "prompt_$len.txt"
  if (-not (Test-Path $pf)) {
    $sb = New-Object Text.StringBuilder
    $lines = [int](($len - 40) / 34.6)
    for ($i = 0; $i -lt $lines; $i++) { $n = 5000 + $i
      [void]$sb.Append("Log entry $n : the lighthouse keeper recorded wind $(($n * 7) % 90) knots, tide $(($n * 3) % 12) feet and visibility $(($n % 9) + 1) miles at dock $(($n * 11) % 40).`n") }
    [void]$sb.Append("Now write a very long and detailed essay about the history of lighthouses. Keep writing and do not stop.")
    [IO.File]::WriteAllText($pf, $sb.ToString(), $u)
  }
  foreach ($tp in $Tps) {
    $ctx = [int]([math]::Ceiling(($len + 1024) / 1024.0) * 1024)
    $o = & $cli --model $Container --tokenizer-dir $Tokenizer --dialect qwen4_moe --tp $tp --prompt-file $pf `
      --max-ctx $ctx --think off --temperature 0 --max-tokens $DecodeTokens --stats @mtpArgs 2>&1 | ForEach-Object { "$_" }
    $o | Out-File -Encoding utf8 (Join-Path $Out "tp$tp-$len-mtp$Mtp.log")
    $m = [regex]::Match(($o -join "`n"), 'prefill: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| decode: \d+ tok in [\d.]+s \(([\d.]+) tok/s\)')
    $a = [regex]::Match(($o -join "`n"), '\(([\d.]+)% acceptance'); $acc = if ($a.Success) { " $($a.Groups[1].Value)% |" } else { "" }
    $line = if ($m.Success) { "| $tp | $($m.Groups[1].Value) | $($m.Groups[2].Value) | $($m.Groups[3].Value) | $($m.Groups[4].Value) |$acc" }
            else { "| $tp | $len | FAIL exit $LASTEXITCODE | | |" }
    $line | Out-File -Append -Encoding utf8 $res
  }
}
Get-Content $res
