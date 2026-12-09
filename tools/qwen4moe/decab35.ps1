param(
  [string]$EnvVar = "R4DX_Q4_DEC_FORK",   # A = $AValue, B = $BValue ("" = unset)
  [string]$AValue = "0",
  [string]$BValue = "",
  [string]$Container = "E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx",
  [string]$Tokenizer = "E:\models\orcarouter\Qwen4-35B-A3B-abliterated",
  [string]$Devices = "1,1",               # one card; "" = whatever --tp picks
  [int]$Tp = 1,
  [int]$Mtp = 0,
  [int]$Reps = 2
)
# Decode A/B for a runtime switch: greedy code + prose prompts, 512 tokens, tok/s per run and whether A and B emit the same text.
$ErrorActionPreference = "Continue"
$env:R4DX_DIRECT_STORAGE = "0"; $env:R4DX_ALLOW_GPU0 = "1"
if ($Devices) { $env:R4DX_Q4_DEVICES = $Devices } else { Remove-Item Env:R4DX_Q4_DEVICES -ErrorAction SilentlyContinue }
$cli = "C:\Users\pay20\dev\r4dx\build\win-hip\src\cli\r4dx-cli.exe"
$prompts = "E:\models\r4dx\q4abl\smoke\prompts"
foreach ($p in "code", "explain") {
  $text = @{}
  foreach ($side in "A", "B") {
    $val = if ($side -eq "A") { $AValue } else { $BValue }; if ($val) { Set-Item "Env:$EnvVar" $val } else { Remove-Item "Env:$EnvVar" -ErrorAction SilentlyContinue }
    $speeds = @()
    for ($i = 0; $i -lt $Reps; $i++) {
      $a = @("--model", $Container, "--tokenizer-dir", $Tokenizer, "--dialect", "qwen4_moe", "--tp", "$Tp", "--prompt-file", "$prompts\$p.txt",
             "--think", "on", "--temperature", "0", "--max-tokens", "512", "--stats")
      if ($Mtp) { $a += @("--mtp", "$Mtp") }
      $o = & $cli @a 2>&1 | ForEach-Object { "$_" }
      $m = [regex]::Match(($o -join "`n"), 'decode: (\d+) tok in [\d.]+s \(([\d.]+) tok/s\)')
      $speeds += [double]$m.Groups[2].Value
      $text[$side] = ($o | Where-Object { $_ -notmatch '^\[' }) -join "`n"
    }
    "{0,-8} {1} {2}=({3}) tok/s: {4}" -f $p, $side, $EnvVar, $(if ($val) { $val } else { "unset" }), (($speeds | ForEach-Object { "{0:N1}" -f $_ }) -join ", ")
  }
  "{0,-8} same text: {1}" -f $p, ($text["A"] -eq $text["B"])
}
Remove-Item "Env:$EnvVar" -ErrorAction SilentlyContinue
