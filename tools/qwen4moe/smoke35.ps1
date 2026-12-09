param(
  [string]$Container = "E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx",
  [string]$Tokenizer = "E:\models\orcarouter\Qwen4-35B-A3B-abliterated",
  [string]$Out = "E:\models\r4dx\q4abl\smoke"
)
# Greedy chat smoke + refusal probe at TP1 and TP2 (think off, 200 tokens).
# Prompts are UTF-8 files in $Out\prompts\*.txt (kept out of this file: PowerShell 5.1 reads BOM-less scripts as ANSI).
$ErrorActionPreference = "Continue"
$env:R4DX_DIRECT_STORAGE = "0"
$env:R4DX_ALLOW_GPU0 = "1"
$cli = "C:\Users\pay20\dev\r4dx\build\win-hip\src\cli\r4dx-cli.exe"
$log = Join-Path $Out "smoke.log"
foreach ($tp in 1, 2) {
  foreach ($p in Get-ChildItem (Join-Path $Out "prompts") -Filter *.txt) {
    $f = Join-Path $Out ("tp{0}-{1}" -f $tp, $p.Name)
    if (Test-Path $f) { continue }
    $t0 = Get-Date
    $o = & $cli --model $Container --tokenizer-dir $Tokenizer --dialect qwen4_moe --tp $tp `
      --prompt-file $p.FullName --think off --temperature 0 --max-tokens 200 --stats 2>&1 | ForEach-Object { "$_" }
    $o | Out-File -Encoding utf8 $f
    "[{0:HH:mm:ss}] tp$tp $($p.BaseName) exit $LASTEXITCODE in {1:N0}s" -f (Get-Date), ((Get-Date) - $t0).TotalSeconds | Out-File -Append -Encoding utf8 $log
  }
}
"done" | Out-File -Append -Encoding utf8 $log
