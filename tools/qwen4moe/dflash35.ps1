param(
  [string]$Container = "E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx",
  [string]$Drafter = "E:\models\r4dx\qwen4-35b-a3b-dflash2-bf16.r4dx",
  [string]$Tokenizer = "E:\models\orcarouter\Qwen4-35B-A3B-abliterated",
  [string]$Prompts = "E:\models\r4dx\q4abl\smoke\prompts",
  [string[]]$Names = @("code", "explain", "thai"),
  [string[]]$Setups = @("1card", "tp2"),
  [string[]]$Configs = @("plain", "mtp2", "df4", "df5", "df7"),
  [int]$Tokens = 512,
  [string]$Out = "E:\models\r4dx\q4abl\dflash"
)
# Decode A/B of plain / MTP 2 / DFlash2 (k 4, 5, 7, p_min 0.3) on the trellis45 container, greedy, think on.
# "same" = the generated text equals the plain run's (speculation is lossless at temp 0).
$ErrorActionPreference = "Continue"
$env:R4DX_DIRECT_STORAGE = "0"
$env:R4DX_ALLOW_GPU0 = "1"
New-Item -ItemType Directory -Force $Out | Out-Null
$cli = "C:\Users\pay20\dev\r4dx\build\win-hip\src\cli\r4dx-cli.exe"
$res = Join-Path $Out "dflash.md"
"| setup | prompt | config | tok/s | vs plain | accept / per round | same as plain |`n|---|---|---|---:|---:|---|---|" | Out-File -Encoding utf8 $res
function Text($o) { ($o | Where-Object { $_ -notmatch '^\[' }) -join "`n" }
foreach ($setup in $Setups) {
  if ($setup -eq "1card") { $env:R4DX_Q4_DEVICES = "1,1"; $tp = 1 } else { Remove-Item Env:R4DX_Q4_DEVICES -ErrorAction SilentlyContinue; $tp = 2 }
  foreach ($n in $Names) {
    $plainText = $null; $plainRate = $null
    foreach ($c in $Configs) {
      $extra = switch -regex ($c) {
        "^plain$" { @() }
        "^mtp(\d+)$" { @("--mtp", $Matches[1]) }
        "^df(\d+)$" { @("--dflash", $Drafter, "--dflash-k", $Matches[1], "--dflash-p-min", "0.3") }
      }
      $o = & $cli --model $Container --tokenizer-dir $Tokenizer --dialect qwen4_moe --tp $tp --prompt-file (Join-Path $Prompts "$n.txt") `
        --think on --temperature 0 --max-tokens $Tokens --stats @extra 2>&1 | ForEach-Object { "$_" }
      $o | Out-File -Encoding utf8 (Join-Path $Out "$setup-$n-$c.log")
      $j = $o -join "`n"
      $m = [regex]::Match($j, 'decode: \d+ tok in [\d.]+s \(([\d.]+) tok/s')
      $rate = if ($m.Success) { [double]$m.Groups[1].Value } else { $null }
      $acc = [regex]::Match($j, '\(([\d.]+)% acceptance[^)]*\)|([\d.]+) tok/round|accepted[^\n]*?([\d.]+)%')
      $accs = if ($acc.Success) { $acc.Value } else { "" }
      $t = Text $o
      if ($c -eq "plain") { $plainText = $t; $plainRate = $rate }
      $same = if ($c -eq "plain") { "-" } elseif ($t -eq $plainText) { "yes" } else { "NO" }
      $vs = if ($rate -and $plainRate) { "{0:N2}x" -f ($rate / $plainRate) } else { "" }
      $line = if ($rate) { "| $setup | $n | $c | $rate | $vs | $accs | $same |" } else { "| $setup | $n | $c | FAIL exit $LASTEXITCODE | | | |" }
      $line | Out-File -Append -Encoding utf8 $res
    }
  }
}
Remove-Item Env:R4DX_Q4_DEVICES -ErrorAction SilentlyContinue
Get-Content $res
