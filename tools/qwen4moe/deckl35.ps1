param(
  [Parameter(Mandatory = $true)][string]$Name,      # output dir name under q4abl\gate\
  [string]$Env = "",                                 # "VAR=value;VAR2=value" set for the dump
  [string]$Container = "E:\models\r4dx\qwen4-35b-a3b-abl-trellis45.r4dx",
  [string]$Golden = "E:\models\r4dx\q4abl\ref-fp32\golden",
  [int]$TailRows = 256,
  [string]$Device = "1"
)
# Decode-path KL (docs/qwen4moe-trellis425.md): the last -TailRows rows of every chat + raw segment through DecodeStep on
# one card, scored against the fp32 reference by tail_kl35.py (chat on the score mask, raw on every row).
$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Repo
$Py = "D:\venvs\r4dx-rocm10\Scripts\python.exe"
$Tool = "build\win-hip\tests\model\tool_teacher_forced_logprobs.exe"
$Out = Join-Path "E:\models\r4dx\q4abl\gate" $Name
New-Item -ItemType Directory -Force $Out | Out-Null
$chat = Join-Path $Repo "tools\reference\kl_corpus\chat_qwen4.json"
$raw = Join-Path $Out "tokens_qwen4_raw.json"
& $Py -I -c "import json; d=json.load(open(r'$Repo\tools\reference\kl_corpus\tokens_qwen4.json',encoding='utf-8')); [s.__setitem__('name','raw_'+s['name']) for s in d['segments']]; json.dump(d,open(r'$raw','w',encoding='utf-8'))"
$env:HIP_VISIBLE_DEVICES = $Device; $env:R4DX_DIRECT_STORAGE = "0"
Remove-Item Env:R4DX_Q4_DEVICES -ErrorAction SilentlyContinue
$set = @()
foreach ($kv in ($Env -split ';' | Where-Object { $_ })) { $k, $v = $kv -split '=', 2; Set-Item "Env:$k" $v; $set += $k }
foreach ($tk in $chat, $raw) {
  & $Tool --model $Container --layout trellis --tokens $tk --out-dir $Out --max-ctx 8192 --vision off --quiet `
    --tail-rows $TailRows --tail-path decode 2>&1 | ForEach-Object { "$_" } | Select-Object -Last 1
}
foreach ($k in $set) { Remove-Item "Env:$k" }
$env:HIP_VISIBLE_DEVICES = ""
$c = & $Py -I tools\reference\qwen4moe\tail_kl35.py --ref-dir $Golden --test-dir $Out --use-score-mask --exclude-prefix raw_ --out (Join-Path $Out "tail_chat.json") | Select-Object -Last 1
$r = & $Py -I tools\reference\qwen4moe\tail_kl35.py --ref-dir $Golden --test-dir $Out --prefix raw_ --out (Join-Path $Out "tail_raw.json") | Select-Object -Last 1
"[$Name] chat: $c"
"[$Name] raw:  $r"
