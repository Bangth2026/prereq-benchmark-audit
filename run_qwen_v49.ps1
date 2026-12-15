# Hai lan chay Qwen2.5-7B-Instruct, prompt dang ky, Q4_K_M, tren CPU (Manuscript v49, Bang 10 hang 2).
# Cach dung (PowerShell, tu thu muc goc cua kho ma prereq-benchmark-audit):
#   powershell -ExecutionPolicy Bypass -File run_qwen_v49.ps1 -Threads 4 -GgufDir D:\models\qwen-gguf
param([int]$Threads = 4, [string]$GgufDir = "$PWD\gguf")
$ErrorActionPreference = "Stop"
$env:AUDIT_WORK = (Get-Location).Path
$env:PAIRAUDIT = (Get-Location).Path
$env:GGUF_DIR = $GgufDir
$D = "results/v48/llm_cpu"
if (-not (Test-Path "$GgufDir/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf")) {
  Write-Host "Chua co GGUF. Tai ve bang lenh:"
  Write-Host "  huggingface-cli download Qwen/Qwen2.5-7B-Instruct-GGUF qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf --local-dir `"$GgufDir`""
  exit 1
}
Write-Host "== Buoc 0: chuan bi danh sach cap =="
python scripts/v49/v49_qwen_prepare.py
Write-Host "== Buoc 1: kiem tra moi truong (20 cap da cham o v48) =="
if (Test-Path "$D/check_p0.jsonl") { Remove-Item "$D/check_p0.jsonl" }
python scripts/v48/llm_cpu/run_llm.py qwen p0 "$D/pairs_to_score.csv" "$D/check_p0.jsonl" $Threads 20
python scripts/v49/v49_qwen_check_env.py
Write-Host "== Lan chay 1: 375 cap matched (khoang 15 phut) =="
python scripts/v48/llm_cpu/run_llm.py qwen p0 "$D/pairs_matched.csv" "$D/out_qwen_p0.jsonl" $Threads
Write-Host "== Lan chay 2: phan con lai cua mau 1.885 cap (khoang 1 gio) =="
python scripts/v48/llm_cpu/run_llm.py qwen p0 "$D/pairs_to_score.csv" "$D/out_qwen_p0.jsonl" $Threads
Write-Host "== Danh gia =="
python scripts/v49/v49_qwen_q4_eval.py
Write-Host "Xong. Gui tep results/v49/qwen_q4_fill.md cho Claude de dien vao ban thao."
