# Inkling-2-Mini with its ORIGINAL weights (experts as released: NVFP4 / FP8, nothing re-quantized) on one 12 GB NVIDIA GPU.
# The 15 GB of experts stay in page-locked RAM; the GPU keeps the most used ones in a VRAM cache and fetches the rest
# over PCIe when a token needs them. Slower than the 9 GB "fast" quant (run-inkling.ps1, ~80 tok/s), but as close to the
# original model as this card allows. Text and images, one chat at a time. Needs ~17 GB of free RAM.
# Model files: https://huggingface.co/nahcmon/Inkling-2-Mini-native-GGUF (next to this script, or -ModelDir <folder>).
#
#   .\run-inkling-native.ps1                 # Lossless: original experts, Q8 trunk, q8 KV, 64k: ~43 tok/s, prompts ~1,050 tok/s, top-1 98.3 %
#   .\run-inkling-native.ps1 -Mode Exact     # BF16 trunk, F16 KV, 15-bit activations, strict F32 math: ~31 tok/s, prompts ~850 tok/s, top-1 99.0 %
#                                             (99 % is the model's numerical noise floor: two exact runs with different batch sizes agree 99.15 %)
#   .\run-inkling-native.ps1 -Ctx 32768      # smaller context = more VRAM for the expert cache = faster
#   .\run-inkling-native.ps1 -NoVision     # text only: needs no mmproj file and gives its 400 MiB of VRAM to the expert cache (~2 tok/s faster)
#   .\run-inkling-native.ps1 -Foreground     # run in this window (Ctrl+C to stop)
# Stop it with .\stop-inkling-native.ps1
# One click: start.bat in the repository root (presets Lossless and Exact). Missing files can be downloaded from the prompt.
param(
    [ValidateSet('Lossless', 'Exact')][string]$Mode = 'Lossless',
    [int]$Ctx = 65536,
    [int]$CacheMiB = 0,      # VRAM for the expert cache; 0 = the tested value for the mode at 64k
    [switch]$NoVision,       # text only (the vision file is then not needed)
    [switch]$Foreground,
    [int]$Port = 8080,
    [switch]$LocalOnly,
    [switch]$Open,           # open the web UI in the browser when the server is ready
    [string]$ModelDir = $PSScriptRoot,
    [string]$Engine = (Join-Path $PSScriptRoot "..\build-cuda\bin\llama-server.exe")
)

$exe     = (Resolve-Path $Engine).Path
$pidFile = Join-Path $PSScriptRoot "inkling-native.pid"
$logFile = Join-Path $PSScriptRoot "inkling-native.log"

if (Test-Path $pidFile) {
    $old = Get-Process -Id ([int](Get-Content $pidFile -Raw).Trim()) -ErrorAction SilentlyContinue
    if ($old -and $old.Path -eq $exe) {
        Write-Host "Server already running (PID $($old.Id)). Run .\stop-inkling-native.ps1 first to change the settings." -ForegroundColor Yellow
        if ($Open) { Start-Process "http://127.0.0.1:$Port"; exit 0 }
        exit 1
    }
}

Remove-Item Env:GGML_CUDA_FLOAT_ACT, Env:GGML_CUDA_EXACT, Env:GGML_CUDA_EXACT_PART, Env:GGML_CUDA_CUBLAS_COMPUTE_TYPE, Env:GGML_CUDA_CUBLAS_PEDANTIC -ErrorAction SilentlyContinue

if ($Mode -eq 'Exact') {
    $model = Join-Path $ModelDir "Inkling-2-Mini-native-mix.gguf"   # original experts, every other tensor BF16
    $kv    = 'f16'
    $cache = 3400
    $kvMiBPerToken = 0.03125   # F16 KV of the global-attention layers
    # two 8-bit planes for the activations of the expert kernels (15-bit precision) and IEEE F32 matmuls for the trunk
    $env:GGML_CUDA_FLOAT_ACT = '2'; $env:GGML_CUDA_CUBLAS_COMPUTE_TYPE = 'f32'; $env:GGML_CUDA_CUBLAS_PEDANTIC = '1'
} else {
    $model = Join-Path $ModelDir "Inkling-2-Mini-native-q8.gguf"    # original experts, trunk Q8_0
    $kv    = 'q8_0'
    $cache = 5600
    $kvMiBPerToken = 0.0166    # q8_0 KV
}
# the tested cache sizes are for 64k; a smaller context frees KV memory for more cached experts (and the other way round)
$cache = [int][Math]::Max(600, $cache + (65536 - $Ctx) * $kvMiBPerToken)
if ($CacheMiB -gt 0) { $cache = $CacheMiB }
# missing files: list them, ask once, download (get-files.ps1)
. (Join-Path $PSScriptRoot 'get-files.ps1')
$need = @((Split-Path $model -Leaf)); if (-not $NoVision) { $need += 'mmproj-Inkling-2-Mini-Q8_0.gguf' }
if (-not (Get-MissingModelFiles $ModelDir $need)) { exit 1 }
if (-not (Test-Path $model)) { Write-Host "Model not found: $model" -ForegroundColor Red; exit 1 }
# images: the vision tower runs on the GPU and takes 400 MiB that the expert cache would otherwise get
$mmproj = Join-Path $ModelDir "mmproj-Inkling-2-Mini-Q8_0.gguf"
if (-not $NoVision) {
    if (-not (Test-Path $mmproj)) { Write-Host "Vision file not found: $mmproj  (download it, or start with -NoVision for text only)" -ForegroundColor Red; exit 1 }
    if ($CacheMiB -le 0) { $cache = [int][Math]::Max(600, $cache - 400) }
}

$args2 = @('-m', $model, '-c', "$Ctx", '--jinja', '-ngl', '99', '--fit', 'off', '-fa', 'on', '-np', '1',
           '-ot', '_exps\.weight=CUDA_Host', '--moe-cache-mib', "$cache", '--moe-cache-cpu-share', '0',
           '-ub', '2048', '-b', '2048', '-t', '6', '-ctk', $kv, '-ctv', $kv, '-bs',
           '--ctx-checkpoints', '2', '--cache-ram', '0', '--alias', 'inkling-2-mini',
           '--temp', '1.0', '--top-p', '1.0', '--top-k', '0', '--min-p', '0.0',
           '--host', $(if ($LocalOnly) { '127.0.0.1' } else { '0.0.0.0' }), '--port', "$Port")

if (-not $NoVision) { $args2 += @('--mmproj', $mmproj) }

if ($Foreground) { & $exe @args2; exit $LASTEXITCODE }

$p = Start-Process -FilePath $exe -ArgumentList $args2 -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $logFile -RedirectStandardError "$logFile.err"
$p.Id | Set-Content $pidFile
Write-Host "Starting Inkling-2-Mini native ($Mode, $Ctx context, expert cache $cache MiB, images $(if ($NoVision) { 'off' } else { 'on' }), PID $($p.Id))..." -NoNewline
while ($true) {
    if ($p.HasExited) { Write-Host " FAILED. See $logFile.err" -ForegroundColor Red; Remove-Item $pidFile -Force; exit 1 }
    try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq 'ok') { break } } catch {}
    Start-Sleep -Milliseconds 500; Write-Host "." -NoNewline
}
Write-Host " ready." -ForegroundColor Green
Write-Host "Web UI / API: http://127.0.0.1:$Port   (OpenAI API base: http://127.0.0.1:$Port/v1)"
if (-not $LocalOnly) {
    $lan = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
           Where-Object { $_.PrefixOrigin -in 'Dhcp', 'Manual' -and $_.IPAddress -notlike '169.254.*' -and $_.IPAddress -ne '127.0.0.1' -and $_.InterfaceAlias -notlike 'vEthernet*' }
    foreach ($a in $lan) { Write-Host "From other devices on your network: http://$($a.IPAddress):$Port   ($($a.InterfaceAlias))  - no password, anyone on the network can use it" -ForegroundColor Cyan }
}
Write-Host "Stop with: .\stop-inkling-native.ps1"
if ($Open) { Start-Process "http://127.0.0.1:$Port" }
