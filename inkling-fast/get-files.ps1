# Shared by run-inkling.ps1 and run-inkling-native.ps1: lists the model files a start needs and does not find,
# asks once, and downloads them from Hugging Face with curl (resumes a .part file; HF_ENDPOINT selects a mirror).
function Get-MissingModelFiles([string]$ModelDir, [string[]]$Names) {
    $hf = if ($env:HF_ENDPOINT) { $env:HF_ENDPOINT.TrimEnd('/') } else { 'https://huggingface.co' }
    $fast = 'nahcmon/Inkling-2-Mini-Uncensored-fast-GGUF/resolve/main'; $native = 'nahcmon/Inkling-2-Mini-native-GGUF/resolve/main'
    $files = @{   # name = path on Hugging Face, size in GB
        'Inkling-2-Mini-Uncensored-fast.gguf' = @("$fast/Inkling-2-Mini-Uncensored-fast.gguf", 9.2)
        'Inkling-2-Mini-native-q8.gguf'       = @("$native/Inkling-2-Mini-native-q8.gguf", 17.5)
        'Inkling-2-Mini-native-mix.gguf'      = @("$native/Inkling-2-Mini-native-mix.gguf", 19.0)
        'mmproj-Inkling-2-Mini-Q8_0.gguf'     = @("$native/mmproj-Inkling-2-Mini-Q8_0.gguf", 0.3)
    }
    $missing = @($Names | Where-Object { -not (Test-Path (Join-Path $ModelDir $_)) })
    if (-not $missing) { return $true }
    Write-Host "Files this preset needs and that are not in ${ModelDir}:" -ForegroundColor Yellow
    $total = 0
    foreach ($f in $missing) { $total += $files[$f][1]; Write-Host ('  {0,-38} {1,5:N1} GB' -f $f, $files[$f][1]) }
    $answer = Read-Host ('Download them now from Hugging Face ({0:N1} GB)? [y/N]' -f $total)
    if ($answer -notmatch '^[yYjJ]') { Write-Host 'Not downloaded. Put the files into that folder, or name another one with -ModelDir.' -ForegroundColor Red; return $false }
    foreach ($f in $missing) {
        $target = Join-Path $ModelDir $f
        Write-Host "Downloading $f ..."
        & curl.exe -L --fail --retry 5 --retry-delay 5 -C - -o "$target.part" "$hf/$($files[$f][0])" | Out-Host
        if ($LASTEXITCODE -ne 0) { Write-Host "Download of $f stopped (curl exit code $LASTEXITCODE). Start again to resume it." -ForegroundColor Red; return $false }
        Move-Item "$target.part" $target
    }
    return $true
}
