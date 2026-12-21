#Requires -Version 5.1
<#
.SYNOPSIS
    Build glimmer-turbo (base patch + Q4_US layered patch) on Windows with CUDA and MSVC.
.EXAMPLE
    .\install.ps1 -BuildOnly
    .\install.ps1 -Preset ud -ModelsDir .\models -MmprojDir .\mmproj
#>
param(
    [ValidateSet("ud", "int4")]
    [string]$Preset = "ud",
    [switch]$BuildOnly,
    [string]$ModelsDir = "",
    [string]$MmprojDir = "",
    [string]$CudaArch = "",
    [int]$ClMpCount = 12
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# Load versions.env
$Ver = @{}
Get-Content (Join-Path $Root "versions.env") | ForEach-Object {
    $line = $_.Trim()
    if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
        $k, $v = $line.Split("=", 2)
        $Ver[$k.Trim()] = $v.Trim()
    }
}

if (-not $ModelsDir) { $ModelsDir = Join-Path $Root "models" }
if (-not $MmprojDir) { $MmprojDir = Join-Path $Root "mmproj" }

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $cmakeCandidates = @(
        "C:\Program Files\CMake\bin",
        "C:\Program Files (x86)\CMake\bin"
    )
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPaths = & $vswhere -all -products * -property installationPath 2>$null
        foreach ($vp in $vsPaths) {
            $cmakeCandidates += (Join-Path $vp "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin")
        }
    }
    foreach ($dir in $cmakeCandidates) {
        if (Test-Path (Join-Path $dir "cmake.exe")) {
            $env:PATH = "$dir;$env:PATH"
            break
        }
    }
}

foreach ($cmd in @("git", "cmake", "nvidia-smi")) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        throw "'$cmd' is missing. Install it and ensure it is on PATH."
    }
}

# Detect CUDA architecture if not specified
if (-not $CudaArch) {
    $gpuInfo = (& nvidia-smi --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits | Select-Object -First 1).Split(",")
    $cap = $gpuInfo[0].Trim()
    $mem = [int]$gpuInfo[1].Trim()
    $CudaArch = $cap.Replace(".", "")
    if ([int]$CudaArch -lt 80) {
        throw "GPU compute capability is $cap; kernels require 8.0 or newer (RTX 30 series and up)."
    }
    if ([int]$CudaArch -ne 86) {
        Write-Host "note: kernels were tuned on compute capability 8.6 (RTX 3090); detected $cap" -ForegroundColor Yellow
    }
    if ($mem -lt 23000) {
        Write-Host "warning: detected $mem MiB VRAM; 320K context + GPU mmproj needs ~22.4 GiB." -ForegroundColor Yellow
    }
}

$LlamaDir = Join-Path $Root "llama.cpp"
if (-not (Test-Path (Join-Path $LlamaDir ".git"))) {
    Write-Host "== fetching llama.cpp $($Ver['LLAMA_COMMIT'].Substring(0,9))"
    $TmpDir = Join-Path $Root "llama.cpp.tmp"
    if (Test-Path $TmpDir) { Remove-Item -Recurse -Force $TmpDir }
    git init -q $TmpDir
    git -C $TmpDir fetch -q --depth 1 $Ver["LLAMA_REPO"] $Ver["LLAMA_COMMIT"]
    git -C $TmpDir -c advice.detachedHead=false -c core.autocrlf=false checkout -q FETCH_HEAD
    Move-Item $TmpDir $LlamaDir
}

# Compute combined SHA256 of layered patches
$BasePatch = Join-Path $Root "patches\glimmer-turbo.patch"
$W8Patch   = Join-Path $Root "patches\glimmer-w8-attn.patch"
$Q4usPatch = Join-Path $Root "patches\q4-us.patch"
$CombinedBytes = [System.IO.File]::ReadAllBytes($BasePatch) + [System.IO.File]::ReadAllBytes($W8Patch) + [System.IO.File]::ReadAllBytes($Q4usPatch)
$Sha = [System.BitConverter]::ToString(
    [System.Security.Cryptography.SHA256]::Create().ComputeHash($CombinedBytes)
).Replace("-", "").ToLower()

$StampFile = Join-Path $LlamaDir ".glimmer-turbo"
$CurrentStamp = if (Test-Path $StampFile) { (Get-Content $StampFile -Raw).Trim() } else { "" }

if ($CurrentStamp -ne $Sha) {
    Write-Host "== applying layered patches (glimmer-turbo.patch + glimmer-w8-attn.patch + q4-us.patch)"
    git -C $LlamaDir reset -q --hard $Ver["LLAMA_COMMIT"]
    git -C $LlamaDir clean -fdq -e build
    git -C $LlamaDir apply --whitespace=nowarn $BasePatch
    git -C $LlamaDir apply --whitespace=nowarn $W8Patch
    git -C $LlamaDir apply --whitespace=nowarn $Q4usPatch
    Set-Content -Path $StampFile -Value $Sha -NoNewline
}

Write-Host "== configuring CMake (CUDA arch: $CudaArch)"
$BuildDir = Join-Path $LlamaDir "build"
$LogFile = Join-Path $Root "build.log"
$prevEap = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & cmake -S $LlamaDir -B $BuildDir `
        -DCMAKE_BUILD_TYPE=Release `
        -DGGML_CUDA=ON `
        -DCMAKE_CUDA_ARCHITECTURES="$CudaArch" 2>&1 | Out-File -FilePath $LogFile -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Get-Content $LogFile -Tail 30
        throw "CMake configure failed. See build.log for details."
    }

    Write-Host "== building llama-server (Release, CL_MPcount=$ClMpCount; see build.log)"
    & cmake --build $BuildDir --config Release --target llama-server -- /nr:false /m:1 /p:CL_MPcount=$ClMpCount /v:minimal 2>&1 | Out-File -FilePath $LogFile -Encoding utf8 -Append
    if ($LASTEXITCODE -ne 0) {
        Get-Content $LogFile -Tail 30
        throw "Build failed. See build.log for details."
    }
} finally {
    $ErrorActionPreference = $prevEap
}

if (-not $BuildOnly) {
    New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
    if ($Preset -eq "int4") {
        foreach ($pair in @(
            @($Ver["TARGET"], $Ver["TARGET_SHA"]),
            @($Ver["DRAFT"],  $Ver["DRAFT_SHA"])
        )) {
            $dest = Join-Path $ModelsDir $pair[0]
            if (-not (Test-Path $dest)) {
                Write-Host "== downloading $($pair[0])"
                $part = "$dest.part"
                curl.exe -fL --retry 5 -C - -o $part "$($Ver['HF_BASE'])/$($pair[0])"
                $got = (Get-FileHash $part -Algorithm SHA256).Hash.ToLower()
                if ($got -ne $pair[1]) { throw "$part SHA256 mismatch (expected $($pair[1]), got $got)" }
                Move-Item $part $dest
            }
        }
    } else {
        New-Item -ItemType Directory -Force -Path $MmprojDir | Out-Null
        $hf = Get-Command hf -ErrorAction SilentlyContinue
        if (-not $hf) { $hf = Get-Command huggingface-cli -ErrorAction SilentlyContinue }
        if (-not $hf) {
            throw "Install huggingface_hub ('pip install -U huggingface_hub') or download $($Ver['TARGET_UD']), $($Ver['DRAFT_UD']), $($Ver['MMPROJ_UD']) from $($Ver['UNSLOTH_HF_REPO']) manually and re-run with -BuildOnly."
        }
        Write-Host "== downloading Unsloth UD-Q4_K_XL + Q4_K_M preset from $($Ver['UNSLOTH_HF_REPO'])"
        if (-not (Test-Path (Join-Path $ModelsDir $Ver["TARGET_UD"]))) {
            & $hf.Source download $Ver["UNSLOTH_HF_REPO"] $Ver["TARGET_UD"] --local-dir $ModelsDir
        }
        if (-not (Test-Path (Join-Path $ModelsDir $Ver["DRAFT_UD"]))) {
            & $hf.Source download $Ver["UNSLOTH_HF_REPO"] $Ver["DRAFT_UD"] --local-dir $ModelsDir
        }
        if (-not (Test-Path (Join-Path $MmprojDir $Ver["MMPROJ_UD"]))) {
            & $hf.Source download $Ver["UNSLOTH_HF_REPO"] $Ver["MMPROJ_UD"] --local-dir $MmprojDir
        }
    }
}

Write-Host "done. Start the server with: .\run.bat" -ForegroundColor Green
