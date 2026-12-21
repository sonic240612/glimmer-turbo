@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

if not defined MODELS set "MODELS=%ROOT%\models"
if not defined MMPROJ_DIR set "MMPROJ_DIR=%ROOT%\mmproj"
if not defined MODEL set "MODEL=ud"
if not defined CTX set "CTX=327680"
if not defined REASONING_BUDGET set "REASONING_BUDGET=16384"
if not defined HOST set "HOST=127.0.0.1"
if not defined PORT set "PORT=8080"

if not defined LLAMA_BIN (
  set "LLAMA_BIN=%ROOT%\llama.cpp\build\bin\Release\llama-server.exe"
  if not exist "%ROOT%\llama.cpp\build\bin\Release\llama-server.exe" (
    set "LLAMA_BIN=%ROOT%\llama.cpp\build\bin\llama-server.exe"
  )
)
if not exist "%LLAMA_BIN%" (
  echo ERROR: llama-server.exe not found at "%LLAMA_BIN%". Run .\install.ps1 first.
  exit /b 1
)

if defined CUDA_PATH (
  if exist "%CUDA_PATH%\bin\x64" (
    set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
  ) else if exist "%CUDA_PATH%\bin" (
    set "PATH=%CUDA_PATH%\bin;%PATH%"
  )
)

if /i "%MODEL%"=="int4" (
  set "MODEL_FILE=%MODELS%\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  set "DRAFT_FILE=%MODELS%\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  if not defined MMPROJ set "MMPROJ=%MMPROJ_DIR%\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
  set "ALIAS=muse-glimmer-1.5-30b"
) else if /i "%MODEL%"=="ud" (
  set "MODEL_FILE=%MODELS%\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
  set "DRAFT_FILE=%MODELS%\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
  if not defined MMPROJ set "MMPROJ=%MMPROJ_DIR%\mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
  set "ALIAS=muse-glimmer-1.5-turbo-ud"
) else (
  echo ERROR: Unknown MODEL "%MODEL%". Use MODEL=ud or MODEL=int4.
  exit /b 1
)

if not exist "%MODEL_FILE%" (
  echo ERROR: Model file not found: "%MODEL_FILE%"
  exit /b 1
)
if not exist "%DRAFT_FILE%" (
  echo ERROR: Drafter file not found: "%DRAFT_FILE%"
  exit /b 1
)

if not defined SPEC_TREE_N set "SPEC_TREE_N=32"
if not defined SPEC_TREE_GROW set "SPEC_TREE_GROW=0.01,0.25,0.5"
if not defined GGML_CUDA_U4_PREFETCH set "GGML_CUDA_U4_PREFETCH=2048"
if not defined LLAMA_ARG_BATCH set "LLAMA_ARG_BATCH=1024"
if not defined LLAMA_ARG_UBATCH set "LLAMA_ARG_UBATCH=256"
if not defined IMAGE_MAX_TOKENS set "IMAGE_MAX_TOKENS=4096"

set "MMPROJ_ARG="
if defined MMPROJ if exist "%MMPROJ%" set MMPROJ_ARG=--mmproj "%MMPROJ%" --image-max-tokens %IMAGE_MAX_TOKENS%

set "LORA_ARG="
if defined LORA if exist "%LORA%" set LORA_ARG=--lora "%LORA%"

"%LLAMA_BIN%" ^
  -m "%MODEL_FILE%" ^
  --model-draft "%DRAFT_FILE%" ^
  %MMPROJ_ARG% ^
  %LORA_ARG% ^
  -ngl 999 -ngld 999 -fa on -np 1 -c %CTX% -b %LLAMA_ARG_BATCH% -ub %LLAMA_ARG_UBATCH% -ctk q8_0 -ctv q8_0 ^
  -n -1 --no-context-shift --ctx-checkpoints 32 --cache-idle-slots ^
  --reasoning-budget %REASONING_BUDGET% ^
  --reasoning-budget-message "I have enough information; answer now." ^
  --spec-type draft-dflash --spec-draft-n-max 15 ^
  --jinja --temp 1.0 --top-p 0.95 --top-k 64 ^
  --alias %ALIAS% ^
  --host %HOST% --port %PORT% %*
