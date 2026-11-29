@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "SRC=E:\OpenTernary\runs\gemma4-qat-q4km-baseline-20260927-001\llama.cpp-c9064dded732d81f90b34e6b33d4fbd77cbfa058"
set "B=E:\OpenTernary\tools\llama-c9064dde-vulkan"
set "T=E:\OpenTernary\runs\gemma4-ptq-landscape-001\tools"
"C:\Program Files\AMD\ROCm\7.1\bin\clang++.exe" -O2 -std=c++17 -I"%SRC%\include" -I"%SRC%\ggml\include" "%T%\score_gguf_kl.cpp" -o "%T%\score_gguf_kl_vk.exe" "%B%\src\llama.lib" "%B%\ggml\src\ggml.lib" "%B%\ggml\src\ggml-base.lib" || exit /b 2
echo SCORER_OK
