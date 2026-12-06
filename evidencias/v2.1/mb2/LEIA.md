# MB2 no PC (Windows)

Compilar (no venv com ziglang):
    python -m ziglang cc -O3 -mavx2 -mfma -target x86_64-windows-gnu mb2_kernel.c -o mb2_kernel.exe
    python -m ziglang cc -O2 -target x86_64-windows-gnu mb2_io.c -o mb2_io.exe

Kernels (feche outros programas):
    mb2_kernel.exe 4
    mb2_kernel.exe 8

Rastro real de faltas no NVMe (arquivo de 3,4 GB no C:):
    mb2_io.exe create <pasta>\ext.bin
    para cada rastro em trace_c25.bin trace_c25_ref.bin trace_c50.bin:
        mb2_io.exe run ext.bin <rastro> camada 32
        mb2_io.exe run ext.bin <rastro> fluxo 4
        mb2_io.exe run ext.bin <rastro> fluxo 16
        mb2_io.exe run ext.bin <rastro> fluxo 32
