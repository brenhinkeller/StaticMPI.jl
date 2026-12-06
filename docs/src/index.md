```@meta
CurrentModule = StaticMPI
```

# StaticMPI

Documentation for [StaticMPI](https://github.com/brenhinkeller/StaticMPI.jl): an interface to [MPI](https://www.mpi-forum.org/)
for standalone executables made with [StaticCompiler.jl](https://github.com/tshort/StaticCompiler.jl) and
[StaticTools.jl](https://github.com/brenhinkeller/StaticTools.jl). Its functions call the functions of an MPICH-compatible `libmpi`
directly, do not allocate (buffers are arrays of StaticTools, such as `mzeros` and `mfill`), and have the names of the C functions
(`MPI_Send`, `MPI_Allreduce`, ...), with Julian arguments: the buffer says the number of elements and their type, and what is
output is returned.

## Using it

A program is compiled with `compile_executable`, and linked against `libmpi` (and what it needs: `libhwloc`). The
[`MPICH_jll`](https://github.com/JuliaBinaryWrappers/MPICH_jll.jl) one does, and `MPICH_jll.mpiexec()` runs the
program on several ranks:

```julia
using StaticCompiler, StaticTools, StaticMPI, MPICH_jll

function hello(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1
    comm = MPI_COMM_WORLD
    printf((c"Hello from ", MPI_Comm_rank(comm), c" of ", MPI_Comm_size(comm), c" processors!\n"))
    MPI_Finalize()
    return 0
end

# The folders of libmpi and of what it needs: the linker has to find them on Linux, and the program when it runs
libdirs = unique([dirname(MPICH_jll.libmpi_path); filter(d -> !isempty(d) && !startswith(d, dirname(Sys.BINDIR)), split(MPICH_jll.LIBPATH[], ':'))])
compile_executable(hello, (Int, Ptr{Ptr{UInt8}}), "./";
    cflags = `-lmpi $(["-L$d" for d in libdirs]) $(["-Wl,-rpath,$d" for d in libdirs])`)

run(`$(MPICH_jll.mpiexec()) -np 4 ./hello`)
```

Buffers have to be alive until the operation that uses them is finished, and a `Ref` is for what is received into, or for a
status or a request, but not for what is only sent (the compiler can drop the stores to a `Ref` that nothing reads afterwards).
The functions that are not wrapped are in the `Mpich` submodule, with the types and the constants of MPICH.

## Functions

```@autodocs
Modules = [StaticMPI]
```
