# StaticMPI

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://brenhinkeller.github.io/StaticMPI.jl/dev/)
[![CI](https://github.com/brenhinkeller/StaticMPI.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/brenhinkeller/StaticMPI.jl/actions/workflows/CI.yml)
[![CI (Julia nightly)](https://github.com/brenhinkeller/StaticMPI.jl/workflows/CI%20(Julia%20nightly)/badge.svg)](https://github.com/brenhinkeller/StaticMPI.jl/actions/workflows/CI-julia-nightly.yml)


An experimental MPICH-compatible interface for calling [MPI](https://www.mpi-forum.org/) from
[StaticCompiler.jl](https://github.com/tshort/StaticCompiler.jl) `compile_executable`'d
standalone Julia executables, building upon the [StaticTools.jl](https://github.com/brenhinkeller/StaticTools.jl) approach.

For all purposes other than programs which are intended to be compiled to standalone executables, 
see [MPI.jl](https://github.com/JuliaParallel/MPI.jl) instead.
If using [StaticRuntime.jl](https://github.com/brenhinkeller/StaticRuntime.jl) for static compilation,
or a compiler that includes libjulia (e.g., [`juliac`](https://github.com/JuliaLang/JuliaC.jl)), 
either approach should be valid.

Currently, only [MPICH](https://www.mpich.org)-style implementations of libmpi
are supported. A relatively complete low-level interface is provided in the
[Mpich](src/mpich.jl) submodule, in addition to the more Julian top-level implementation.

Note that the functions herein insert LLVM IR that directly calls functions from libmpi.
As such, they will only work when linked against a valid libmpi during compilation.
If you want to use them interactively in the REPL (e.g., for debugging), a valid
libmpi must first have been `dlopen`ed with mode `RTLD_GLOBAL`. By default,
StaticMPI will attempt to automatically `dlopen` (on init) the libmpi from
[MPICH_jll.jl](https://github.com/JuliaBinaryWrappers/MPICH_jll.jl).
If you want to use a different libmpi interactively, just `dlopen` it *before*
`using StaticMPI`
```julia
julia> using Libdl

julia> dlopen("/opt/local/lib/mpich-mp/libmpi", RTLD_GLOBAL)
Ptr{Nothing} @0x00007fd5c4c40f40

julia> using StaticMPI

julia> MPI_Init() == MPI_SUCCESS
true
```
If any MPI functions herein were somehow ever called *without* linking to libmpi
one way or another, expect segfaults!

Buffers (what is sent, and what is received into) must stay alive until the operation is finished. 
As such, if you are compiling without libjulia or a replacement thereof,
memory that you control (e.g., a `StaticTools.MallocArray`: `mzeros`, `mfill` etc.) may be prefereable,
since we can be sure it will not be incorrectly GC'd before we are done with it.
A `Ref` also works for a buffer that is received into, or for a status or a request, but not as a buffer that is only sent from: 
the compiler may drop the stores to a `Ref` that nothing reads afterwards.

The (more) Julian interface includes:
* **Setup and information:** `MPI_Init`, `MPI_Init_thread`, `MPI_Finalize`, `MPI_Initialized`, `MPI_Finalized`, `MPI_Abort`,
  `MPI_Wtime`, `MPI_Wtick`, `MPI_Get_processor_name`, `MPI_Get_library_version`, `MPI_Error_string`
* **Communicators:** `MPI_Comm_size`, `MPI_Comm_rank`, `MPI_Comm_split`, `MPI_Comm_dup`, `MPI_Comm_dup_with_info`, `MPI_Comm_free`, `MPI_Comm_set_errhandler`
* **Groups:** `MPI_Comm_group`, `MPI_Comm_create`, `MPI_Group_size`, `MPI_Group_rank`, `MPI_Group_incl`, `MPI_Group_excl`, `MPI_Group_union`,
  `MPI_Group_intersection`, `MPI_Group_difference`, `MPI_Group_translate_ranks`, `MPI_Group_compare`, `MPI_Group_free`
* **Cartesian topologies:** `MPI_Dims_create`, `MPI_Cart_create`, `MPI_Cartdim_get`, `MPI_Cart_get`, `MPI_Cart_coords`, `MPI_Cart_rank`, `MPI_Cart_shift`, `MPI_Cart_sub`
* **Graph topologies:** `MPI_Graph_create`, `MPI_Graphdims_get`, `MPI_Graph_get`, `MPI_Graph_neighbors_count`, `MPI_Graph_neighbors`, and the graphs that each rank
  describes its own part of (with or without weights): `MPI_Dist_graph_create_adjacent`, `MPI_Dist_graph_create`, `MPI_Dist_graph_neighbors_count`,
  `MPI_Dist_graph_neighbors`; `MPI_Topo_test` says which a communicator has
* **Info:** `MPI_Info_create`, `MPI_Info_set`, `MPI_Info_get_string`, `MPI_Info_get_nkeys`, `MPI_Info_get_nthkey`, `MPI_Info_delete`, `MPI_Info_dup`, `MPI_Info_free`
* **Point to point:** `MPI_Send`, `MPI_Ssend`, `MPI_Recv`, `MPI_Sendrecv`, `MPI_Sendrecv_replace`, `MPI_Probe`, the matched `MPI_Mprobe` with `MPI_Mrecv`, and the non-blocking
  `MPI_Isend`, `MPI_Issend`, `MPI_Irecv`, `MPI_Iprobe`, `MPI_Improbe` with `MPI_Imrecv`, `MPI_Wait`, `MPI_Waitany`, `MPI_Waitsome`, `MPI_Waitall`, `MPI_Test`, `MPI_Testany`,
  `MPI_Testsome`, `MPI_Testall`, `MPI_Request_get_status`, `MPI_Request_free`, `MPI_Cancel`
* **Collectives:** `MPI_Barrier`, `MPI_Bcast`, `MPI_Scatter`, `MPI_Scatterv`, `MPI_Gather`, `MPI_Gatherv`, `MPI_Allgather`, `MPI_Allgatherv`,
  `MPI_Alltoall`, `MPI_Alltoallv`, `MPI_Alltoallw` (a datatype for each rank, in bytes), `MPI_Reduce`, `MPI_Allreduce`, `MPI_Reduce_scatter_block`, `MPI_Scan`, `MPI_Exscan`, and the non-blocking
  `MPI_Iscatter`, `MPI_Ibcast`, `MPI_Igather`, `MPI_Ireduce`, `MPI_Iallreduce`, and the collectives along the edges of a topology:
  `MPI_Neighbor_allgather`, `MPI_Neighbor_allgatherv`, `MPI_Neighbor_alltoall`, `MPI_Neighbor_alltoallv`, `MPI_Neighbor_alltoallw` (and the non-blocking `MPI_Ineighbor_*`), with `MPI_Neighbor_degrees`
* **One-sided:** `MPI_Win_create`, `MPI_Win_fence`, `MPI_Put`, `MPI_Get`, `MPI_Accumulate`, `MPI_Win_free`, and with locks
  `MPI_Win_lock`, `MPI_Win_unlock`, `MPI_Win_lock_all`, `MPI_Win_unlock_all`, `MPI_Win_flush`, `MPI_Win_flush_all`, `MPI_Win_sync`, and the
  atomic `MPI_Fetch_and_op`, `MPI_Compare_and_swap`, `MPI_Get_accumulate` (what they fetch is only there after the flush or unlock)
* **Buffered sends:** `MPI_Buffer_attach`, `MPI_Buffer_detach`, `MPI_Bsend`, `MPI_Ibsend`, `MPI_Bsend_init` (with `MPI_BSEND_OVERHEAD`)
* **Packing:** `MPI_Pack_size`, `MPI_Pack`, `MPI_Unpack` (with `MPI_PACKED`), for several things of different types in one message
* **Operations of your own:** `@mpi_op`, `MPI_Op_create(@mpi_function(f), commute)`, `MPI_Op_free`, `MPI_Op_commutative`, for the reductions of numbers, structs and tuples
* **Persistent requests:** `MPI_Send_init`, `MPI_Ssend_init`, `MPI_Rsend_init`, `MPI_Recv_init`, and the MPI 4 ones of the collectives (`MPI_Barrier_init`, `MPI_Bcast_init`,
  `MPI_Reduce_init`, `MPI_Allreduce_init`, `MPI_Gather_init`, `MPI_Scatter_init`, `MPI_Allgather_init`, `MPI_Alltoall_init`), started with `MPI_Start` or `MPI_Startall`
* **Files:** `MPI_File_open`, `MPI_File_close`, `MPI_File_read_at`, `MPI_File_write_at`, `MPI_File_read`, `MPI_File_write`, ... (and the collective and non-blocking ones)
* **Derived datatypes:** `MPI_Type_create` (of a struct, tuple or named tuple), `MPI_Type_vector`, `MPI_Type_contiguous`, `MPI_Type_indexed`, `MPI_Type_indexed_block`,
  `MPI_Type_subarray` (a piece of a matrix, with Julia's ranges), `MPI_Type_resized`, `MPI_Typed`, `MPI_Type_size`, `MPI_Type_get_extent`, `MPI_Type_free`;
  and `MPI_File_set_view` to give a rank its part of a file
* **Status of a receive:** `MPI_Status_source`, `MPI_Status_tag`, `MPI_Status_error`, `MPI_Get_count`, `MPI_Test_cancelled`

The element types are the integers, `Bool`, `Float16` (moved as its 16 bits, and not reduced: the MPICH of some systems, x86_64 macOS, reduces it wrongly), `Float32`, `Float64`, `ComplexF32` and `ComplexF64`; for
a struct, a tuple or a named tuple of them (with padding, `NTuple`s and structs in it), make a datatype with `MPI_Type_create` and give it to
the buffer with `MPI_Typed`:
```julia
struct Particle
    x::Float64
    id::Int32
end
particle = MPI_Type_create(Particle)
particles = mzeros(Particle, 10)
MPI_Send(MPI_Typed(particles, particle), dest, tag, comm)
MPI_Type_free(particle)
```
A piece of a matrix: `halo = MPI_Type_subarray(Float64, size(A), (1:2, 1:size(A, 2)))`, sent with `MPI_Typed(A, halo, 1)`.
(Such a datatype can be sent, received, broadcast, gathered and scattered, and reduced with an operation of the program's own, below.) Counts are `MPI_Count` (`Int`, the large count functions of MPI 4).

An operation for the reductions is a function of two elements, defined with `@mpi_op`; in an executable the compiler is told that the linker needs it:
```julia
@mpi_op maxabs(x::Float64, y::Float64) = abs(x) > abs(y) ? x : y   # (`x` is from the lower rank)
function main(argc, argv)
    ...
    op = MPI_Op_create(@mpi_function(maxabs), true)   # true: commutative
    MPI_Allreduce(x, y, op, MPI_COMM_WORLD)
    MPI_Op_free(op)
end
compile_executable(main, (Int, Ptr{Ptr{UInt8}}), dir, "main"; also_expose = [(maxabs, MPI_USER_FUNCTION)], cflags = ...)
```
(`@mpi_function` is the address of the function that the linker resolves, so it works in compiled code only, and the name of the function
should not be one that C has.)

The full low-level interface is in the [Mpich](src/mpich.jl) submodule.

## Examples
#### Hello World:
```julia
julia> using StaticCompiler, StaticTools, StaticMPI

julia> function mpihello(argc, argv)
           MPI_Init(argc, argv)

           comm = MPI_COMM_WORLD
           world_size, world_rank = MPI_Comm_size(comm), MPI_Comm_rank(comm)

           printf((c"Hello from ", world_rank, c" of ", world_size, c" processors!\n"))
           MPI_Finalize()
       end
mpihello (generic function with 1 method)

julia> compile_executable(mpihello, (Int, Ptr{Ptr{UInt8}}), "./";
           cflags=`-lmpi -L/opt/local/lib/mpich-mp/`
           # -lmpi instructs compiler to link against libmpi.so / libmpi.dylib
           # -L/opt/local/lib/mpich-mp/ provides path to my local MPICH installation where libmpi can be found
       )

ld: warning: object file (./mpihello.o) was built for newer OSX version (12.0) than being linked (10.13)
"/Users/me/code/StaticTools.jl/mpihello"

shell> mpiexec -np 4 ./mpihello
Hello from 1 of 4 processors!
Hello from 3 of 4 processors!
Hello from 2 of 4 processors!
Hello from 0 of 4 processors!
```
#### Send and recieve:
```julia
using StaticCompiler, StaticTools, StaticMPI, MPICH_jll
# The folders of libmpi and of what it needs (libhwloc): the linker has to find them on Linux, and the program when it runs
libdirs = unique([dirname(MPICH_jll.libmpi_path); filter(d -> !isempty(d) && !startswith(d, dirname(Sys.BINDIR)), split(MPICH_jll.LIBPATH[], ':'))])

# Function to compile
function mpisendrecv(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    world_size, world_rank = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    nworkers = world_size - 1

    if world_rank == 0
        # Gather results on root note
        buffer = mfill(0, nworkers)
        requests = mfill(MPI_REQUEST_NULL, nworkers)
        for i ∈ 1:nworkers
            MPI_Irecv(buffer[i:i], i, 10, MPI_COMM_WORLD, requests[i:i])
            # Note that this [i:i] syntax only works because contiguous indexing
            # of `StaticTools.MallocArray`s returns a view
        end
        MPI_Waitall(requests)
        printf((c"Rank 0 recieved:\n", buffer, c"\n"))
        printdlm(c"results.csv", buffer)
        free(requests), free(buffer)
    else
        # Send results back to root node
        # Best to use malloc'd things when Sending (or esp. Isend-ing),
        # to ensure they won't get unwound before send happens
        x = mfill(world_rank)
        printf((c"Rank ", world_rank, c", sending ", x[], c"\n"))
        MPI_Send(x, 0, 10, comm)
        free(x)
    end
    MPI_Finalize()
    return 0
end

# Compile it to binary executable
compile_executable(mpisendrecv, (Int, Ptr{Ptr{UInt8}}), "./";
    cflags=`-lmpi $(["-L$d" for d in libdirs]) $(["-Wl,-rpath,$d" for d in libdirs])`
    # -lmpi instructs compiler to link against libmpi.so / libmpi.dylib
    # -L tells the compiler about the paths to libmpi and its dependencies
    # -Wl,-rpath records them in the executable, so that it finds them when it runs (not needed on all systems)
)
```
Since this example linked to the `libmpi` from [MPICH_jll](https://github.com/JuliaBinaryWrappers/MPICH_jll.jl), let's also use the `mpiexec` `from MPICH_jll`.
```julia
julia> MPICH_jll.mpiexec() do exe; run(`$exe -np 6 ./mpisendrecv`); end
Rank 1, sending 1
Rank 2, sending 2
Rank 3, sending 3
Rank 4, sending 4
Rank 5, sending 5
Rank 0 recieved:
1
2
3
4
5
```
Since we're compiling to non-libjulia standalone executables, we've used the non-GC-allocating
arrays, strings, and IO from [StaticTools.jl](https://github.com/brenhinkeller/StaticTools.jl)
throughout the above examples.