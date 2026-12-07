using Test
using StaticCompiler, StaticTools, StaticMPI
using MPICH_jll

include("bindings.jl") # (`check`: that each binding of `src/mpich.jl` calls its function with its arguments)

# The flags to link against the libmpi of MPICH_jll: its folder, and those of what it needs (libhwloc, which the linker
# has to find for libmpi on Linux, and the program to find when it runs): `MPICH_jll.LIBPATH`, without Julia's own
function mpiflags()
    julia_dirs = (Sys.BINDIR, dirname(Sys.BINDIR))
    dirs = [d for d in split(MPICH_jll.LIBPATH[], Sys.iswindows() ? ';' : ':') if !isempty(d) && !any(j -> startswith(d, j), julia_dirs)]
    dirs = unique([dirname(MPICH_jll.libmpi_path); dirs])
    return `-lm -lmpi $(["-L$d" for d in dirs]) $(["-Wl,-rpath,$d" for d in dirs])`
end

# Compile `scripts/<name>.jl` (which defines a function `<name>(argc, argv)`) to an
# executable in `dir`, linking against the libmpi of MPICH_jll (StaticTools and StaticCompiler only)
function build(name, dir; expose = ())
    f = include(joinpath(@__DIR__, "scripts", "$name.jl")) # the last expression is the function definition
    # (the functions that MPI calls, `@mpi_op`, which the linker is to have: `also_expose`)
    also = [(Base.invokelatest(getglobal, Main, s), MPI_USER_FUNCTION) for s in expose]
    Base.invokelatest(compile_executable, f, (Int, Ptr{Ptr{UInt8}}), dir, name; cflags = mpiflags(), also_expose = also)
    return joinpath(dir, name)
end

# Run an executable on `n` ranks in `dir`; returns true on success
function mpirun(exe, n, dir, args...; quiet = false)
    cmd = `$(MPICH_jll.mpiexec()) -np $n $exe $args`
    return success(pipeline(Cmd(cmd; dir); stdout = devnull, stderr = quiet ? devnull : stderr))
end

@testset verbose=true "StaticMPI.jl" begin
    @testset "Float16 is not reduced" begin
        # (MPICH reduces it wrongly on some systems: it is an error and not a wrong answer)
        x = zeros(Float16, 1)
        @test_throws MethodError MPI_Allreduce(x, x, MPI_SUM, MPI_COMM_WORLD)
        @test_throws MethodError MPI_Reduce(x, x, MPI_SUM, 0, MPI_COMM_WORLD)
        @test_throws MethodError MPI_Scan(x, x, MPI_SUM, MPI_COMM_WORLD)
    end

    @testset "bindings" begin
        @test check(joinpath(@__DIR__, "..", "src", "mpich.jl")) == 0
    end

    @test MPICH_jll.is_available()
    @test isfile(MPICH_jll.libmpi_path)

    mktempdir() do dir
        @testset "mpihello" begin
            @test mpirun(build("mpihello", dir), 4, dir)
        end

        @testset "mpifile" begin
            @test mpirun(build("mpifile", dir), 4, dir)
            @test read(joinpath(dir, "results0.b"), String) == "0000111122223333"
            @test read(joinpath(dir, "results1.b"), String) == "0000111122223333"
        end

        @testset "mpifileseq" begin
            # (the file pointer: the files hold what each rank wrote, and each rank read it back)
            @test mpirun(build("mpifileseq", dir), 4, dir)
            for r in 0:3
                @test reinterpret(Float64, read(joinpath(dir, "fileseq.$r.b"))) == [fill(r + 1., 3); fill(r + 10., 3); fill(r + 100., 3)]
            end
        end

        @testset "mpimatmul" begin
            @test mpirun(build("mpimatmul", dir), 4, dir, "5", "10")
            A = parsedlm(Float64, StaticString(joinpath(dir, "results.csv")), ',')
            @test A ≈ 10ones(5,5)
            free(A)
        end

        @testset "mpisendrecv" begin
            @test mpirun(build("mpisendrecv", dir), 8, dir)
            A = parsedlm(Float64, StaticString(joinpath(dir, "results.csv")), ',')
            @test vec(A) == 1:7
            free(A)
        end

        @testset "mpisendrecvrand" begin
            @test mpirun(build("mpisendrecvrand", dir), 4, dir)
            A = parsedlm(Float64, StaticString(joinpath(dir, "results.csv")), ',')
            @test A ≈ [-0.1075215, -2.110675, -0.6649428]
            free(A)
        end

        @testset "mpicollectives" begin
            @test mpirun(build("mpicollectives", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "collectives.$r.b")))
                @test A[1:3] == [3r + 1, 3r + 2, 3r + 3] # MPI_Scatter
                @test A[4:6] == [3r + 1, 3r + 2, 3r + 3] # MPI_Iscatter, MPI_Wait
                @test A[7] == 10 # MPI_Allreduce
                @test A[8] == (r == 0 ? 4 : 0) # MPI_Reduce
                @test A[9:12] == [1, 2, 3, 4] # MPI_Allgather
            end
        end

        @testset "mpicomm" begin
            @test mpirun(build("mpicomm", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "comm.$r.b")))
                left = (r + 3) % 4
                @test A[1:4] == [left, left, 7, 1] # MPI_Sendrecv, the status of it, MPI_Get_count
                @test A[5:6] == [2, r ÷ 2] # MPI_Comm_split
                @test A[7] == (iseven(r) ? 2 : 4) # a reduction on the new communicator
                @test A[8] == 4 # MPI_Comm_dup
                @test A[9:10] == [1, 1] # MPI_Wtime, MPI_Wtick
            end
        end

        @testset "mpiabort" begin
            @test !mpirun(build("mpiabort", dir), 4, dir; quiet = true) # MPI_Abort stops the run, with an exit status that is not 0
        end

        @testset "mpipoint" begin
            @test mpirun(build("mpipoint", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "point.$r.b")))
                @test A[1] == 1 # MPI_Initialized
                r == 0 && @test A[2] == 906 # MPI_Probe, MPI_ANY_SOURCE, MPI_Get_count: (200 + 1) + (300 + 2) + (400 + 3)
                @test A[3] == 0 # MPI_Iprobe, with no message
                @test A[4:6] == [1, (r + 3) % 4 + 1, (r + 3) % 4] # MPI_Test
                @test A[7:8] == [1, 2 * ((r + 3) % 4 + 1)] # MPI_Testall
                @test A[9] == 1 # MPI_Cancel, MPI_Test_cancelled
                @test A[10:11] == [r + 1, 30 + r + 1] # MPI_Alltoall
                @test A[12] == (r + 1) * (r + 2) / 2 # MPI_Scan
                @test A[13] == (r == 0 ? -1 : r * (r + 1) / 2) # MPI_Exscan
                @test A[14] == 0 # MPI_Finalized, before MPI_Finalize
                @test A[15:16] == [10, 4] # MPI_Allreduce of complex numbers
                @test A[17] == 2.5 # a broadcast of a Float16
            end
        end

        @testset "mpivariable" begin
            @test mpirun(build("mpivariable", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "variable.$r.b")))
                @test A[1:2] == [[1, 5, 15, 34][r + 1], r + 1] # MPI_Scatterv
                @test A[3:4] == (r == 0 ? [30, 4] : [0, 0]) # MPI_Gatherv
                @test A[5] == 42 # MPI_Ibcast
                @test A[6] == (r == 0 ? 10 : 0) # MPI_Igather
                @test A[7] == (r == 0 ? 4 : 0) # MPI_Ireduce
                @test A[8] == 10 # MPI_Iallreduce
            end
        end

        @testset "mpiextra" begin
            @test mpirun(build("mpiextra", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "extra.$r.b")))
                left = (r + 3) % 4
                @test A[1:2] == [left + 1, left + 1] # MPI_Ssend, MPI_Issend
                @test A[3:4] == [30, 4] # MPI_Allgatherv
                @test A[5] == (r + 1) * (600 + 4r) # MPI_Alltoallv
                @test A[6] == 20 # MPI_Reduce_scatter_block
                @test A[7] == left # MPI_Sendrecv_replace
                @test A[8] == r + 1 # MPI_Put, MPI_Get
                @test A[9:10] == (r == 0 ? [11, 4] : [0, 0]) # MPI_Accumulate: 1 + 1 + 2 + 3 + 4 in the first element of the rank 0
                @test all(>(0), A[11:13]) # the lengths of the text of MPI_Get_processor_name, MPI_Get_library_version, MPI_Error_string
            end
        end

        @testset "mpitypes" begin
            @test mpirun(build("mpitypes", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "types.$r.b")))
                left = (r + 3) % 4
                @test A[1] == 13 # MPI_Type_size: 8 + 4 + 1 bytes of data, with the padding
                @test A[2:8] == [left + 0.5, left + 1, left, left + 0.25, left + 10, left + 20, 2] # a struct with padding, MPI_Sendrecv, MPI_Get_count
                @test A[9:15] == [1.5, 2.5, 3.5, 4.5, 5, 6, 7] # MPI_Bcast of a struct that has a tuple and a struct
                r == 0 && @test A[16:19] == [100, 101, 102, 103] # MPI_Gather of structs
                @test A[20:21] == [left, left + 0.5] # a tuple as a type
                r == 1 && @test A[22:25] == [11, 12, 13, 14] # MPI_Type_vector: the first row of a matrix
            end
        end

        @testset "mpidatatypes" begin
            @test mpirun(build("mpidatatypes", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "datatypes.$r.b")))
                left = (r + 3) % 4
                @test A[1:6] == [100left + 10i + (j + 1) for j in 1:3 for i in 2:3] # MPI_Type_subarray: rows 2:3, columns 2:4
                @test A[7] == 0 # (and nothing else was written)
                @test A[8:10] == 100left .+ [1, 2, 3] # MPI_Type_contiguous
                @test A[11:13] == 100left .+ [1, 4, 5] # MPI_Type_indexed
                @test A[14:17] == 100left .+ [1, 2, 5, 6] # MPI_Type_indexed_block
                @test A[18:20] == [0, 160, 48] # MPI_Type_get_extent, MPI_Type_size
            end
            # MPI_Type_resized and MPI_File_set_view: the numbers of the ranks, one after the other
            @test reinterpret(Float64, read(joinpath(dir, "datatypes.b"))) == [10r + k for k in 1:3 for r in 0:3]
        end

        @testset "mpipersistent" begin
            @test mpirun(build("mpipersistent", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "persistent.$r.b")))
                left, right = (r + 3) % 4, (r + 1) % 4
                @test A[1:3] == 100left .+ [1, 2, 3] # MPI_Send_init, MPI_Recv_init, MPI_Startall: started three times
                @test A[4] == 7right # MPI_Ssend_init, MPI_Start
                @test A[5:7] == 6 .+ 4 .* [1, 2, 3] # MPI_Allreduce_init
                @test A[8:10] == [10, 20, 30] # MPI_Bcast_init
                @test A[11] == 1 # MPI_Barrier_init
                r == 0 && @test A[12:13] == [6 + 4 * 1, 6 + 4 * 2] # MPI_Gather_init: 0 + 1 + 2 + 3 and one more for each
                r == 0 && @test A[14:15] == [60 + 4 * 1, 60 + 4 * 2] # MPI_Reduce_init
                @test A[16] == 20 * (r + 1) # MPI_Scatter_init (the second time)
                @test A[17] == 6 + 4 * 2 # MPI_Allgather_init
                @test A[18:19] == [r + 1 + 2, 300 + r + 1 + 2] # MPI_Alltoall_init
            end
        end

        @testset "mpiop" begin
            @test mpirun(build("mpiop", dir; expose = (:maxabs, :matprod)), 4, dir)
            mats = [[1 r; 1 0] for r in 0:3]
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "op.$r.b")))
                @test A[1] == 1 && A[5] == 0 # MPI_Op_commutative
                @test A[2] == -4 # MPI_Allreduce with the operation
                r == 1 && @test A[3] == -4 # MPI_Reduce to the rank 1
                @test A[4] == [1, -2, 3, -4][r + 1] # MPI_Scan: the largest up to the rank
                @test A[6:9] == vec(permutedims(prod(mats))) # the product in the order of the ranks (a, b, c, d by rows)
                @test A[10:13] == vec(permutedims(prod(mats[1:r + 1]))) # MPI_Scan of the matrices
            end
        end

        @testset "mpialltoallw" begin
            @test mpirun(build("mpialltoallw", dir), 4, dir)
            G = [10i + j for i in 1:8, j in 1:8]
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "alltoallw.$r.b")))
                expected = vec(permutedims(G)[2r + 1:2r + 2, :]) # the rows of the transpose that the rank has (column by column)
                @test A[1:16] == expected # MPI_Alltoallw: the transpose
                @test A[17:32] == expected # MPI_Ialltoallw
                left, right = (r + 3) % 4, (r + 1) % 4
                @test A[33:34] == [left + 0.75, right + 0.25] # MPI_Neighbor_alltoallw
                @test A[35:36] == [left + 0.75, right + 0.25] # MPI_Ineighbor_alltoallw
            end
        end

        @testset "mpimprobe" begin
            @test mpirun(build("mpimprobe", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "mprobe.$r.b")))
                left = (r + 3) % 4
                @test A[1:4] == [left + 1, left, 61, sum(100left .+ (1:left + 1))] # MPI_Mprobe, MPI_Get_count, MPI_Mrecv
                @test A[5:6] == [3, 2] # two messages, probed in the other order
                @test A[7:8] == [sum(10left .+ (1:2)), sum(1000left .+ (1:3))] # and each received into its own buffer
                @test A[9] == left + 0.5 # MPI_Improbe, MPI_Imrecv
                @test A[10:12] == [1, 0, 1] # MPI_MESSAGE_NO_PROC
            end
        end

        @testset "mpibsend" begin
            @test mpirun(build("mpibsend", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "bsend.$r.b")))
                left = (r + 3) % 4
                @test A[1:3] == 100left .+ [1, 2, 3] # MPI_Bsend: what was sent, and not what the array became
                @test A[4:5] == 10left .+ [1, 2] # MPI_Ibsend
                @test A[6:7] == left .+ [0.5, 0.75] # MPI_Bsend_init, started twice
                @test A[8] == 1 # MPI_Buffer_detach: the size that was attached
                @test A[9] == 8 # MPI_Pack_size
            end
        end

        @testset "mpipack" begin
            @test mpirun(build("mpipack", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "pack.$r.b")))
                left = (r + 3) % 4
                @test A[1:2] == [8r + 35, 8left + 35] # the bytes packed (4 + 8 numbers + 13 + 2), and those of the neighbor
                @test A[3] == left + 2 # MPI_Unpack: the count
                @test A[4] == sum(100left .+ (1:left + 2)) # the numbers
                @test A[5:7] == [left + 0.5, left + 10, left] # the struct
                @test A[8:9] == [65 + left, 66 + left] # the bytes
                @test A[10] == 1 # all of it was unpacked
            end
        end

        @testset "mpirequests" begin
            @test mpirun(build("mpirequests", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "requests.$r.b")))
                if r == 0
                    @test A[1:2] == [60, 3] # MPI_Waitsome: 10 + 20 + 30, and the three finished
                    @test A[3:4] == [63, 3] # MPI_Testany
                    @test A[5:6] == [66, 3] # MPI_Testsome
                    @test A[7:9] == [1, 3, 77] # MPI_Request_get_status: the source and tag of the status, and then what was received
                end
                @test A[10] == 5 * ((r + 3) % 4) + 1 # MPI_Request_free of a send
            end
        end

        @testset "mpigroups" begin
            @test mpirun(build("mpigroups", dir), 4, dir)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "groups.$r.b")))
                @test A[1:2] == [4, r] # MPI_Comm_group, MPI_Group_size, MPI_Group_rank
                @test A[3] == 2 # MPI_Group_incl
                @test A[4] == (iseven(r) ? r ÷ 2 : MPI_UNDEFINED) # the rank in the group of the even ranks
                @test A[5] == (isodd(r) ? r ÷ 2 : MPI_UNDEFINED) # MPI_Group_excl: the odd ranks
                @test A[6:8] == [4, 0, 2] # MPI_Group_union, MPI_Group_intersection, MPI_Group_difference
                @test A[9:11] == [MPI_IDENT, MPI_UNEQUAL, MPI_SIMILAR] # MPI_Group_compare
                @test A[12:13] == [1, 3] # MPI_Group_translate_ranks
                @test A[14] == (iseven(r) ? 2 : -1) # MPI_Comm_create: no communicator for the ranks that are not in the group
                iseven(r) && @test A[15] == r ÷ 2
                @test A[16:18] == [2, 2, 2] # MPI_Dims_create, MPI_Cartdim_get
                @test A[19:21] == [r ÷ 2, r % 2, r] # MPI_Cart_coords, MPI_Cart_rank
                @test A[22:23] == [(r + 2) % 4, (r + 2) % 4] # MPI_Cart_shift along the dimension that wraps around
                @test A[24:25] == [isodd(r) ? r - 1 : MPI_PROC_NULL, iseven(r) ? r + 1 : MPI_PROC_NULL] # and along the one that does not
                @test A[26:27] == [2, r % 2] # MPI_Cart_sub: the row
                @test A[28:29] == [2, 12] # MPI_Info_set, MPI_Info_get_nkeys, MPI_Info_get_string
                @test A[30:31] == [UInt8('s'), UInt8('e')]
                @test A[32] == -1 # a key that is not there
                @test A[33] == UInt8('a') # MPI_Info_get_nthkey
                @test A[34:36] == [1, 2, 4] # MPI_Info_delete, MPI_Info_dup, MPI_Comm_dup_with_info
            end
        end

        @testset "mpigraph" begin
            @test mpirun(build("mpigraph", dir), 4, dir)
            graph_neighbors(m) = [(m + 3) % 4, (m + 1) % 4] # (the ring as a graph: the nodes before and after)
            for r in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "graph.$r.b")))
                left, right = (r + 3) % 4, (r + 1) % 4
                c1 = r % 2
                other = (r + 2) % 4 # (the rank along the dimension that wraps around: both neighbors)
                @test A[1:3] == [2, 4, 4] # MPI_Topo_test (MPI_CART), MPI_Neighbor_degrees: 2 for each dimension
                @test A[4:7] == [1, 0, r ÷ 2, c1] # MPI_Cart_get
                # a grid that does not wrap around in the second dimension: no neighbor where it ends, and nothing is received from it
                from_neighbors = [other, other, c1 == 0 ? -1 : r - 1, c1 == 0 ? r + 1 : -1]
                @test A[8:11] == from_neighbors # MPI_Neighbor_allgather
                @test A[16:19] == from_neighbors # MPI_Ineighbor_allgather
                # alltoall: what a neighbor sent to the direction that is toward this rank
                to_me = [10other + 2, 10other + 1, c1 == 0 ? -1 : 10(r - 1) + 4, c1 == 0 ? 10(r + 1) + 3 : -1]
                @test A[12:15] == to_me # MPI_Neighbor_alltoall
                @test A[20:23] == to_me # MPI_Ineighbor_alltoall
                # a ring with a direction on the edges
                @test A[24:27] == [3, 1, 1, 0] # MPI_Topo_test (MPI_DIST_GRAPH), the degrees, and not weighted
                @test A[28:29] == [left, right] # MPI_Dist_graph_neighbors
                @test A[30:31] == [left, 100 + left] # MPI_Neighbor_allgather and MPI_Neighbor_alltoall
                @test A[32:34] == [1, 1, 2] # the weights
                @test A[35:38] == [1, 1, left, right] # MPI_Dist_graph_create
                # a ring as a graph
                nb = graph_neighbors(r)
                @test A[39:41] == [1, 4, 8] # MPI_Topo_test (MPI_GRAPH), MPI_Graphdims_get
                @test A[42:44] == [nb; 2] # MPI_Graph_neighbors, MPI_Graph_neighbors_count
                @test A[45:46] == [8, nb[1]] # MPI_Graph_get
                @test A[47:48] == nb # MPI_Neighbor_allgather
                @test A[49:50] == nb # MPI_Neighbor_allgatherv
                # what each neighbor sent to this rank: 10 m + the place of this rank in the neighbors of m
                from_m = [10m + findfirst(==(r), graph_neighbors(m)) for m in nb]
                @test A[51:52] == from_m # MPI_Neighbor_alltoallv
                @test A[53:54] == from_m # MPI_Ineighbor_alltoallv
                @test A[55:56] == nb # MPI_Ineighbor_allgatherv
            end
        end

        @testset "mpirma" begin
            @test mpirun(build("mpirma", dir), 4, dir)
            A = [reinterpret(Float64, read(joinpath(dir, "rma.$r.b"))) for r in 0:3]
            @test sort([a[1] for a in A]) == [0, 1, 2, 3] # MPI_Fetch_and_op: the tickets
            winner = sum(a[2] for a in A)
            @test count(a -> a[2] > 0, A) == 1 # MPI_Compare_and_swap: one rank set the slot
            @test all(a -> a[3] >= 0, A) # MPI_Get_accumulate
            for r in 0:3
                @test A[r + 1][4] == 4 # MPI_NO_OP with a lock on all ranks and a flush of all
                @test A[r + 1][5] == winner # with a lock on one and a flush of it
                @test A[r + 1][6:7] == [10, 10] # MPI_Get_accumulate with MPI_NO_OP
            end
            @test A[1][8:11] == [4, winner, 10, 10] # what the rank 0 has in its own memory
        end

        @testset "scattergatherbcast" begin
            @test mpirun(build("scattergatherbcast", dir), 4, dir)
            for i in 0:3
                A = reinterpret(Float64, read(joinpath(dir, "results.1.$i.b")))
                @test A == fill(10., 5)
            end
            A = reinterpret(Float64, read(joinpath(dir, "results.3.0.b")))
            @test A == fill(11., 20)
        end
    end
end
