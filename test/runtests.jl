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
function build(name, dir)
    f = include(joinpath(@__DIR__, "scripts", "$name.jl")) # the last expression is the function definition
    Base.invokelatest(compile_executable, f, (Int, Ptr{Ptr{UInt8}}), dir, name; cflags = mpiflags())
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
