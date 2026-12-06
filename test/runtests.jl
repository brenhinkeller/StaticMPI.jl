using Test
using StaticCompiler, StaticTools, StaticMPI
using MPICH_jll

# Compile `scripts/<name>.jl` (which defines a function `<name>(argc, argv)`) to an
# executable in `dir`, linking against the libmpi of MPICH_jll (StaticTools and StaticCompiler only)
function build(name, dir)
    f = include(joinpath(@__DIR__, "scripts", "$name.jl")) # the last expression is the function definition
    libdir = dirname(MPICH_jll.libmpi_path)
    Base.invokelatest(compile_executable, f, (Int, Ptr{Ptr{UInt8}}), dir, name;
        cflags = `-lm -lmpi -L$libdir -Wl,-rpath,$libdir`)
    return joinpath(dir, name)
end

# Run an executable on `n` ranks in `dir`; returns true on success
function mpirun(exe, n, dir, args...)
    cmd = `$(MPICH_jll.mpiexec()) -np $n $exe $args`
    return success(pipeline(Cmd(cmd; dir); stdout = devnull))
end

@testset "StaticMPI.jl" begin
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
