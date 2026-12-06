# Function to compile
function mpicollectives(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    world_size, world_rank = MPI_Comm_size(comm), MPI_Comm_rank(comm)

    # Scatter: the root has 1, 2, ..., 3 for each rank, and each rank gets its 3
    sendbuf = mzeros(3 * world_size)
    if world_rank == 0
        for i in 1:length(sendbuf)
            sendbuf[i] = i
        end
    end
    scattered = mzeros(3)
    MPI_Scatter(sendbuf, scattered, 0, comm)

    # The same, not blocking, and waiting for it with the one argument form
    iscattered = mzeros(3)
    request = MPI_Iscatter(sendbuf, iscattered, 0, comm)
    MPI_Wait(request)

    # Reductions of the ranks + 1, and gathering them
    x = mfill(Float64(world_rank + 1), 1)
    total = mzeros(1)
    MPI_Allreduce(x, total, MPI_SUM, comm)
    biggest = mzeros(1)
    MPI_Reduce(x, biggest, MPI_MAX, 0, comm)
    everyone = mzeros(world_size)
    MPI_Allgather(x, everyone, comm)

    # Each rank writes what it has
    out = mzeros(8 + world_size)
    for i in 1:3
        out[i] = scattered[i]
        out[3 + i] = iscattered[i]
    end
    out[7] = total[1]
    out[8] = biggest[1]
    for i in 1:world_size
        out[8 + i] = everyone[i]
    end
    name = c"collectives.0.b"
    name[13] += world_rank % UInt8
    fwrite(name, out)

    free(sendbuf), free(scattered), free(iscattered), free(x), free(total), free(biggest), free(everyone), free(out)
    MPI_Finalize()
    return 0
end
