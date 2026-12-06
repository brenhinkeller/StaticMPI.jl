# Function to compile
function mpivariable(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    world_size, world_rank = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(8)

    # Counts and displacements for 1, 2, ... elements for the ranks
    counts = mzeros(Int, world_size)
    displs = mzeros(Int, world_size)
    total = 0
    for i in 1:world_size
        counts[i] = i
        displs[i] = total
        total += i
    end

    # Scatterv: the root has 1, 2, ..., and rank r gets r + 1 of them
    sendbuf = mzeros(total)
    for i in 1:total
        sendbuf[i] = i
    end
    piece = mzeros(world_rank + 1)
    MPI_Scatterv(sendbuf, counts, displs, piece, 0, comm)
    out[1] = sum(piece)
    out[2] = length(piece)

    # Gatherv: rank r sends r + 1 copies of r + 1
    mine = mfill(Float64(world_rank + 1), world_rank + 1)
    gathered = mzeros(total)
    MPI_Gatherv(mine, gathered, counts, displs, 0, comm)
    out[3] = sum(gathered)
    out[4] = gathered[total]

    # The collectives that are not blocking, and waiting for all of them
    requests = mfill(MPI_REQUEST_NULL, 4)
    broadcast = mfill(world_rank == 0 ? 42.0 : 0.0, 1)
    requests[1] = MPI_Ibcast(broadcast, 0, comm)
    value = mfill(Float64(world_rank + 1), 1)
    everyone = mzeros(world_size)
    requests[2] = MPI_Igather(value, everyone, 0, comm)
    biggest = mzeros(1)
    requests[3] = MPI_Ireduce(value, biggest, MPI_MAX, 0, comm)
    summed = mzeros(1)
    requests[4] = MPI_Iallreduce(value, summed, MPI_SUM, comm)
    MPI_Waitall(requests)
    out[5] = broadcast[1]
    out[6] = sum(everyone)
    out[7] = biggest[1]
    out[8] = summed[1]

    name = c"variable.0.b"
    name[10] += world_rank % UInt8
    fwrite(name, out)
    free(out), free(counts), free(displs), free(sendbuf), free(piece), free(mine), free(gathered)
    free(requests), free(broadcast), free(value), free(everyone), free(biggest), free(summed)
    MPI_Finalize()
    return 0
end
