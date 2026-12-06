# Function to compile
function mpicomm(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    world_size, world_rank = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    start = MPI_Wtime()

    # A ring: every rank sends its rank to the next one, and receives from the one before it
    sendbuf = mfill(Float64(world_rank), 1)
    recvbuf = mzeros(1)
    right = (world_rank + 1) % world_size
    left = (world_rank + world_size - 1) % world_size
    status = MPI_Sendrecv(sendbuf, right, 7, recvbuf, left, 7, comm)

    # Communicators of the even ranks, and of the odd ones, and a copy of the world
    sub = MPI_Comm_split(comm, world_rank % 2, world_rank)
    sub_size, sub_rank = MPI_Comm_size(sub), MPI_Comm_rank(sub)
    total = mzeros(1)
    MPI_Allreduce(sendbuf, total, MPI_SUM, sub)
    dup = MPI_Comm_dup(comm)
    dup_size = MPI_Comm_size(dup)
    MPI_Comm_free(sub)
    MPI_Comm_free(dup)

    out = mzeros(10)
    out[1] = recvbuf[1]
    out[2] = MPI_Status_source(status)
    out[3] = MPI_Status_tag(status)
    out[4] = MPI_Get_count(status, Float64)
    out[5] = sub_size
    out[6] = sub_rank
    out[7] = total[1]
    out[8] = dup_size
    out[9] = MPI_Wtime() >= start ? 1.0 : 0.0
    out[10] = MPI_Wtick() > 0 ? 1.0 : 0.0
    name = c"comm.0.b"
    name[6] += world_rank % UInt8
    fwrite(name, out)

    free(sendbuf), free(recvbuf), free(total), free(out)
    MPI_Finalize()
    return 0
end
