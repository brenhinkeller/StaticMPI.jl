# Function to compile
function mpipoint(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    world_size, world_rank = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(17)
    out[1] = MPI_Initialized() ? 1 : 0

    # Probe: every other rank sends 1 + its rank numbers to the root, which asks how many before it receives them
    if world_rank == 0
        total = 0
        for i in 1:(world_size - 1)
            status = MPI_Probe(MPI_ANY_SOURCE, 5, comm)
            source = MPI_Status_source(status)
            count = MPI_Get_count(status, Float64)
            buffer = mzeros(count)
            MPI_Recv(buffer, source, 5, comm)
            total += count * 100 + Int(buffer[count]) # the sums of the counts, and of the ranks that sent
            free(buffer)
        end
        out[2] = total
    else
        message = mfill(Float64(world_rank), world_rank + 1)
        MPI_Send(message, 0, 5, comm)
        free(message)
    end
    MPI_Barrier(comm)

    # Nothing to receive with the tag 9: Iprobe says so, without waiting
    flag, status = MPI_Iprobe(MPI_ANY_SOURCE, 9, comm)
    out[3] = flag ? 1 : 0

    # Test a request until it is finished, and Testall for a set of them
    recvbuf = mzeros(1)
    sendbuf = mfill(Float64(world_rank + 1), 1)
    right = (world_rank + 1) % world_size
    left = (world_rank + world_size - 1) % world_size
    request = MPI_Irecv(recvbuf, left, 11, comm)
    MPI_Send(sendbuf, right, 11, comm)
    done = false
    tests = 0
    status = MPI_STATUS_NULL
    while !done && tests < 1000000
        done, status = MPI_Test(request)
        tests += 1
    end
    out[4] = done ? 1 : 0
    out[5] = recvbuf[1]
    out[6] = MPI_Status_source(status)

    requests = mfill(MPI_REQUEST_NULL, 2)
    recv2 = mzeros(2)
    requests[1] = MPI_Irecv(recv2[1:1], left, 12, comm)
    requests[2] = MPI_Irecv(recv2[2:2], left, 13, comm)
    MPI_Send(sendbuf, right, 12, comm)
    MPI_Send(sendbuf, right, 13, comm)
    all_done = false
    tests = 0
    while !all_done && tests < 1000000
        all_done = MPI_Testall(requests)
        tests += 1
    end
    out[7] = all_done ? 1 : 0
    out[8] = recv2[1] + recv2[2]

    # A request that is cancelled before it was matched
    never = mzeros(1)
    cancelled_request = MPI_Irecv(never, left, 99, comm)
    MPI_Cancel(cancelled_request)
    cancelled_status = MPI_Wait(cancelled_request)
    out[9] = MPI_Test_cancelled(cancelled_status) ? 1 : 0

    # Alltoall, Scan and Exscan
    pieces = mzeros(world_size)
    for i in 1:world_size
        pieces[i] = 10 * world_rank + i
    end
    exchanged = mzeros(world_size)
    MPI_Alltoall(pieces, exchanged, comm)
    mine = mfill(Float64(world_rank + 1), 1)
    scanned = mzeros(1)
    MPI_Scan(mine, scanned, MPI_SUM, comm)
    exscanned = mzeros(1)
    exscanned[1] = -1
    MPI_Exscan(mine, exscanned, MPI_SUM, comm)
    out[10] = exchanged[1] # the first element of the piece of each rank for this one: 10 * 0 + (rank + 1)
    out[11] = exchanged[world_size] # 10 * (size - 1) + (rank + 1)
    out[12] = scanned[1]
    out[13] = exscanned[1]

    out[14] = MPI_Finalized() ? 1 : 0

    # A reduction of complex numbers
    z = mfill(ComplexF64(world_rank + 1, 1), 1)
    zsum = mzeros(ComplexF64, 1)
    MPI_Allreduce(z, zsum, MPI_SUM, comm)
    out[15] = real(zsum[1])
    out[16] = imag(zsum[1])
    free(z), free(zsum)
    # Float16 is moved as its 16 bits: a broadcast of one
    h = mfill(world_rank == 0 ? Float16(2.5) : Float16(0), 1)
    MPI_Bcast(h, 0, comm)
    out[17] = h[1]
    free(h)

    name = c"point.0.b"
    name[7] += world_rank % UInt8
    fwrite(name, out)
    free(out), free(recvbuf), free(sendbuf), free(requests), free(recv2), free(never), free(pieces), free(exchanged)
    free(mine), free(scanned), free(exscanned)
    MPI_Finalize()
    return 0
end
