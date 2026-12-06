# Function to compile
function mpiextra(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(16)
    right = (r + 1) % n
    left = (r + n - 1) % n

    # Synchronous sends: even ranks send first and odd ones receive first, and with the non-blocking one in the other way
    sendbuf = mfill(Float64(r + 1), 1)
    recvbuf = mzeros(1)
    if iseven(r)
        MPI_Ssend(sendbuf, right, 21, comm)
        MPI_Recv(recvbuf, left, 21, comm)
    else
        MPI_Recv(recvbuf, left, 21, comm)
        MPI_Ssend(sendbuf, right, 21, comm)
    end
    out[1] = recvbuf[1]
    request = MPI_Issend(sendbuf, right, 22, comm)
    MPI_Recv(recvbuf, left, 22, comm)
    MPI_Wait(request)
    out[2] = recvbuf[1]

    # Counts and displacements for 1, 2, ... elements of the ranks
    counts = mzeros(Int, n)
    displs = mzeros(Int, n)
    total = 0
    for i in 1:n
        counts[i] = i
        displs[i] = total
        total += i
    end

    # Allgatherv: rank r sends r + 1 copies of r + 1
    mine = mfill(Float64(r + 1), r + 1)
    gathered = mzeros(total)
    MPI_Allgatherv(mine, gathered, counts, displs, comm)
    out[3] = sum(gathered)
    out[4] = gathered[total]

    # Alltoallv: r sends j + 1 elements, 100 r + j, to the rank j; so it receives r + 1 elements from each rank
    sendcounts = mzeros(Int, n)
    sdispls = mzeros(Int, n)
    sent = 0
    for j in 1:n
        sendcounts[j] = j
        sdispls[j] = sent
        sent += j
    end
    data = mzeros(sent)
    for j in 1:n
        for k in 1:j
            data[sdispls[j] + k] = 100 * r + (j - 1)
        end
    end
    recvcounts = mzeros(Int, n)
    rdispls = mzeros(Int, n)
    for i in 1:n
        recvcounts[i] = r + 1
        rdispls[i] = (i - 1) * (r + 1)
    end
    received = mzeros(n * (r + 1))
    MPI_Alltoallv(data, sendcounts, sdispls, received, recvcounts, rdispls, comm)
    out[5] = sum(received)

    # Reduce_scatter_block: each rank has 2 elements for each rank, of r + 1
    contribution = mfill(Float64(r + 1), 2 * n)
    piece = mzeros(2)
    MPI_Reduce_scatter_block(contribution, piece, MPI_SUM, comm)
    out[6] = sum(piece)

    # Sendrecv_replace: the buffer goes round the ring
    ring = mfill(Float64(r), 1)
    MPI_Sendrecv_replace(ring, right, 23, left, 23, comm)
    out[7] = ring[1]

    # One-sided: every rank puts r + 1 in the memory of the rank 0, at the element r; then every rank gets the one that
    # it put back, and adds r + 1 to the first element of the rank 0
    window = mzeros(n)
    win = MPI_Win_create(window, comm)
    MPI_Win_fence(win)
    MPI_Put(sendbuf, 0, r, win)
    MPI_Win_fence(win)
    back = mzeros(1)
    MPI_Get(back, 0, r, win)
    MPI_Win_fence(win)
    out[8] = back[1]
    MPI_Accumulate(sendbuf, 0, 0, MPI_SUM, win)
    MPI_Win_fence(win)
    out[9] = window[1]
    out[10] = window[n]
    MPI_Win_free(win)

    # Text
    text = mzeros(UInt8, MPI_MAX_LIBRARY_VERSION_STRING)
    out[11] = MPI_Get_processor_name(text)
    out[12] = MPI_Get_library_version(text)
    out[13] = MPI_Error_string(MPI_SUCCESS, text)

    name = c"extra.0.b"
    name[7] += r % UInt8
    fwrite(name, out)
    free(out), free(sendbuf), free(recvbuf), free(counts), free(displs), free(mine), free(gathered)
    free(sendcounts), free(sdispls), free(data), free(recvcounts), free(rdispls), free(received)
    free(contribution), free(piece), free(ring), free(window), free(back), free(text)
    MPI_Finalize()
    return 0
end
