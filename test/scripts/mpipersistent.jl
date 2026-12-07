# Persistent requests: set up once with their buffers, started and waited for again with the data that is in them then
function mpipersistent(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(22)
    right = (r + 1) % n
    left = (r + n - 1) % n

    # A send to the right and a receive from the left, started together (MPI_Startall) three times
    sbuf, rbuf = mzeros(1), mzeros(1)
    requests = mfill(MPI_REQUEST_NULL, 2)
    requests[1] = MPI_Send_init(sbuf, right, 51, comm)
    requests[2] = MPI_Recv_init(rbuf, left, 51, comm)
    for it in 1:3
        sbuf[1] = 100r + it
        MPI_Startall(requests)
        MPI_Wait(requests[1])
        MPI_Wait(requests[2])
        out[it] = rbuf[1]
    end
    MPI_Request_free(requests[1])
    MPI_Request_free(requests[2])

    # The synchronous send, started one at a time
    ssend = MPI_Ssend_init(sbuf, left, 52, comm)
    recv = MPI_Recv_init(rbuf, right, 52, comm)
    sbuf[1] = 7r
    MPI_Start(ssend)
    MPI_Start(recv)
    MPI_Wait(ssend)
    MPI_Wait(recv)
    out[4] = rbuf[1] # 7 * right
    MPI_Request_free(ssend)
    MPI_Request_free(recv)

    # A sum of all the ranks
    x, y = mzeros(1), mzeros(1)
    allreduce = MPI_Allreduce_init(x, y, MPI_SUM, comm)
    for it in 1:3
        x[1] = r + it
        MPI_Start(allreduce)
        MPI_Wait(allreduce)
        out[4 + it] = y[1]
    end
    MPI_Request_free(allreduce)

    # A broadcast from the rank 0
    b = mzeros(2)
    bcast = MPI_Bcast_init(b, 0, comm)
    for it in 1:3
        r == 0 && (b[1] = 10it)
        MPI_Start(bcast)
        MPI_Wait(bcast)
        out[7 + it] = b[1]
    end
    MPI_Request_free(bcast)

    # A barrier, twice
    barrier = MPI_Barrier_init(comm)
    MPI_Start(barrier)
    MPI_Wait(barrier)
    MPI_Start(barrier)
    MPI_Wait(barrier)
    MPI_Request_free(barrier)
    out[11] = 1

    # Gather, reduce, scatter, allgather and alltoall, with the data of the second time
    s, g = mzeros(1), mzeros(n)
    gather = MPI_Gather_init(s, g, 0, comm)
    reduce = MPI_Reduce_init(x, y, MPI_SUM, 0, comm)
    scatterbuf, scattered = mzeros(n), mzeros(1)
    scatter = MPI_Scatter_init(scatterbuf, scattered, 0, comm)
    ag = mzeros(n)
    allgather = MPI_Allgather_init(s, ag, comm)
    a2a_send, a2a_recv = mzeros(n), mzeros(n)
    alltoall = MPI_Alltoall_init(a2a_send, a2a_recv, comm)
    for it in 1:2
        s[1] = r + it
        x[1] = 10r + it
        for k in 1:n
            scatterbuf[k] = 10k * it
            a2a_send[k] = 100r + k + it
        end
        MPI_Start(gather)
        MPI_Wait(gather)
        MPI_Start(reduce)
        MPI_Wait(reduce)
        MPI_Start(scatter)
        MPI_Wait(scatter)
        MPI_Start(allgather)
        MPI_Wait(allgather)
        MPI_Start(alltoall)
        MPI_Wait(alltoall)
        if r == 0
            out[11 + it] = g[1] + g[2] + g[3] + g[4]
            out[13 + it] = y[1]
        end
    end
    out[16] = scattered[1]
    out[17] = ag[1] + ag[2] + ag[3] + ag[4]
    out[18] = a2a_recv[1]
    out[19] = a2a_recv[4]
    MPI_Request_free(gather), MPI_Request_free(reduce), MPI_Request_free(scatter), MPI_Request_free(allgather), MPI_Request_free(alltoall)

    name = c"persistent.0.b"
    name[12] += r % UInt8
    fwrite(name, out)
    free(out), free(sbuf), free(rbuf), free(requests), free(x), free(y), free(b), free(s), free(g), free(scatterbuf), free(scattered)
    free(ag), free(a2a_send), free(a2a_recv)
    MPI_Finalize()
    return 0
end
