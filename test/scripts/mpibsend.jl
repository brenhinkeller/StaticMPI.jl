# Buffered sends: the message is copied at once, so the array can change after the send, and all the ranks send before
# any of them receives
function mpibsend(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(12)
    right = (r + 1) % n
    left = (r + n - 1) % n

    # room for the four messages that are sent: 3, 2, 1 and 1 numbers, each with what MPI needs besides
    per_number = MPI_Pack_size(1, Float64, comm)
    out[9] = per_number
    needed = 7 * per_number + 4 * MPI_BSEND_OVERHEAD
    attached = mzeros(UInt8, needed)
    MPI_Buffer_attach(attached)

    a = mzeros(3)
    for k in 1:3
        a[k] = 100r + k
    end
    MPI_Bsend(a, right, 71, comm)
    a[1] = a[2] = a[3] = -1 # (the message does not change)
    b = mzeros(2)
    b[1], b[2] = 10r + 1, 10r + 2
    request = MPI_Ibsend(b, right, 72, comm)
    b[1] = b[2] = -1
    MPI_Wait(request)
    c = mzeros(1)
    persistent = MPI_Bsend_init(c, right, 73, comm)
    c[1] = r + 0.5
    MPI_Start(persistent)
    MPI_Wait(persistent)
    c[1] = r + 0.75
    MPI_Start(persistent)
    MPI_Wait(persistent)
    MPI_Request_free(persistent)

    # now the receives
    got3, got2, got1, got1b = mzeros(3), mzeros(2), mzeros(1), mzeros(1)
    MPI_Recv(got3, left, 71, comm)
    MPI_Recv(got2, left, 72, comm)
    MPI_Recv(got1, left, 73, comm)
    MPI_Recv(got1b, left, 73, comm)
    out[1], out[2], out[3] = got3[1], got3[2], got3[3]
    out[4], out[5] = got2[1], got2[2]
    out[6], out[7] = got1[1], got1b[1]

    out[8] = MPI_Buffer_detach() == needed
    MPI_Barrier(comm)

    name = c"bsend.0.b"
    name[7] += r % UInt8
    fwrite(name, out)
    free(out), free(attached), free(a), free(b), free(c), free(got3), free(got2), free(got1), free(got1b)
    MPI_Finalize()
    return 0
end
