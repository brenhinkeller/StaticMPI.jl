# Matched probes: a message of a size that is not known is probed for, a buffer of its size is made, and exactly that
# message is received (also when it is not the first that arrived)
function mpimprobe(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(12)
    right = (r + 1) % n
    left = (r + n - 1) % n

    # to the right: r + 1 numbers (tag 61), then 2 (tag 62), 3 (tag 63) and 1 (tag 64)
    m1 = mzeros(r + 1)
    for k in 1:r + 1
        m1[k] = 100r + k
    end
    m2, m3, m4 = mzeros(2), mzeros(3), mzeros(1)
    for k in 1:3
        k <= 2 && (m2[k] = 10r + k)
        m3[k] = 1000r + k
    end
    m4[1] = r + 0.5
    requests = mfill(MPI_REQUEST_NULL, 4)
    requests[1] = MPI_Isend(m1, right, 61, comm)
    requests[2] = MPI_Isend(m2, right, 62, comm)
    requests[3] = MPI_Isend(m3, right, 63, comm)
    requests[4] = MPI_Isend(m4, right, 64, comm)

    # the size is in the status: probe, make the buffer, receive that message
    message, status = MPI_Mprobe(MPI_ANY_SOURCE, 61, comm)
    count = MPI_Get_count(status, Float64)
    buffer = mzeros(count)
    received = MPI_Mrecv(buffer, message)
    out[1] = count
    out[2] = MPI_Status_source(received)
    out[3] = MPI_Status_tag(received)
    out[4] = sum(buffer)

    # two messages probed in the opposite order of the one they were sent in, and received in the first order
    message63, status63 = MPI_Mprobe(left, 63, comm)
    message62, status62 = MPI_Mprobe(left, 62, comm)
    b63, b62 = mzeros(MPI_Get_count(status63, Float64)), mzeros(MPI_Get_count(status62, Float64))
    MPI_Mrecv(b62, message62)
    MPI_Mrecv(b63, message63)
    out[5] = length(b63)
    out[6] = length(b62)
    out[7] = sum(b62)
    out[8] = sum(b63)

    # without waiting, and received without waiting
    flag, message64, status64 = MPI_Improbe(left, 64, comm)
    while !flag
        flag, message64, status64 = MPI_Improbe(left, 64, comm)
    end
    b64 = mzeros(1)
    request = MPI_Imrecv(b64, message64)
    MPI_Wait(request)
    out[9] = b64[1]

    # nothing is probed for MPI_PROC_NULL
    none, none_status = MPI_Mprobe(MPI_PROC_NULL, 0, comm)
    out[10] = none == MPI_MESSAGE_NO_PROC
    out[11] = MPI_Get_count(MPI_Mrecv(b64, none), Float64)

    MPI_Waitall(requests)
    out[12] = 1
    name = c"mprobe.0.b"
    name[8] += r % UInt8
    fwrite(name, out)
    free(out), free(m1), free(m2), free(m3), free(m4), free(requests), free(buffer), free(b63), free(b62), free(b64)
    MPI_Finalize()
    return 0
end
