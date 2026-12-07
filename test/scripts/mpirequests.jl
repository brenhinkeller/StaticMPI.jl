# Function to compile
function mpirequests(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    n == 4 || return 2 # (the ranks 1, 2 and 3 send to the rank 0)
    out = mzeros(12)

    # The ranks 1, 2 and 3 send a number in each of three rounds; the rank 0 receives each with a request, and finishes the
    # requests in a different way in each round: MPI_Waitsome, MPI_Testany and MPI_Testsome
    b1, b2, b3 = mzeros(1), mzeros(1), mzeros(1)
    requests = mfill(MPI_REQUEST_NULL, 3)
    indices = mzeros(Int32, 3)
    statuses = mfill(MPI_STATUS_NULL, 3)
    for round in 0:2
        if r == 0
            requests[1] = MPI_Irecv(b1, 1, round, comm)
            requests[2] = MPI_Irecv(b2, 2, round, comm)
            requests[3] = MPI_Irecv(b3, 3, round, comm)
            total = 0
            polls = 0
            while total < 3 && polls < 100_000_000
                polls += 1
                if round == 0
                    # (Waitsome waits: MPI_UNDEFINED when none is left to wait for)
                    m = MPI_Waitsome(requests, indices, statuses)
                    m == MPI_UNDEFINED && break
                    total += m
                elseif round == 1
                    # (Testany: a finished request has its index, and, once all are done, the index is MPI_UNDEFINED)
                    flag, index = MPI_Testany(requests, statuses)
                    if flag && index != MPI_UNDEFINED
                        total += 1
                    end
                else
                    m = MPI_Testsome(requests, indices, statuses)
                    m > 0 && (total += m)
                end
            end
            out[2 * round + 1] = b1[1] + b2[1] + b3[1]
            out[2 * round + 2] = total
        else
            msg = mfill(Float64(10 * r + round), 1)
            MPI_Send(msg, 0, round, comm)
            free(msg)
        end
    end

    # MPI_Request_get_status says that a request is done without finishing it: the status is that of the message
    if r == 0
        one = mzeros(1)
        request = MPI_Irecv(one, 1, 3, comm)
        flag, status = MPI_Request_get_status(request)
        while !flag
            flag, status = MPI_Request_get_status(request)
        end
        out[7] = MPI_Status_source(status)
        out[8] = MPI_Status_tag(status)
        MPI_Wait(request)
        out[9] = one[1]
        free(one)
    elseif r == 1
        msg = mfill(77.0, 1)
        MPI_Send(msg, 0, 3, comm)
        free(msg)
    end

    # MPI_Request_free: the send finishes without the program waiting for it
    right = (r + 1) % n
    left = (r + n - 1) % n
    sendbuf = mfill(Float64(5 * r + 1), 1)
    recvbuf = mzeros(1)
    sreq = MPI_Isend(sendbuf, right, 5, comm)
    MPI_Request_free(sreq)
    MPI_Recv(recvbuf, left, 5, comm)
    out[10] = recvbuf[1]
    MPI_Barrier(comm)

    name = c"requests.0.b"
    name[10] += r % UInt8
    fwrite(name, out)
    free(out), free(b1), free(b2), free(b3), free(requests), free(indices), free(statuses), free(sendbuf), free(recvbuf)
    MPI_Finalize()
    return 0
end
