# The transpose of a matrix that is spread over the ranks, by rows (2 rows of 8 columns for each of the 4 ranks): to each
# rank a piece of the matrix as it is (a subarray), and from each rank a piece that goes into its place as a transposed
# block (a vector of a number with the stride of a column, with the extent of a number), without packing
function mpialltoallw(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(36)

    A = mzeros(2, 8) # the rows 2r+1:2r+2 of the matrix G[i, j] = 10i + j
    for j in 1:8, a in 1:2
        A[a, j] = 10 * (2r + a) + j
    end
    B = mzeros(2, 8)
    B2 = mzeros(2, 8)

    counts_s, counts_r = mfill(1, n), mfill(2, n)
    sdispls, rdispls = mzeros(Int, n), mzeros(Int, n)
    stypes = mfill(MPI_DATATYPE_NULL, n)
    rtypes = mfill(MPI_DATATYPE_NULL, n)
    column = MPI_Type_vector(Float64, 2, 1, 2) # 2 numbers, one column of the matrix apart
    transposed = MPI_Type_resized(column, 0, 8) # the next one starts a number after
    for p in 0:n - 1
        stypes[p + 1] = MPI_Type_subarray(Float64, (2, 8), (1:2, 2p + 1:2p + 2))
        rtypes[p + 1] = transposed
        rdispls[p + 1] = 32p # bytes: 2p columns of 2 numbers
    end
    MPI_Alltoallw(A, counts_s, sdispls, stypes, B, counts_r, rdispls, rtypes, comm)
    request = MPI_Ialltoallw(A, counts_s, sdispls, stypes, B2, counts_r, rdispls, rtypes, comm)
    MPI_Wait(request)
    for k in 1:16
        out[k] = B[k]
        out[16 + k] = B2[k]
    end

    # a neighbor exchange in a ring, with a different datatype for each of the two neighbors
    dims, periods = mzeros(Int32, 1), mzeros(Int32, 1)
    dims[1], periods[1] = n, 1
    ring = MPI_Cart_create(comm, dims, periods)
    one_number = MPI_Type_create(Float64)
    one_contiguous = MPI_Type_contiguous(Float64, 1)
    ntypes = mfill(one_number, 2)
    ntypes[2] = one_contiguous
    ncounts = mfill(1, 2)
    nsdispls, nrdispls = mzeros(Int, 2), mzeros(Int, 2)
    nsdispls[2] = 8
    nrdispls[2] = 8
    tosend = mzeros(2)
    tosend[1], tosend[2] = r + 0.25, r + 0.75 # to the left, to the right
    received = mzeros(2)
    MPI_Neighbor_alltoallw(tosend, ncounts, nsdispls, ntypes, received, ncounts, nrdispls, ntypes, ring)
    out[33], out[34] = received[1], received[2]
    request = MPI_Ineighbor_alltoallw(tosend, ncounts, nsdispls, ntypes, received, ncounts, nrdispls, ntypes, ring)
    MPI_Wait(request)
    out[35], out[36] = received[1], received[2]

    for p in 1:n
        MPI_Type_free(stypes[p])
    end
    MPI_Type_free(column), MPI_Type_free(transposed), MPI_Type_free(one_contiguous)

    name = c"alltoallw.0.b"
    name[11] += r % UInt8
    fwrite(name, out)
    free(out), free(A), free(B), free(B2), free(counts_s), free(counts_r), free(sdispls), free(rdispls), free(stypes), free(rtypes)
    free(dims), free(periods), free(ntypes), free(ncounts), free(nsdispls), free(nrdispls), free(tosend), free(received)
    MPI_Finalize()
    return 0
end
