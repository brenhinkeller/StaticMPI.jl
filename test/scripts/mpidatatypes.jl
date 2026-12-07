# Datatypes that are made from the numbers of an array: a piece of a matrix, a row, blocks at places, and a file that is
# interleaved by the ranks
function mpidatatypes(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(20)
    right = (r + 1) % n
    left = (r + n - 1) % n

    # The rows 2:3 and columns 2:4 of a 4x5 matrix, into the rows 1:2 and columns 3:5 of another
    A = mzeros(4, 5)
    for j in 1:5, i in 1:4
        A[i, j] = 100r + 10i + j
    end
    B = mzeros(4, 5)
    from = MPI_Type_subarray(Float64, (4, 5), (2:3, 2:4))
    to = MPI_Type_subarray(Float64, (4, 5), (1:2, 3:5))
    MPI_Sendrecv(MPI_Typed(A, from, 1), right, 41, MPI_Typed(B, to, 1), left, 41, comm)
    for j in 1:3, i in 1:2
        out[(j - 1) * 2 + i] = B[i, 2 + j]
    end
    out[7] = B[1, 1] + B[3, 3] + B[4, 5] + B[2, 2] # (what it did not reach)
    (lb, extent) = MPI_Type_get_extent(from)
    out[18] = lb
    out[19] = extent # the whole matrix: 4 * 5 * 8
    out[20] = MPI_Type_size(from) # the 6 numbers

    # Three in a row, as one element
    v = mzeros(6)
    for k in 1:6
        v[k] = 100r + k
    end
    row = MPI_Type_contiguous(Float64, 3)
    got = mzeros(3)
    MPI_Sendrecv(MPI_Typed(v, row, 1), right, 42, got, left, 42, comm)
    out[8], out[9], out[10] = got[1], got[2], got[3]

    # The elements 1, 4 and 5 of the vector (blocks of 1 and 2, from 0 and 3), and 1, 2, 5 and 6 (blocks of 2, from 0 and 4)
    lengths = mzeros(Int32, 2)
    places = mzeros(Int32, 2)
    lengths[1], lengths[2] = 1, 2
    places[1], places[2] = 0, 3
    ix = MPI_Type_indexed(Float64, lengths, places)
    got3 = mzeros(3)
    MPI_Sendrecv(MPI_Typed(v, ix, 1), right, 43, got3, left, 43, comm)
    out[11], out[12], out[13] = got3[1], got3[2], got3[3]
    places[2] = 4
    bl = MPI_Type_indexed_block(Float64, 2, places)
    got4 = mzeros(4)
    MPI_Sendrecv(MPI_Typed(v, bl, 1), right, 44, got4, left, 44, comm)
    out[14], out[15], out[16], out[17] = got4[1], got4[2], got4[3], got4[4]

    # A file that has the numbers of the ranks one after the other: each rank sees every n-th number of it, from its own
    ft = MPI_Type_resized(MPI_Type_create(Float64), 0, 8n)
    fp = MPI_File_open(comm, c"datatypes.b", MPI_MODE_CREATE | MPI_MODE_WRONLY)
    MPI_File_set_view(fp, 8r, Float64, ft)
    mine = mzeros(3)
    for k in 1:3
        mine[k] = 10r + k
    end
    MPI_File_write_all(fp, mine)
    MPI_File_close(fp)

    MPI_Type_free(from), MPI_Type_free(to), MPI_Type_free(row), MPI_Type_free(ix), MPI_Type_free(bl), MPI_Type_free(ft)

    name = c"datatypes.0.b"
    name[11] += r % UInt8
    fwrite(name, out)
    free(out), free(A), free(B), free(v), free(got), free(got3), free(got4), free(lengths), free(places), free(mine)
    MPI_Finalize()
    return 0
end
