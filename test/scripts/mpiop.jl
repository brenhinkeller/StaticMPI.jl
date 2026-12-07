# Operations of the program's own: the number of the largest absolute value (it has a datatype of its own: a Float64),
# and the product of 2x2 matrices (a struct, which is not commutative)
struct OpMat
    a::Float64
    b::Float64
    c::Float64
    d::Float64
end
@mpi_op maxabs(x::Float64, y::Float64) = abs(x) > abs(y) ? x : y
@mpi_op matprod(x::OpMat, y::OpMat) = OpMat(x.a * y.a + x.b * y.c, x.a * y.b + x.b * y.d, x.c * y.a + x.d * y.c, x.c * y.b + x.d * y.d)

function mpiop(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(14)

    # maxabs: of 1, -2, 3, -4 (the numbers of the ranks)
    big = MPI_Op_create(@mpi_function(maxabs), true)
    out[1] = MPI_Op_commutative(big)
    x = mfill(Float64(r % 2 == 0 ? r + 1 : -(r + 1)), 1)
    y = mzeros(1)
    MPI_Allreduce(x, y, big, comm)
    out[2] = y[1]
    MPI_Reduce(x, y, big, 1, comm)
    r == 1 && (out[3] = y[1])
    MPI_Scan(x, y, big, comm)
    out[4] = y[1] # the largest of the ranks up to this one

    # the product of the matrices [1 r; 1 0] in the order of the ranks, which is not the same in any other order
    prod = MPI_Op_create(@mpi_function(matprod), false)
    out[5] = MPI_Op_commutative(prod)
    mat_type = MPI_Type_create(OpMat)
    m = mzeros(OpMat, 1)
    m[1] = OpMat(1, r, 1, 0)
    total = mzeros(OpMat, 1)
    MPI_Allreduce(MPI_Typed(m, mat_type, 1), MPI_Typed(total, mat_type, 1), prod, comm)
    out[6], out[7], out[8], out[9] = total[1].a, total[1].b, total[1].c, total[1].d
    MPI_Scan(MPI_Typed(m, mat_type, 1), MPI_Typed(total, mat_type, 1), prod, comm)
    out[10], out[11], out[12], out[13] = total[1].a, total[1].b, total[1].c, total[1].d

    MPI_Op_free(big)
    MPI_Op_free(prod)
    MPI_Type_free(mat_type)

    name = c"op.0.b"
    name[4] += r % UInt8
    fwrite(name, out)
    free(out), free(x), free(y), free(m), free(total)
    MPI_Finalize()
    return 0
end
