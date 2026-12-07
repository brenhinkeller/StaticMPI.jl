# Function to compile
function mpifileseq(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    r = MPI_Comm_rank(comm)
    out = mzeros(10)

    # Each rank has a file of its own (on MPI_COMM_SELF), written with the file pointer that moves with each write: blocking
    # (MPI_File_write, with and without the status that it makes), collective, and nonblocking
    name = c"fileseq.0.b"
    name[9] += r % UInt8
    first = mfill(Float64(r + 1), 3)
    second = mfill(Float64(r + 10), 3)
    third = mfill(Float64(r + 100), 3)
    fp = MPI_File_open(MPI_COMM_SELF, name, MPI_MODE_CREATE | MPI_MODE_WRONLY)
    status = MPI_File_write(fp, first)
    out[1] = MPI_Get_count(status, Float64) # (the status that MPI_File_write returns: 3 elements were written)
    MPI_File_write_all(fp, second)
    request = MPI_File_iwrite(fp, third)
    MPI_Wait(request)
    MPI_File_close(fp)

    # and read in the same way, from the beginning
    a, b, c = mzeros(3), mzeros(3), mzeros(3)
    fp = MPI_File_open(MPI_COMM_SELF, name, MPI_MODE_RDONLY)
    status = MPI_File_read(fp, a)
    out[2] = MPI_Get_count(status, Float64)
    MPI_File_read_all(fp, b)
    request = MPI_File_iread(fp, c)
    MPI_Wait(request)
    MPI_File_close(fp)
    out[3] = a[1] + a[2] + a[3]
    out[4] = b[1] + b[2] + b[3]
    out[5] = c[1] + c[2] + c[3]
    MPI_Barrier(comm)

    # (the files are what the test looks at: the program says that what it read is what it wrote)
    ok = out[1] == 3 && out[2] == 3 && out[3] == 3 * (r + 1) && out[4] == 3 * (r + 10) && out[5] == 3 * (r + 100)
    free(out), free(first), free(second), free(third), free(a), free(b), free(c)
    MPI_Finalize()
    return ok ? 0 : 3
end
