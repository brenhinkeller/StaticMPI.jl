# Function to compile
function mpiabort(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1
    comm = MPI_COMM_WORLD
    MPI_Comm_rank(comm) == 0 && MPI_Abort(comm, 3)
    MPI_Barrier(comm) # (the others wait here until they are stopped)
    MPI_Finalize()
    return 0
end
