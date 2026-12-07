# Function to compile
function mpirma(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(12)

    # The memory of the rank 0 is a counter, a slot that one rank gets, and two elements that all add to
    window = mzeros(Int, 4)
    win = MPI_Win_create(window, comm)
    one = mfill(1, 1)
    ticket = mzeros(Int, 1)

    # Every rank takes a ticket (the value of the counter, which it adds 1 to): the tickets are 0, 1, 2 and 3 in some order
    MPI_Win_lock(MPI_LOCK_SHARED, 0, win)
    MPI_Fetch_and_op(one, ticket, MPI_SUM, 0, 0, win)
    MPI_Win_unlock(0, win)
    out[1] = ticket[1]

    # Every rank tries to set the slot from 0 to its rank + 1: one succeeds (what was there is 0)
    mine = mfill(r + 1, 1)
    expected = mzeros(Int, 1)
    found = mzeros(Int, 1)
    MPI_Win_lock(MPI_LOCK_EXCLUSIVE, 0, win)
    MPI_Compare_and_swap(mine, expected, found, 0, 1, win)
    MPI_Win_unlock(0, win)
    out[2] = found[1] == 0 ? r + 1 : 0

    # Every rank adds r + 1 to two elements, and gets what was there
    add = mfill(r + 1, 2)
    before = mzeros(Int, 2)
    MPI_Win_lock(MPI_LOCK_SHARED, 0, win)
    MPI_Get_accumulate(add, before, MPI_SUM, 0, 2, win)
    MPI_Win_unlock(0, win)
    out[3] = before[1] + before[2] # (0 or more)

    MPI_Barrier(comm)

    # Reading the counter and the slot with MPI_NO_OP, as the rank that holds them: with a lock on all ranks and a flush of them all, and with a lock on one and a flush of it
    none = mzeros(Int, 1)
    seen = mzeros(Int, 1)
    MPI_Win_lock_all(win)
    MPI_Fetch_and_op(none, seen, MPI_NO_OP, 0, 0, win)
    MPI_Win_flush_all(win)
    out[4] = seen[1] # (the counter: 4)
    MPI_Win_unlock_all(win)
    MPI_Win_lock(MPI_LOCK_SHARED, 0, win)
    MPI_Fetch_and_op(none, seen, MPI_NO_OP, 0, 1, win)
    MPI_Win_flush(0, win)
    out[5] = seen[1] # (the slot: the rank + 1 of the rank that set it)
    MPI_Win_unlock(0, win)
    seen2 = mzeros(Int, 2)
    zeros2 = mzeros(Int, 2)
    MPI_Win_lock(MPI_LOCK_SHARED, 0, win)
    MPI_Get_accumulate(zeros2, seen2, MPI_NO_OP, 0, 2, win)
    MPI_Win_unlock(0, win)
    out[6] = seen2[1] # (10)
    out[7] = seen2[2]

    # What the rank 0 has itself
    MPI_Barrier(comm)
    MPI_Win_lock_all(win)
    MPI_Win_sync(win)
    if r == 0
        out[8] = window[1]
        out[9] = window[2]
        out[10] = window[3]
        out[11] = window[4]
    end
    MPI_Win_unlock_all(win)
    MPI_Barrier(comm)

    name = c"rma.0.b"
    name[5] += r % UInt8
    fwrite(name, out)
    MPI_Win_free(win)
    free(out), free(window), free(one), free(ticket), free(mine), free(expected), free(found), free(add), free(before), free(none), free(seen), free(seen2), free(zeros2)
    MPI_Finalize()
    return 0
end
