# Function to compile
function mpigroups(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    n == 4 || return 2
    out = mzeros(40)

    # Groups: the world, the even ranks, the others, and what is made of them
    world = MPI_Comm_group(comm)
    out[1] = MPI_Group_size(world)
    out[2] = MPI_Group_rank(world)
    ranks = mzeros(Int32, 2)
    ranks[1] = 0
    ranks[2] = 2
    evens = MPI_Group_incl(world, ranks)
    odds = MPI_Group_excl(world, ranks)
    out[3] = MPI_Group_size(evens)
    out[4] = MPI_Group_rank(evens) # (MPI_UNDEFINED for the odd ranks)
    out[5] = MPI_Group_rank(odds)
    joined = MPI_Group_union(evens, odds)
    both = MPI_Group_intersection(evens, odds)
    rest = MPI_Group_difference(world, evens)
    out[6] = MPI_Group_size(joined)
    out[7] = MPI_Group_size(both)
    out[8] = MPI_Group_size(rest)
    out[9] = MPI_Group_compare(evens, evens)
    out[10] = MPI_Group_compare(evens, odds)
    out[11] = MPI_Group_compare(world, joined) # (the same ranks, in another order)
    theirs = mzeros(Int32, 2)
    idx = mzeros(Int32, 2)
    idx[2] = 1
    MPI_Group_translate_ranks(odds, idx, world, theirs) # (the ranks 0 and 1 of the odd group are the ranks 1 and 3 of the world)
    out[12] = theirs[1]
    out[13] = theirs[2]
    # a communicator of a group (the ranks that are not in it get MPI_COMM_NULL)
    evencomm = MPI_Comm_create(comm, evens)
    if evencomm.x == MPI_COMM_NULL.x
        out[14] = -1
    else
        out[14] = MPI_Comm_size(evencomm)
        out[15] = MPI_Comm_rank(evencomm)
        MPI_Comm_free(evencomm)
    end
    MPI_Group_free(evens), MPI_Group_free(odds), MPI_Group_free(joined), MPI_Group_free(both), MPI_Group_free(rest), MPI_Group_free(world)

    # A grid of 2 by 2, that wraps around in the first dimension and not in the second
    dims = mzeros(Int32, 2)
    MPI_Dims_create(4, dims)
    out[16] = dims[1]
    out[17] = dims[2]
    periods = mzeros(Int32, 2)
    periods[1] = 1
    cart = MPI_Cart_create(comm, dims, periods)
    out[18] = MPI_Cartdim_get(cart)
    coords = mzeros(Int32, 2)
    MPI_Cart_coords(cart, r, coords)
    out[19] = coords[1]
    out[20] = coords[2]
    out[21] = MPI_Cart_rank(cart, coords)
    source, dest = MPI_Cart_shift(cart, 0, 1)
    out[22] = source
    out[23] = dest
    source, dest = MPI_Cart_shift(cart, 1, 1)
    out[24] = source
    out[25] = dest
    remain = mzeros(Int32, 2)
    remain[2] = 1
    row = MPI_Cart_sub(cart, remain)
    out[26] = MPI_Comm_size(row)
    out[27] = MPI_Comm_rank(row)
    MPI_Comm_free(row)
    MPI_Comm_free(cart)

    # Info
    info = MPI_Info_create()
    MPI_Info_set(info, c"alpha", c"first")
    MPI_Info_set(info, c"beta", c"second value")
    out[28] = MPI_Info_get_nkeys(info)
    text = mzeros(UInt8, MPI_MAX_INFO_VAL + 1)
    out[29] = MPI_Info_get_string(info, c"beta", text)
    out[30] = text[1] # 's'
    out[31] = text[12]
    out[32] = MPI_Info_get_string(info, c"missing", text) # (-1)
    key = mzeros(UInt8, MPI_MAX_INFO_KEY + 1)
    MPI_Info_get_nthkey(info, 0, key)
    out[33] = key[1] # the first key that was set: 'a'
    copy = MPI_Info_dup(info)
    MPI_Info_delete(info, c"alpha")
    out[34] = MPI_Info_get_nkeys(info)
    out[35] = MPI_Info_get_nkeys(copy)
    dupcomm = MPI_Comm_dup_with_info(comm, copy)
    out[36] = MPI_Comm_size(dupcomm)
    MPI_Comm_free(dupcomm)
    MPI_Info_free(info), MPI_Info_free(copy)

    name = c"groups.0.b"
    name[8] += r % UInt8
    fwrite(name, out)
    free(out), free(ranks), free(idx), free(theirs), free(dims), free(periods), free(coords), free(remain), free(text), free(key)
    MPI_Finalize()
    return 0
end
