# Function to compile
function mpigraph(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    n == 4 || return 2
    out = mzeros(64)
    left = (r + 3) % 4
    right = (r + 1) % 4

    # A grid of 2 by 2 that wraps around in the first dimension and not in the second: the neighbors of a rank are, for each dimension, the
    # one before and the one after; where there is none, nothing is sent or received
    dims = mfill(Int32(2), 2)
    periods = mzeros(Int32, 2)
    periods[1] = 1
    cart = MPI_Cart_create(comm, dims, periods)
    out[1] = MPI_Topo_test(cart)
    indegree, outdegree = MPI_Neighbor_degrees(cart)
    out[2] = indegree
    out[3] = outdegree
    gdims, gperiods, gcoords = mzeros(Int32, 2), mzeros(Int32, 2), mzeros(Int32, 2)
    MPI_Cart_get(cart, gdims, gperiods, gcoords)
    out[4] = gperiods[1]
    out[5] = gperiods[2]
    out[6] = gcoords[1]
    out[7] = gcoords[2]
    mine = mfill(Float64(r), 1)
    gathered = mfill(-1.0, 4)
    MPI_Neighbor_allgather(mine, gathered, cart)
    for i in 1:4
        out[7 + i] = gathered[i]
    end
    # (the one that goes to the neighbor k is 10 r + k)
    sendall = mzeros(4)
    for k in 1:4
        sendall[k] = 10 * r + k
    end
    received = mfill(-1.0, 4)
    MPI_Neighbor_alltoall(sendall, received, cart)
    for i in 1:4
        out[11 + i] = received[i]
    end
    gathered2 = mfill(-1.0, 4)
    request = MPI_Ineighbor_allgather(mine, gathered2, cart)
    MPI_Wait(request)
    for i in 1:4
        out[15 + i] = gathered2[i]
    end
    received2 = mfill(-1.0, 4)
    request = MPI_Ineighbor_alltoall(sendall, received2, cart)
    MPI_Wait(request)
    for i in 1:4
        out[19 + i] = received2[i]
    end
    MPI_Comm_free(cart)

    # A ring with the direction of the edges: each rank receives from the one before it and sends to the one after
    src = mfill(Int32(left), 1)
    dst = mfill(Int32(right), 1)
    ring = MPI_Dist_graph_create_adjacent(comm, src, dst)
    out[24] = MPI_Topo_test(ring)
    indegree, outdegree, weighted = MPI_Dist_graph_neighbors_count(ring)
    out[25] = indegree
    out[26] = outdegree
    out[27] = weighted
    back_src, back_dst = mzeros(Int32, 1), mzeros(Int32, 1)
    MPI_Dist_graph_neighbors(ring, back_src, back_dst)
    out[28] = back_src[1]
    out[29] = back_dst[1]
    one = mfill(Float64(r), 1)
    from_left = mfill(-1.0, 1)
    MPI_Neighbor_allgather(one, from_left, ring)
    out[30] = from_left[1]
    sent = mfill(Float64(100 + r), 1)
    got = mfill(-1.0, 1)
    MPI_Neighbor_alltoall(sent, got, ring)
    out[31] = got[1]
    MPI_Comm_free(ring)

    # with weights on the edges
    srcw = mfill(Int32(1), 1)
    dstw = mfill(Int32(2), 1)
    wring = MPI_Dist_graph_create_adjacent(comm, src, srcw, dst, dstw)
    indegree, outdegree, weighted = MPI_Dist_graph_neighbors_count(wring)
    out[32] = weighted
    back_srcw, back_dstw = mzeros(Int32, 1), mzeros(Int32, 1)
    MPI_Dist_graph_neighbors(wring, back_src, back_srcw, back_dst, back_dstw)
    out[33] = back_srcw[1]
    out[34] = back_dstw[1]
    MPI_Comm_free(wring)

    # the same ring, made of edges that each rank gives from anywhere (here, the one from itself to the next)
    edge_src = mfill(Int32(r), 1)
    degrees = mfill(Int32(1), 1)
    edge_dst = mfill(Int32(right), 1)
    ring2 = MPI_Dist_graph_create(comm, edge_src, degrees, edge_dst)
    indegree, outdegree, weighted = MPI_Dist_graph_neighbors_count(ring2)
    out[35] = indegree
    out[36] = outdegree
    MPI_Dist_graph_neighbors(ring2, back_src, back_dst)
    out[37] = back_src[1]
    out[38] = back_dst[1]
    MPI_Comm_free(ring2)

    # A ring as a graph with no direction (rank 0 is connected to 1 and 3, rank 1 to 0 and 2, and so on)
    index = mzeros(Int32, 4)
    edges = mzeros(Int32, 8)
    for i in 1:4
        index[i] = 2 * i
        edges[2 * i - 1] = (i + 2) % 4 # (the node i - 1 is connected to i - 2 and i)
        edges[2 * i] = i % 4
    end
    graph = MPI_Graph_create(comm, index, edges)
    out[39] = MPI_Topo_test(graph)
    nnodes, nedges = MPI_Graphdims_get(graph)
    out[40] = nnodes
    out[41] = nedges
    nbs = mzeros(Int32, 2)
    MPI_Graph_neighbors(graph, r, nbs)
    out[42] = nbs[1]
    out[43] = nbs[2]
    out[44] = MPI_Graph_neighbors_count(graph, r)
    index2, edges2 = mzeros(Int32, 4), mzeros(Int32, 8)
    MPI_Graph_get(graph, index2, edges2)
    out[45] = index2[4]
    out[46] = edges2[2 * r + 1]
    pair = mfill(-1.0, 2)
    MPI_Neighbor_allgather(one, pair, graph)
    out[47] = pair[1]
    out[48] = pair[2]
    # (a different number from each neighbor: the first sends 1 element and the second 1, placed one after the other)
    counts = mfill(1, 2)
    displs = mzeros(Int, 2)
    displs[2] = 1
    pairv = mfill(-1.0, 2)
    MPI_Neighbor_allgatherv(one, pairv, counts, displs, graph)
    out[49] = pairv[1]
    out[50] = pairv[2]
    sendv = mzeros(2)
    sendv[1] = 10 * r + 1
    sendv[2] = 10 * r + 2
    recvv = mfill(-1.0, 2)
    MPI_Neighbor_alltoallv(sendv, counts, displs, recvv, counts, displs, graph)
    out[51] = recvv[1]
    out[52] = recvv[2]
    recvv2 = mfill(-1.0, 2)
    request = MPI_Ineighbor_alltoallv(sendv, counts, displs, recvv2, counts, displs, graph)
    MPI_Wait(request)
    out[53] = recvv2[1]
    out[54] = recvv2[2]
    pairv2 = mfill(-1.0, 2)
    request = MPI_Ineighbor_allgatherv(one, pairv2, counts, displs, graph)
    MPI_Wait(request)
    out[55] = pairv2[1]
    out[56] = pairv2[2]
    MPI_Comm_free(graph)

    name = c"graph.0.b"
    name[7] += r % UInt8
    fwrite(name, out)
    free(out), free(dims), free(periods), free(gdims), free(gperiods), free(gcoords), free(mine), free(gathered), free(sendall), free(received)
    free(gathered2), free(received2), free(src), free(dst), free(back_src), free(back_dst), free(one), free(from_left), free(sent), free(got)
    free(srcw), free(dstw), free(back_srcw), free(back_dstw), free(edge_src), free(degrees), free(edge_dst), free(index), free(edges)
    free(nbs), free(index2), free(edges2), free(pair), free(counts), free(displs), free(pairv), free(sendv), free(recvv), free(recvv2), free(pairv2)
    MPI_Finalize()
    return 0
end
