# Structs that are sent as they are: with padding between the fields, with a tuple in one, and one in another
struct TypesParticle
    x::Float64
    id::Int32
    flag::Int8
end
struct TypesCell
    position::NTuple{3,Float32}
    particle::TypesParticle
    count::Int64
end

# Function to compile
function mpitypes(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(25)
    right = (r + 1) % n
    left = (r + n - 1) % n

    particle_type = MPI_Type_create(TypesParticle)
    out[1] = MPI_Type_size(particle_type) # the bytes of the data: 8 + 4 + 1

    # Sendrecv of two particles round the ring
    sent = mzeros(TypesParticle, 2)
    sent[1] = TypesParticle(r + 0.5, r + 1, r)
    sent[2] = TypesParticle(r + 0.25, r + 10, r + 20)
    received = mzeros(TypesParticle, 2)
    status = MPI_Sendrecv(MPI_Typed(sent, particle_type), right, 31, MPI_Typed(received, particle_type), left, 31, comm)
    out[2] = received[1].x
    out[3] = received[1].id
    out[4] = received[1].flag
    out[5] = received[2].x
    out[6] = received[2].id
    out[7] = received[2].flag
    out[8] = MPI_Get_count(status, particle_type) # two elements

    # A broadcast of a cell: a tuple of numbers, a struct and a number
    cell_type = MPI_Type_create(TypesCell)
    cells = mzeros(TypesCell, 1)
    r == 0 && (cells[1] = TypesCell((1.5f0, 2.5f0, 3.5f0), TypesParticle(4.5, 5, 6), 7))
    MPI_Bcast(MPI_Typed(cells, cell_type), 0, comm)
    out[9] = cells[1].position[1]
    out[10] = cells[1].position[2]
    out[11] = cells[1].position[3]
    out[12] = cells[1].particle.x
    out[13] = cells[1].particle.id
    out[14] = cells[1].particle.flag
    out[15] = cells[1].count

    # A gather of one particle of each rank
    mine = mzeros(TypesParticle, 1)
    mine[1] = TypesParticle(r, r + 100, r + 1)
    everyone = mzeros(TypesParticle, n)
    MPI_Gather(MPI_Typed(mine, particle_type), MPI_Typed(everyone, particle_type), 0, comm)
    if r == 0
        for i in 1:n
            out[15 + i] = everyone[i].id
        end
    end

    # A tuple, as a type of its own
    pair_type = MPI_Type_create(Tuple{Int32,Float64})
    pairs = mzeros(Tuple{Int32,Float64}, 1)
    pairs[1] = (Int32(r), r + 0.5)
    pairs2 = mzeros(Tuple{Int32,Float64}, 1)
    MPI_Sendrecv(MPI_Typed(pairs, pair_type), right, 32, MPI_Typed(pairs2, pair_type), left, 32, comm)
    out[20] = pairs2[1][1]
    out[21] = pairs2[1][2]

    # A row of a matrix that is stored by columns: 4 elements that are 3 from one another
    matrix = mzeros(3, 4)
    for j in 1:4, i in 1:3
        matrix[i, j] = 10 * i + j
    end
    row_type = MPI_Type_vector(Float64, 4, 1, 3)
    row = mzeros(4)
    if r == 0
        MPI_Send(MPI_Typed(matrix, row_type, 1), 1, 33, comm)
    elseif r == 1
        MPI_Recv(row, 0, 33, comm)
        for j in 1:4
            out[21 + j] = row[j]
        end
    end

    MPI_Type_free(particle_type)
    MPI_Type_free(cell_type)
    MPI_Type_free(pair_type)
    MPI_Type_free(row_type)

    name = c"types.0.b"
    name[7] += r % UInt8
    fwrite(name, out)
    free(out), free(sent), free(received), free(cells), free(mine), free(everyone), free(pairs), free(pairs2), free(matrix), free(row)
    MPI_Finalize()
    return 0
end
