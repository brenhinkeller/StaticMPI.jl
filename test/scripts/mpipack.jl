# Different things in one message: a count, that many numbers, a struct, and two bytes, packed into a buffer of bytes,
# sent to the right, and unpacked in the same order
struct PackParticle
    x::Float64
    id::Int32
    flag::Int8
end

function mpipack(argc, argv)
    MPI_Init(argc, argv) == MPI_SUCCESS || return 1

    comm = MPI_COMM_WORLD
    n, r = MPI_Comm_size(comm), MPI_Comm_rank(comm)
    out = mzeros(12)
    right = (r + 1) % n
    left = (r + n - 1) % n

    particle_type = MPI_Type_create(PackParticle)
    count = mzeros(Int32, 1)
    count[1] = r + 2
    numbers = mzeros(r + 2)
    for k in 1:r + 2
        numbers[k] = 100r + k
    end
    particle = mzeros(PackParticle, 1)
    particle[1] = PackParticle(r + 0.5, r + 10, r)
    bytes = mzeros(UInt8, 2)
    bytes[1], bytes[2] = 65 + r, 66 + r

    # at most as many bytes as these take (the message is as long as what is packed)
    room = MPI_Pack_size(1, Int32, comm) + MPI_Pack_size(r + 2, Float64, comm) + MPI_Pack_size(1, PackParticle, comm) + MPI_Pack_size(2, UInt8, comm)
    packed = mzeros(UInt8, room)
    position = MPI_Pack(count, packed, 0, comm)
    position = MPI_Pack(numbers, packed, position, comm)
    position = MPI_Pack(MPI_Typed(particle, particle_type, 1), packed, position, comm)
    position = MPI_Pack(bytes, packed, position, comm)
    out[1] = position

    request = MPI_Isend(MPI_Typed(packed, MPI_PACKED, position), right, 81, comm)

    # the size of what comes is not known: probe for it
    status = MPI_Probe(left, 81, comm)
    received_bytes = MPI_Get_count(status, MPI_PACKED)
    incoming = mzeros(UInt8, received_bytes)
    MPI_Recv(MPI_Typed(incoming, MPI_PACKED, received_bytes), left, 81, comm)
    MPI_Wait(request)
    out[2] = received_bytes

    n_in = mzeros(Int32, 1)
    position = MPI_Unpack(incoming, 0, n_in, comm)
    numbers_in = mzeros(Int(n_in[1]))
    position = MPI_Unpack(incoming, position, numbers_in, comm)
    particle_in = mzeros(PackParticle, 1)
    position = MPI_Unpack(incoming, position, MPI_Typed(particle_in, particle_type, 1), comm)
    bytes_in = mzeros(UInt8, 2)
    position = MPI_Unpack(incoming, position, bytes_in, comm)
    out[3] = n_in[1]
    out[4] = sum(numbers_in)
    out[5] = particle_in[1].x
    out[6] = particle_in[1].id
    out[7] = particle_in[1].flag
    out[8] = bytes_in[1]
    out[9] = bytes_in[2]
    out[10] = position == received_bytes

    MPI_Type_free(particle_type)
    name = c"pack.0.b"
    name[6] += r % UInt8
    fwrite(name, out)
    free(out), free(count), free(numbers), free(particle), free(bytes), free(packed), free(incoming), free(n_in), free(numbers_in)
    free(particle_in), free(bytes_in)
    MPI_Finalize()
    return 0
end
