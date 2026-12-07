module StaticMPI

    using StaticTools
    using MPICH_jll
    using Libdl

    const Buffer{T} = Union{AbstractArray{T}, Ref{T}}

    # Call `f` with a pointer to `x`, for a function of the library that reads (and may change) what the pointer
    # points to. It is in memory that is allocated for it: a pointer to a `Ref` that nothing reads after the call
    # is not reliable (the compiler can drop the stores to it, and the library reads what is there)
    @inline function with_pointer(f::F, x::T) where {F,T}
        p = Ptr{T}(malloc(sizeof(T)))
        unsafe_store!(p, x)
        result = f(p)
        free(p)
        return result
    end
    # For use from Julia (rather than from a compiled executable), make the
    # symbols of MPICH's libmpi globally visible if no libmpi is loaded yet
    function __init__()
        handle = Ptr{Nothing}(StaticTools.RTLD_DEFAULT)
        if ccall(:dlsym, Ptr{Cvoid}, (Ptr{Nothing}, Cstring), handle, "MPI_Init") == C_NULL
            if MPICH_jll.is_available()
                Libdl.dlopen(MPICH_jll.libmpi_path, RTLD_GLOBAL) == C_NULL &&
                    @warn "Could not load MPICH_jll libmpi"
            end
        end
    end

    include("mpich.jl")
    export Mpich
    using .Mpich

    # The datatype of what is in a buffer: that of its element type (`mpitype`), or the derived one that it was given
    # (see `MPI_Typed`)
    @inline datatype(::Buffer{T}) where T = Mpich.mpitype(T)

    # The element types that the reductions (`MPI_Reduce`, `MPI_Allreduce`, `MPI_Scan`, `MPI_Accumulate`, ...) are for: the
    # numbers that MPI's operations are defined for. `Float16` is not one: it is moved as 16 bits, and a reduction of it
    # gives wrong values with the MPICH of some systems (x86_64 macOS), so it is an error and not a wrong answer
    const Reducible = Union{Bool,Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64,Float32,Float64,ComplexF32,ComplexF64}

    """
    ```julia
    MPI_Typed(buffer::AbstractArray, datatype::MPI_Datatype, count::Int = length(buffer))
    ```
    The `buffer` as `count` elements of the datatype `datatype` (see `MPI_Type_create` and `MPI_Type_vector`), for
    the functions that send and receive: they use `mpitype` of the type of the elements of a buffer, which an array of
    structs does not have.
    """
    struct Typed{T,A<:AbstractArray{T},D} <: AbstractVector{T}
        parent::A
        datatype::D
        count::Int
    end
    @inline MPI_Typed(parent::AbstractArray, datatype::Mpich.MPI_Datatype, count::Integer = length(parent)) =
        Typed(parent, datatype, Int(count))
    @inline Base.size(b::Typed) = (b.count,)
    @inline Base.length(b::Typed) = b.count
    @inline Base.getindex(b::Typed, i::Int) = b.parent[i]
    @inline StaticTools.:⅋(b::Typed) = ⅋(b.parent)
    @inline datatype(b::Typed) = b.datatype
    export MPI_Typed

    # The buffers that the reductions take: those of the numbers that MPI's operations are defined for, and those that were
    # given a datatype of their own (`MPI_Typed`), for the operations that are made for them (`MPI_Op_create`)
    const Reducing = Union{Typed, AbstractArray{<:Reducible}, Ref{<:Reducible}}
    # Defined instances of MPI types
    export MPI_COMM_WORLD, MPI_COMM_SELF, MPI_COMM_NULL, MPI_REQUEST_NULL,
    MPI_STATUS_NULL, MPI_MESSAGE_NULL, MPI_MESSAGE_NO_PROC, MPI_PACKED, MPI_BSEND_OVERHEAD, MPI_FILE_NULL, MPI_DATATYPE_NULL,
    MPI_INFO_NULL, MPI_OP_NULL, MPI_MAX, MPI_MIN, MPI_SUM, MPI_PROD, MPI_LAND,
    MPI_BAND, MPI_LOR, MPI_BOR, MPI_LXOR, MPI_BXOR, MPI_MINLOC, MPI_MAXLOC,
    MPI_REPLACE, MPI_NO_OP
    # Status codes and flags
    export MPI_THREAD_SINGLE, MPI_THREAD_FUNNELED, MPI_THREAD_SERIALIZED,
    MPI_THREAD_MULTIPLE, MPI_IDENT, MPI_CONGRUENT, MPI_SIMILAR, MPI_UNEQUAL,
    MPI_MODE_RDONLY, MPI_MODE_RDWR, MPI_MODE_WRONLY, MPI_MODE_CREATE, MPI_MODE_EXCL,
    MPI_MODE_DELETE_ON_CLOSE, MPI_MODE_UNIQUE_OPEN, MPI_MODE_APPEND,
    MPI_MODE_SEQUENTIAL, MPI_SEEK_SET, MPI_SEEK_CUR, MPI_SEEK_END, MPI_SUCCESS,
    MPI_UNDEFINED, MPI_PROC_NULL, MPI_ANY_SOURCE, MPI_ROOT, MPI_ANY_TAG


    """
    ```julia
    MPI_Init(argc::Int, argv::Ptr{Ptr{UInt8}})
    MPI_Init()
    ```
    Initialize the execution environment of the calling MPI task for single-
    threaded execution. The optional arguments `argc` and `argv` are the
    traditional argument count and argument value pointer variables passed to a
    compiled executable by the operating system; they are accepted so that the
    call looks as in C, but `MPI_Init(NULL, NULL)` is what is called, which the
    standard allows.

    Returns `MPI_SUCCESS` on success
    """
    @inline MPI_Init() = Mpich.MPI_Init(Ptr{Int32}(C_NULL), Ptr{Ptr{Ptr{UInt8}}}(C_NULL))
    # (`argc` and `argv` are not passed on: the standard allows `MPI_Init(NULL, NULL)`, and a pointer to a `Ref` that is
    # only read by the call is not reliable: the compiler can drop the stores to it, and the library reads what is there)
    @inline MPI_Init(argc::Int, argv::Ptr{Ptr{UInt8}}) = MPI_Init()
    export MPI_Init

    """
    ```julia
    MPI_Finalize()
    ```
    Conclude the execution of the calling MPI task.
    """
    @inline MPI_Finalize() = Mpich.MPI_Finalize()
    export MPI_Finalize

    """
    ```julia
    MPI_Comm_size(comm)
    ```
    Obtain the number of tasks in the specified MPI communicator `comm`.
    """
    @inline function MPI_Comm_size(comm::Mpich.MPI_Comm) #MPICH
        comm_size = Base.RefValue(zero(Int32))
        Mpich.MPI_Comm_size(comm, ⅋(comm_size))
        comm_size[] % Int
    end
    export MPI_Comm_size

    """
    ```julia
    MPI_Comm_rank(comm)
    ```
    Obtain the rank of the calling MPI task within the specified MPI
    communicator `comm`
    """
    @inline function MPI_Comm_rank(comm::Mpich.MPI_Comm) #MPICH
        comm_rank = Base.RefValue(zero(Int32))
        Mpich.MPI_Comm_rank(comm, ⅋(comm_rank))
        comm_rank[] % Int
    end
    export MPI_Comm_rank

    """
    ```julia
    MPI_Recv(buffer::Buffer{T}, source::Int, tag::Int, comm::MPI_Comm, status::Buffer{MPI_Status})
    status = MPI_Recv(buffer::Buffer{T}, source::Int, tag::Int, comm::MPI_Comm)
    ```
    Receive `length(buffer)` elements of type `T` from rank `source` sent with tag
    `tag` over MPI communicator `comm`. Recived data is stored in `buffer`, with
    `MPI_Status` stored in `status`.

    Does not return until the message has been received (blocking receive).

    See also: `MPI_Irecv` for non-blocking equivalent
    """
    @inline function MPI_Recv(buffer, source, tag, comm::Mpich.MPI_Comm)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_Recv(buffer, source, tag, comm, status)
        status[]
    end
    @inline function MPI_Recv(buffer::Buffer{T}, source, tag, comm::Mpich.MPI_Comm, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_Recv_c(bufptr, length(buffer), datatype(buffer), source%Int32, tag%Int32, comm, ⅋(status))
    end
    export MPI_Recv

    """
    ```julia
    MPI_Irecv(buffer::Buffer{T}, source::Int, tag::Int, comm::MPI_Comm, request::Buffer{MPI_Request})
    request = MPI_Irecv(buffer::Buffer{T}, source::Int, tag::Int, comm::MPI_Comm)
    ```
    Receive `length(buffer)` elements of type `T` from rank `source` sent with tag
    `tag` over MPI communicator `comm`. Recived data is stored in `buffer`, with
    `MPI_Request` stored in `request`.

    Returns immediately, even though `buffer` will not be updated until the message
    has been received (non-blocking receive). The status of the incoming message
    can later be checked using the resulting `MPI_Request` object.

    Returns MPI_SUCCESS on success.

    See also: `MPI_Recv` for blocking equivalent, `MPI_Wait`*
    """
    @inline function MPI_Irecv(buffer, source, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Irecv(buffer, source, tag, comm, request)
        request[]
    end
    @inline function MPI_Irecv(buffer::Buffer{T}, source, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_Irecv_c(bufptr, length(buffer), datatype(buffer), source%Int32, tag%Int32, comm, ⅋(request))
    end
    export MPI_Irecv

    """
    ```julia
    MPI_Send(buffer::Buffer{T}, dest::Int, tag::Int, comm::MPI_Comm)
    ```
    Send `length(buffer)` elements of type `T` to rank `source` with tag `tag`
    over MPI communicator `comm`.

    Does not return until `buffer` can safely be reused, which may not be until
    the message has been received (blocking send).

    Returns MPI_SUCCESS on success.

    See also: `MPI_Isend` for non-blocking equivalent
    """
    @inline function MPI_Send(buffer::Buffer{T}, dest, tag, comm::Mpich.MPI_Comm) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_Send_c(bufptr, length(buffer), datatype(buffer), dest%Int32, tag%Int32, comm)
    end
    export MPI_Send

    """
    ```julia
    MPI_Isend(buffer::Buffer{T}, dest::Int, tag::Int, comm::MPI_Comm, request::Buffer{MPI_Request})
    request = MPI_Isend(buffer::Buffer{T}, dest::Int, tag::Int, comm::MPI_Comm)
    ```
    Send `length(buffer)` elements of type `T` to rank `source` with tag `tag`
    over MPI communicator `comm`, with resulting `MPI_Request` stored in
    `request`.

    Returns immediately, regardless of whether the message has been received
    (non-blocking send). The status of the sent message can later be checked
    using the resulting `MPI_Request` object.

    Returns MPI_SUCCESS on success.

    See also: `MPI_Send` for blocking equivalent, `MPI_Wait`*
    """
    @inline function MPI_Isend(buffer, dest, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Isend(buffer, dest, tag, comm, request)
        request[]
    end
    @inline function MPI_Isend(buffer::Buffer{T}, dest, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_Isend_c(bufptr, length(buffer), datatype(buffer), dest%Int32, tag%Int32, comm, ⅋(request))
    end
    export MPI_Isend

    """
    ```julia
    MPI_Barrier(comm::Mpich.MPI_Comm)
    ```
    Wait (i.e., do not return) until all ranks of the communicator `comm` have
    called `MPI_Barrier`.

    Returns MPI_SUCCESS on success.

    See also: `MPI_Wait`, `MPI_Waitall`, `MPI_Waitany`.
    """
    @inline MPI_Barrier(comm::Mpich.MPI_Comm) = Mpich.MPI_Barrier(comm)
    export MPI_Barrier

    """
    ```julia
    MPI_Wait(request::MPI_Request, status::Buffer{MPI_Status})
    status = MPI_Wait(request::MPI_Request)
    ```
    Wait (i.e., do not return) until the operation corresponding to the
    `MPI_request` object `request` has been completed. The resulting `MPI_Status`
    objects will be stored in the buffer `status`

    Returns MPI_SUCCESS on success.

    See also: `MPI_Isend`, `MPI_Irecv`, C.f. `MPI_Waitany`, `MPI_Waitall`
    """
    @inline MPI_Wait(request, status::Buffer{Mpich.MPI_Status}) = Mpich.MPI_Wait(⅋(request), ⅋(status))
    @inline function MPI_Wait(request::Mpich.MPI_Request)
        status = Base.RefValue(MPI_STATUS_NULL)
        with_pointer(request) do p
            Mpich.MPI_Wait(p, ⅋(status))
        end
        status[]
    end
    export MPI_Wait

    """
    ```julia
    MPI_Waitany(array_of_requests::Buffer{MPI_Request}, status::Buffer{MPI_Status})
    status = MPI_Waitany(array_of_requests::Buffer{MPI_Request})
    ```
    Wait (i.e., do not return) until the at least one of the operations
    corresponding to the `MPI_request` objects in `array_of_requests``
    has been completed. The resulting `MPI_Status` object for the first operation
    to complete will be stored in `status`.

    Returns the index of the request corresponding to the first operation to complete.

    See also: `MPI_Isend`, `MPI_Irecv`, C.f. `MPI_Wait`, `MPI_Waitall`
    """
    @inline function MPI_Waitany(requests)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_Waitany(requests, status)
        status[]
    end
    @inline function MPI_Waitany(requests, status)
        index = Base.RefValue(zero(Int32))
        Mpich.MPI_Waitany(length(requests)%Int32, ⅋(requests), ⅋(index), ⅋(status))
        index[] % Int
    end
    export MPI_Waitany


    """
    ```julia
    MPI_Waitall(array_of_requests::Buffer{MPI_Request}, [array_of_statuses::Buffer{MPI_Status}])
    ```
    Wait (i.e., do not return) until the all of the operation scorresponding
    to the `MPI_request` objects in `array_of_requests` have been completed.
    The resulting `MPI_Status` objects will be stored in the corresponding
    positions of `array_of_statuses`.

    Returns MPI_SUCCESS on success.

    See also: `MPI_Isend`, `MPI_Irecv`, C.f. `MPI_Wait`, `MPI_Waitany`
    """
    @inline function MPI_Waitall(requests)
        mfill(MPI_STATUS_NULL, length(requests)) do statuses
            rc = MPI_Waitall(requests, statuses)
        end
    end
    @inline MPI_Waitall(requests, statuses) = Mpich.MPI_Waitall(length(requests)%Int32, ⅋(requests), ⅋(statuses))
    export MPI_Waitall


    @inline function MPI_Bcast(buffer::Buffer{T}, root::Int, comm::Mpich.MPI_Comm) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_Bcast_c(bufptr, length(buffer), datatype(buffer), root%Int32, comm)
    end
    export MPI_Bcast

    """
    ```julia
    MPI_Scatter(sendbuf::Buffer, recvbuf::Buffer, root::Int, comm::MPI_Comm)
    ```
    Send consecutive pieces of `sendbuf` (on the rank `root`) of `length(recvbuf)` elements each to the ranks
    of `comm` in order, each of which receives its piece in `recvbuf`. On the root, `sendbuf` has to have
    `length(recvbuf)` elements for each rank; on the others it is not used.

    See also: `MPI_Gather`, `MPI_Iscatter`.
    """
    @inline function MPI_Scatter(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, root::Int, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        sendbufptr = Ptr{Nothing}(⅋(sendbuf))
        recvbufptr = Ptr{Nothing}(⅋(recvbuf))
        Mpich.MPI_Scatter_c(sendbufptr, length(recvbuf), datatype(sendbuf),
                          recvbufptr, length(recvbuf), datatype(recvbuf), root%Int32, comm)
    end
    export MPI_Scatter


    @inline function MPI_Iscatter(sendbuf, recvbuf, root, comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Iscatter(sendbuf, recvbuf, root, comm, request)
        request[]
    end
    @inline function MPI_Iscatter(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, root::Int, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where {Tₛ, Tᵣ}
        sendbufptr = Ptr{Nothing}(⅋(sendbuf))
        recvbufptr = Ptr{Nothing}(⅋(recvbuf))
        Mpich.MPI_Iscatter_c(sendbufptr, length(recvbuf), datatype(sendbuf),
                          recvbufptr, length(recvbuf), datatype(recvbuf), root%Int32, comm, ⅋(request))
    end
    export MPI_Iscatter

    """
    ```julia
    MPI_Gather(sendbuf::Buffer, recvbuf::Buffer, root::Int, comm::MPI_Comm)
    ```
    Collect `sendbuf` of each rank of `comm` into `recvbuf` on the rank `root`, in the order of the ranks:
    `recvbuf` has to have `length(sendbuf)` elements for each rank there, and is not used on the others.

    See also: `MPI_Scatter`, `MPI_Allgather`.
    """
    @inline function MPI_Gather(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, root::Int, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        sendbufptr = Ptr{Nothing}(⅋(sendbuf))
        recvbufptr = Ptr{Nothing}(⅋(recvbuf))
        Mpich.MPI_Gather_c(sendbufptr, length(sendbuf), datatype(sendbuf),
                         recvbufptr, length(sendbuf), datatype(recvbuf), root%Int32, comm)
    end
    export MPI_Gather


    """
    ```julia
    MPI_Allgather(sendbuf::Buffer, recvbuf::Buffer, comm::MPI_Comm)
    ```
    Like `MPI_Gather`, with the result in `recvbuf` on every rank of `comm`.
    """
    @inline function MPI_Allgather(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        sendbufptr = Ptr{Nothing}(⅋(sendbuf))
        recvbufptr = Ptr{Nothing}(⅋(recvbuf))
        Mpich.MPI_Allgather_c(sendbufptr, length(sendbuf), datatype(sendbuf),
                              recvbufptr, length(sendbuf), datatype(recvbuf), comm)
    end
    export MPI_Allgather

    """
    ```julia
    MPI_Reduce(sendbuf::Reducing, recvbuf::Reducing, op::MPI_Op, root::Int, comm::MPI_Comm)
    ```
    Combine the elements of `sendbuf` of the ranks of `comm`, one by one, with the operation `op`
    (`MPI_SUM`, `MPI_MAX`, ...), and put the result in `recvbuf` on the rank `root`.

    See also: `MPI_Allreduce`.
    """
    @inline function MPI_Reduce(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, root::Int, comm::Mpich.MPI_Comm)
        Mpich.MPI_Reduce_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op, root%Int32, comm)
    end
    export MPI_Reduce

    """
    ```julia
    MPI_Allreduce(sendbuf::Reducing, recvbuf::Reducing, op::MPI_Op, comm::MPI_Comm)
    ```
    Like `MPI_Reduce`, with the result in `recvbuf` on every rank of `comm`.
    """
    @inline function MPI_Allreduce(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm)
        Mpich.MPI_Allreduce_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op, comm)
    end
    export MPI_Allreduce


    """
    ```julia
    MPI_Wtime()
    MPI_Wtick()
    ```
    The time in seconds since some time in the past that is the same for the whole run of the calling task
    (`MPI_Wtime`), and the resolution of that clock (`MPI_Wtick`).
    """
    @inline MPI_Wtime() = Mpich.MPI_Wtime()
    @inline MPI_Wtick() = Mpich.MPI_Wtick()
    export MPI_Wtime, MPI_Wtick

    """
    ```julia
    MPI_Abort(comm::MPI_Comm, errorcode::Int)
    ```
    Stop the tasks of the communicator `comm` (all of them, if it is `MPI_COMM_WORLD`), with the exit status
    `errorcode`.
    """
    @inline MPI_Abort(comm::Mpich.MPI_Comm, errorcode::Integer) = Mpich.MPI_Abort(comm, errorcode % Int32)
    export MPI_Abort

    """
    ```julia
    MPI_Status_source(status::MPI_Status)
    MPI_Status_tag(status::MPI_Status)
    MPI_Status_error(status::MPI_Status)
    MPI_Get_count(status::MPI_Status, T::Type)
    ```
    The rank of the sender, the tag, and the error code of a message that was received, as the `status` of
    the receive says (`MPI_Recv`, `MPI_Wait`, `MPI_Sendrecv`, ...), and how many elements of type `T` it has.
    """
    @inline MPI_Status_source(status::Mpich.MPI_Status) = Int(status.MPI_SOURCE % Int32)
    @inline MPI_Status_tag(status::Mpich.MPI_Status) = Int(status.MPI_TAG % Int32)
    @inline MPI_Status_error(status::Mpich.MPI_Status) = Int(status.MPI_ERROR % Int32)
    @inline function MPI_Get_count(status::Mpich.MPI_Status, ::Type{T}) where T
        count = Base.RefValue(zero(Int64))
        with_pointer(status) do p
            Mpich.MPI_Get_count_c(p, Mpich.mpitype(T), ⅋(count))
        end
        count[]
    end
    export MPI_Status_source, MPI_Status_tag, MPI_Status_error, MPI_Get_count

    """
    ```julia
    MPI_Sendrecv(sendbuf::Buffer, dest::Int, sendtag::Int, recvbuf::Buffer, source::Int, recvtag::Int, comm::MPI_Comm, status::Buffer{MPI_Status})
    status = MPI_Sendrecv(sendbuf, dest, sendtag, recvbuf, source, recvtag, comm)
    ```
    Send `sendbuf` to the rank `dest` and receive into `recvbuf` from the rank `source` in one call, which
    does not deadlock when the ranks send to each other (as in a ring).
    """
    @inline function MPI_Sendrecv(sendbuf, dest, sendtag, recvbuf, source, recvtag, comm::Mpich.MPI_Comm)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_Sendrecv(sendbuf, dest, sendtag, recvbuf, source, recvtag, comm, status)
        status[]
    end
    @inline function MPI_Sendrecv(sendbuf::Buffer{Tₛ}, dest, sendtag, recvbuf::Buffer{Tᵣ}, source, recvtag, comm::Mpich.MPI_Comm,
                                  status::Buffer{Mpich.MPI_Status}) where {Tₛ, Tᵣ}
        Mpich.MPI_Sendrecv_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf), dest % Int32, sendtag % Int32,
                             Ptr{Nothing}(⅋(recvbuf)), length(recvbuf), datatype(recvbuf), source % Int32, recvtag % Int32,
                             comm, ⅋(status))
    end
    export MPI_Sendrecv

    """
    ```julia
    newcomm = MPI_Comm_split(comm::MPI_Comm, color::Int, key::Int)
    newcomm = MPI_Comm_dup(comm::MPI_Comm)
    MPI_Comm_free(comm::MPI_Comm)
    ```
    Make a communicator of the ranks of `comm` that have the same `color` (and `MPI_COMM_NULL` for those that
    have `MPI_UNDEFINED`), ordered by `key`; make a copy of `comm`; free a communicator that was made (the
    argument is not changed: the communicator is not to be used afterwards).
    """
    @inline function MPI_Comm_split(comm::Mpich.MPI_Comm, color::Integer, key::Integer)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Comm_split(comm, color % Int32, key % Int32, ⅋(newcomm))
        newcomm[]
    end
    @inline function MPI_Comm_dup(comm::Mpich.MPI_Comm)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Comm_dup(comm, ⅋(newcomm))
        newcomm[]
    end
    @inline MPI_Comm_free(comm::Mpich.MPI_Comm) = with_pointer(Mpich.MPI_Comm_free, comm)
    export MPI_Comm_split, MPI_Comm_dup, MPI_Comm_free


    # Probing for messages, and testing requests that are not finished
    """
    ```julia
    status = MPI_Probe(source::Int, tag::Int, comm::MPI_Comm)
    MPI_Probe(source, tag, comm, status::Buffer{MPI_Status})
    flag, status = MPI_Iprobe(source::Int, tag::Int, comm::MPI_Comm)
    ```
    Wait until a message from the rank `source` (or `MPI_ANY_SOURCE`) with the tag `tag` (or `MPI_ANY_TAG`) can be
    received, without receiving it, and return its `status` (see `MPI_Status_source`, `MPI_Status_tag`,
    `MPI_Get_count`): to know how big a buffer is needed. `MPI_Iprobe` does not wait: `flag` is whether there is a
    message.
    """
    @inline function MPI_Probe(source, tag, comm::Mpich.MPI_Comm)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_Probe(source, tag, comm, status)
        status[]
    end
    @inline MPI_Probe(source, tag, comm::Mpich.MPI_Comm, status::Buffer{Mpich.MPI_Status}) =
        Mpich.MPI_Probe(source % Int32, tag % Int32, comm, ⅋(status))
    @inline function MPI_Iprobe(source, tag, comm::Mpich.MPI_Comm)
        flag = Base.RefValue(zero(Int32))
        status = Base.RefValue(MPI_STATUS_NULL)
        Mpich.MPI_Iprobe(source % Int32, tag % Int32, comm, ⅋(flag), ⅋(status))
        (flag[] != 0, status[])
    end
    export MPI_Probe, MPI_Iprobe

    """
    ```julia
    message, status = MPI_Mprobe(source::Int, tag::Int, comm::MPI_Comm)
    flag, message, status = MPI_Improbe(source::Int, tag::Int, comm::MPI_Comm)
    status = MPI_Mrecv(buffer::Buffer, message::MPI_Message)
    request = MPI_Imrecv(buffer::Buffer, message::MPI_Message)
    ```
    A matched probe: like `MPI_Probe` and `MPI_Iprobe`, which say that there is a message, but `message` is that message
    itself: it is taken out of the ones that can be received, and `MPI_Mrecv` (or `MPI_Imrecv`, which is finished with
    `MPI_Wait`) receives exactly it, into a `buffer` that can be made as big as `MPI_Get_count(status, T)` says, even if
    another message that matches came since (and in tasks that probe at the same time, as `MPI_Probe` and `MPI_Recv` can
    get different messages). Probing for `MPI_PROC_NULL` gives `MPI_MESSAGE_NO_PROC`, which `MPI_Mrecv` receives as
    nothing. `MPI_Improbe` does not wait: `flag` is whether there is a message.
    """
    @inline function MPI_Mprobe(source, tag, comm::Mpich.MPI_Comm)
        message = Base.RefValue(MPI_MESSAGE_NULL)
        status = Base.RefValue(MPI_STATUS_NULL)
        Mpich.MPI_Mprobe(source % Int32, tag % Int32, comm, ⅋(message), ⅋(status))
        (message[], status[])
    end
    @inline function MPI_Improbe(source, tag, comm::Mpich.MPI_Comm)
        flag = Base.RefValue(zero(Int32))
        message = Base.RefValue(MPI_MESSAGE_NULL)
        status = Base.RefValue(MPI_STATUS_NULL)
        Mpich.MPI_Improbe(source % Int32, tag % Int32, comm, ⅋(flag), ⅋(message), ⅋(status))
        (flag[] != 0, message[], status[])
    end
    @inline function MPI_Mrecv(buffer::Buffer, message::Mpich.MPI_Message)
        status = Base.RefValue(MPI_STATUS_NULL)
        with_pointer(message) do p
            Mpich.MPI_Mrecv_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), p, ⅋(status))
        end
        status[]
    end
    @inline function MPI_Imrecv(buffer::Buffer, message::Mpich.MPI_Message)
        request = Base.RefValue(MPI_REQUEST_NULL)
        with_pointer(message) do p
            Mpich.MPI_Imrecv_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), p, ⅋(request))
        end
        request[]
    end
    export MPI_Mprobe, MPI_Improbe, MPI_Mrecv, MPI_Imrecv

    # Buffered sends, and packing into a buffer of bytes
    """
    ```julia
    MPI_Buffer_attach(buffer::Buffer)
    size = MPI_Buffer_detach()
    MPI_Bsend(buffer, dest, tag, comm)
    request = MPI_Ibsend(buffer, dest, tag, comm)
    request = MPI_Bsend_init(buffer, dest, tag, comm)
    ```
    `MPI_Bsend` is the send that always returns at once: the message is copied to a buffer that the program gave MPI, so it
    does not wait for the receive and `buffer` can be used again (and nothing blocks when the receives are made later).
    That buffer is `MPI_Buffer_attach`ed first (any array: it is used as its bytes, and has to stay until the
    detach), with room for each message that is not yet received: `MPI_Pack_size(count, T, comm) + MPI_BSEND_OVERHEAD` bytes
    for each. `MPI_Buffer_detach` waits for those to be sent, and returns the size in bytes of the buffer that was attached.
    `MPI_Ibsend` and `MPI_Bsend_init` (see `MPI_Start`) are the non-blocking and the persistent forms.
    """
    @inline MPI_Buffer_attach(buffer::Buffer) = Mpich.MPI_Buffer_attach_c(Ptr{Nothing}(⅋(buffer)), (length(buffer) * sizeof(eltype(buffer))) % Int64)
    @inline function MPI_Buffer_detach()
        address = Base.RefValue(C_NULL)
        size = Base.RefValue(zero(Int64))
        Mpich.MPI_Buffer_detach_c(Ptr{Nothing}(⅋(address)), ⅋(size))
        size[] % Int
    end
    @inline MPI_Bsend(buffer::Buffer, dest, tag, comm::Mpich.MPI_Comm) =
        Mpich.MPI_Bsend_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, tag % Int32, comm)
    @inline function MPI_Ibsend(buffer, dest, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ibsend(buffer, dest, tag, comm, request)
        request[]
    end
    @inline MPI_Ibsend(buffer::Buffer, dest, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Ibsend_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, tag % Int32, comm, ⅋(request))
    @inline function MPI_Bsend_init(buffer, dest, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Bsend_init(buffer, dest, tag, comm, request)
        request[]
    end
    @inline MPI_Bsend_init(buffer::Buffer, dest, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Bsend_init_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, tag % Int32, comm, ⅋(request))
    export MPI_Buffer_attach, MPI_Buffer_detach, MPI_Bsend, MPI_Ibsend, MPI_Bsend_init

    """
    ```julia
    bytes = MPI_Pack_size(count::Int, T::Type, comm::MPI_Comm)
    position = MPI_Pack(inbuf::Buffer, outbuf::Buffer{UInt8}, position::Int, comm::MPI_Comm)
    position = MPI_Unpack(inbuf::Buffer{UInt8}, position::Int, outbuf::Buffer, comm::MPI_Comm)
    ```
    Several things of different types in one message: `MPI_Pack` puts the elements of `inbuf` (with its datatype, a
    `MPI_Typed` one included) into `outbuf` from the byte `position` (counted from 0) and returns the position after them;
    `MPI_Pack_size` is how many bytes `count` elements of `T` take at most, to make `outbuf` big enough. Send what is
    packed as `MPI_Typed(outbuf, MPI_PACKED, position)` (the count is the bytes), receive it into a buffer of bytes in the same
    way (`MPI_Get_count(status, MPI_PACKED)` is how many came), and `MPI_Unpack` the elements in the same order, from the
    position 0, into `outbuf`, which gets as many as it has room for.
    """
    @inline function MPI_Pack_size(count, ::Type{T}, comm::Mpich.MPI_Comm) where T
        size = Base.RefValue(zero(Int64))
        element = MPI_Type_create(T)
        Mpich.MPI_Pack_size_c(count % Int64, element, comm, ⅋(size))
        free_derived(T, element)
        size[] % Int
    end
    @inline function MPI_Pack(inbuf::Buffer, outbuf::Buffer{UInt8}, position::Integer, comm::Mpich.MPI_Comm)
        pos = Base.RefValue(position % Int64)
        Mpich.MPI_Pack_c(Ptr{Nothing}(⅋(inbuf)), length(inbuf), datatype(inbuf), Ptr{Nothing}(⅋(outbuf)), length(outbuf), ⅋(pos), comm)
        pos[] % Int
    end
    @inline function MPI_Unpack(inbuf::Buffer{UInt8}, position::Integer, outbuf::Buffer, comm::Mpich.MPI_Comm)
        pos = Base.RefValue(position % Int64)
        Mpich.MPI_Unpack_c(Ptr{Nothing}(⅋(inbuf)), length(inbuf), ⅋(pos), Ptr{Nothing}(⅋(outbuf)), length(outbuf), datatype(outbuf), comm)
        pos[] % Int
    end
    export MPI_Pack_size, MPI_Pack, MPI_Unpack

    """
    ```julia
    flag, status = MPI_Test(request::MPI_Request)
    flag = MPI_Test(request::Buffer{MPI_Request}, status::Buffer{MPI_Status})
    flag = MPI_Testall(requests::Buffer{MPI_Request})
    flag = MPI_Testall(requests::Buffer{MPI_Request}, statuses::Buffer{MPI_Status})
    cancelled = MPI_Test_cancelled(status::MPI_Status)
    MPI_Cancel(request::MPI_Request)
    ```
    Whether the operation of a request (or of all the `requests`) is finished, without waiting for it (`flag`;
    when it is, the request is done with, as it is by `MPI_Wait`). `MPI_Cancel` asks for an operation that is not
    finished to be cancelled, and `MPI_Test_cancelled` says whether it was.

    See also: `MPI_Wait`, `MPI_Waitall`.
    """
    @inline function MPI_Test(request::Mpich.MPI_Request)
        flag = Base.RefValue(zero(Int32))
        status = Base.RefValue(MPI_STATUS_NULL)
        with_pointer(request) do p
            Mpich.MPI_Test(p, ⅋(flag), ⅋(status))
        end
        (flag[] != 0, status[])
    end
    @inline function MPI_Test(request::Buffer{Mpich.MPI_Request}, status::Buffer{Mpich.MPI_Status})
        flag = Base.RefValue(zero(Int32))
        Mpich.MPI_Test(⅋(request), ⅋(flag), ⅋(status))
        flag[] != 0
    end
    @inline function MPI_Testall(requests::Buffer{Mpich.MPI_Request}, statuses::Buffer{Mpich.MPI_Status})
        flag = Base.RefValue(zero(Int32))
        Mpich.MPI_Testall(length(requests) % Int32, ⅋(requests), ⅋(flag), ⅋(statuses))
        flag[] != 0
    end
    @inline MPI_Testall(requests::Buffer{Mpich.MPI_Request}) =
        mfill(MPI_STATUS_NULL, length(requests)) do statuses
            MPI_Testall(requests, statuses)
        end
    @inline function MPI_Test_cancelled(status::Mpich.MPI_Status)
        flag = Base.RefValue(zero(Int32))
        with_pointer(status) do p
            Mpich.MPI_Test_cancelled(p, ⅋(flag))
        end
        flag[] != 0
    end
    @inline MPI_Cancel(request::Mpich.MPI_Request) = with_pointer(Mpich.MPI_Cancel, request)
    export MPI_Test, MPI_Testall, MPI_Test_cancelled, MPI_Cancel

    """
    ```julia
    MPI_Gatherv(sendbuf::Buffer, recvbuf::Buffer, recvcounts::Buffer{Int}, displs::Buffer{Int}, root::Int, comm::MPI_Comm)
    MPI_Scatterv(sendbuf::Buffer, sendcounts::Buffer{Int}, displs::Buffer{Int}, recvbuf::Buffer, root::Int, comm::MPI_Comm)
    ```
    Like `MPI_Gather` and `MPI_Scatter`, with a different number of elements for each rank: `recvcounts[i]`
    elements from the rank `i - 1` are put in `recvbuf` starting at the element `displs[i]` (counted from 0), and
    `sendcounts[i]` elements of `sendbuf` starting at `displs[i]` are sent to it. The counts and displacements are
    only used on the root. Each rank has `length(sendbuf)` (`MPI_Gatherv`) or `length(recvbuf)` (`MPI_Scatterv`)
    elements to send or to receive.
    """
    @inline function MPI_Gatherv(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, recvcounts::Buffer{Int64}, displs::Buffer{Int64},
                                 root::Int, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        Mpich.MPI_Gatherv_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                            Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(displs), datatype(recvbuf), root % Int32, comm)
    end
    @inline function MPI_Scatterv(sendbuf::Buffer{Tₛ}, sendcounts::Buffer{Int64}, displs::Buffer{Int64}, recvbuf::Buffer{Tᵣ},
                                  root::Int, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        Mpich.MPI_Scatterv_c(Ptr{Nothing}(⅋(sendbuf)), ⅋(sendcounts), ⅋(displs), datatype(sendbuf),
                             Ptr{Nothing}(⅋(recvbuf)), length(recvbuf), datatype(recvbuf), root % Int32, comm)
    end
    export MPI_Gatherv, MPI_Scatterv

    """
    ```julia
    MPI_Alltoall(sendbuf::Buffer, recvbuf::Buffer, comm::MPI_Comm)
    MPI_Scan(sendbuf::Reducing, recvbuf::Reducing, op::MPI_Op, comm::MPI_Comm)
    MPI_Exscan(sendbuf::Reducing, recvbuf::Reducing, op::MPI_Op, comm::MPI_Comm)
    ```
    `MPI_Alltoall`: every rank sends the piece number `i` (of `length(sendbuf) ÷ comm_size` elements) of `sendbuf` to
    the rank `i - 1`, and receives into the pieces of `recvbuf` in the order of the ranks. `MPI_Scan`: the reduction
    (`MPI_SUM`, ...) of `sendbuf` of the ranks `0` to the calling one, one element at a time; `MPI_Exscan`: of
    those before it (nothing is put in `recvbuf` of the rank 0).
    """
    @inline function MPI_Alltoall(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        n = MPI_Comm_size(comm)
        Mpich.MPI_Alltoall_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf) ÷ n, datatype(sendbuf),
                             Ptr{Nothing}(⅋(recvbuf)), length(recvbuf) ÷ n, datatype(recvbuf), comm)
    end
    @inline function MPI_Scan(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm)
        Mpich.MPI_Scan_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op, comm)
    end
    @inline function MPI_Exscan(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm)
        Mpich.MPI_Exscan_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op, comm)
    end
    export MPI_Alltoall, MPI_Scan, MPI_Exscan

    """
    ```julia
    request = MPI_Ibcast(buffer::Buffer, root::Int, comm::MPI_Comm)
    request = MPI_Igather(sendbuf::Buffer, recvbuf::Buffer, root::Int, comm::MPI_Comm)
    request = MPI_Ireduce(sendbuf::Reducing, recvbuf::Reducing, op::MPI_Op, root::Int, comm::MPI_Comm)
    request = MPI_Iallreduce(sendbuf::Reducing, recvbuf::Reducing, op::MPI_Op, comm::MPI_Comm)
    ```
    The non-blocking versions of `MPI_Bcast`, `MPI_Gather`, `MPI_Reduce` and `MPI_Allreduce`: they return a
    request at once, and the buffers are not to be used until it is finished (`MPI_Wait`, `MPI_Test`). Each also
    takes the request to fill in as a last argument (a `Buffer{MPI_Request}`).
    """
    @inline function MPI_Ibcast(buffer, root, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ibcast(buffer, root, comm, request)
        request[]
    end
    @inline function MPI_Ibcast(buffer::Buffer{T}, root::Int, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where T
        Mpich.MPI_Ibcast_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), root % Int32, comm, ⅋(request))
    end
    @inline function MPI_Igather(sendbuf, recvbuf, root, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Igather(sendbuf, recvbuf, root, comm, request)
        request[]
    end
    @inline function MPI_Igather(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, root::Int, comm::Mpich.MPI_Comm,
                                 request::Buffer{Mpich.MPI_Request}) where {Tₛ, Tᵣ}
        Mpich.MPI_Igather_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                            Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(recvbuf), root % Int32, comm, ⅋(request))
    end
    @inline function MPI_Ireduce(sendbuf, recvbuf, op, root, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ireduce(sendbuf, recvbuf, op, root, comm, request)
        request[]
    end
    @inline function MPI_Ireduce(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, root::Int, comm::Mpich.MPI_Comm,
                                 request::Buffer{Mpich.MPI_Request})
        Mpich.MPI_Ireduce_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op,
                            root % Int32, comm, ⅋(request))
    end
    @inline function MPI_Iallreduce(sendbuf, recvbuf, op, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Iallreduce(sendbuf, recvbuf, op, comm, request)
        request[]
    end
    @inline function MPI_Iallreduce(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm,
                                    request::Buffer{Mpich.MPI_Request})
        Mpich.MPI_Iallreduce_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op,
                               comm, ⅋(request))
    end
    export MPI_Ibcast, MPI_Igather, MPI_Ireduce, MPI_Iallreduce

    """
    ```julia
    MPI_Initialized()
    MPI_Finalized()
    provided = MPI_Init_thread(argc::Int, argv::Ptr{Ptr{UInt8}}, required::Int)
    MPI_Comm_set_errhandler(comm::MPI_Comm, errhandler::MPI_Errhandler)
    ```
    Whether `MPI_Init` and `MPI_Finalize` have been called; `MPI_Init` asking for the level of thread support
    `required` (`MPI_THREAD_SINGLE`, `MPI_THREAD_FUNNELED`, `MPI_THREAD_SERIALIZED` or `MPI_THREAD_MULTIPLE`), which
    returns the level that there is; and what is done by the tasks of `comm` when an error happens: stop all of them
    (`MPI_ERRORS_ARE_FATAL`, which is the default) or return the error code (`MPI_ERRORS_RETURN`).
    """
    @inline function MPI_Initialized()
        flag = Base.RefValue(zero(Int32))
        Mpich.MPI_Initialized(⅋(flag))
        flag[] != 0
    end
    @inline function MPI_Finalized()
        flag = Base.RefValue(zero(Int32))
        Mpich.MPI_Finalized(⅋(flag))
        flag[] != 0
    end
    @inline function MPI_Init_thread(argc::Int, argv::Ptr{Ptr{UInt8}}, required::Integer)
        provided = Base.RefValue(zero(Int32))
        Mpich.MPI_Init_thread(Ptr{Int32}(C_NULL), Ptr{Ptr{Ptr{UInt8}}}(C_NULL), required % Int32, ⅋(provided))
        provided[] % Int
    end
    @inline MPI_Comm_set_errhandler(comm::Mpich.MPI_Comm, errhandler::Mpich.MPI_Errhandler) = Mpich.MPI_Comm_set_errhandler(comm, errhandler)
    export MPI_Initialized, MPI_Finalized, MPI_Init_thread, MPI_Comm_set_errhandler, MPI_ERRORS_ARE_FATAL, MPI_ERRORS_RETURN


    """
    ```julia
    MPI_Ssend(buffer::Buffer{T}, dest::Int, tag::Int, comm::MPI_Comm)
    request = MPI_Issend(buffer::Buffer{T}, dest::Int, tag::Int, comm::MPI_Comm)
    ```
    Like `MPI_Send` and `MPI_Isend`, but synchronous: the send is not finished before the receive of the message
    has started, so that it does not depend on the library's buffering (a `MPI_Ssend` that is matched by no receive
    never returns).
    """
    @inline function MPI_Ssend(buffer::Buffer{T}, dest, tag, comm::Mpich.MPI_Comm) where T
        Mpich.MPI_Ssend_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, tag % Int32, comm)
    end
    @inline function MPI_Issend(buffer, dest, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Issend(buffer, dest, tag, comm, request)
        request[]
    end
    @inline function MPI_Issend(buffer::Buffer{T}, dest, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where T
        Mpich.MPI_Issend_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, tag % Int32, comm, ⅋(request))
    end
    export MPI_Ssend, MPI_Issend

    """
    ```julia
    MPI_Sendrecv_replace(buffer::Buffer, dest::Int, sendtag::Int, source::Int, recvtag::Int, comm::MPI_Comm, status::Buffer{MPI_Status})
    status = MPI_Sendrecv_replace(buffer, dest, sendtag, source, recvtag, comm)
    ```
    Like `MPI_Sendrecv`, with the same `buffer` for what is sent and what is received (which replaces it).
    """
    @inline function MPI_Sendrecv_replace(buffer, dest, sendtag, source, recvtag, comm::Mpich.MPI_Comm)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_Sendrecv_replace(buffer, dest, sendtag, source, recvtag, comm, status)
        status[]
    end
    @inline function MPI_Sendrecv_replace(buffer::Buffer{T}, dest, sendtag, source, recvtag, comm::Mpich.MPI_Comm,
                                          status::Buffer{Mpich.MPI_Status}) where T
        Mpich.MPI_Sendrecv_replace_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, sendtag % Int32,
                                     source % Int32, recvtag % Int32, comm, ⅋(status))
    end
    export MPI_Sendrecv_replace

    """
    ```julia
    MPI_Allgatherv(sendbuf::Buffer, recvbuf::Buffer, recvcounts::Buffer{Int}, displs::Buffer{Int}, comm::MPI_Comm)
    MPI_Alltoallv(sendbuf::Buffer, sendcounts::Buffer{Int}, sdispls::Buffer{Int}, recvbuf::Buffer, recvcounts::Buffer{Int}, rdispls::Buffer{Int}, comm::MPI_Comm)
    MPI_Reduce_scatter_block(sendbuf::Reducing, recvbuf::Reducing, op::MPI_Op, comm::MPI_Comm)
    ```
    `MPI_Allgatherv`: `MPI_Gatherv` with the result on every rank. `MPI_Alltoallv`: `MPI_Alltoall` with a different
    number of elements for each rank (`sendcounts[i]` elements of `sendbuf` from `sdispls[i]` go to the rank `i - 1`,
    and `recvcounts[i]` elements from it are put in `recvbuf` from `rdispls[i]`; the displacements are counted from 0).
    `MPI_Reduce_scatter_block`: reduce `sendbuf` (of `length(recvbuf)` elements for each rank) of the ranks, and
    scatter the result: each rank gets its own piece of it.
    """
    @inline function MPI_Allgatherv(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, recvcounts::Buffer{Int64}, displs::Buffer{Int64},
                                    comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        Mpich.MPI_Allgatherv_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                               Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(displs), datatype(recvbuf), comm)
    end
    @inline function MPI_Alltoallv(sendbuf::Buffer{Tₛ}, sendcounts::Buffer{Int64}, sdispls::Buffer{Int64},
                                   recvbuf::Buffer{Tᵣ}, recvcounts::Buffer{Int64}, rdispls::Buffer{Int64}, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        Mpich.MPI_Alltoallv_c(Ptr{Nothing}(⅋(sendbuf)), ⅋(sendcounts), ⅋(sdispls), datatype(sendbuf),
                              Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(rdispls), datatype(recvbuf), comm)
    end
    @inline function MPI_Reduce_scatter_block(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm)
        Mpich.MPI_Reduce_scatter_block_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(recvbuf), datatype(sendbuf), op, comm)
    end
    export MPI_Allgatherv, MPI_Alltoallv, MPI_Reduce_scatter_block

    # One-sided communication
    """
    ```julia
    win = MPI_Win_create(base::Buffer{T}, comm::MPI_Comm)
    MPI_Win_free(win::MPI_Win)
    MPI_Win_fence(win::MPI_Win, assert::Int = 0)
    MPI_Put(origin::Buffer{T}, target_rank::Int, target_disp::Int, win::MPI_Win)
    MPI_Get(origin::Buffer{T}, target_rank::Int, target_disp::Int, win::MPI_Win)
    MPI_Accumulate(origin::Buffer{T}, target_rank::Int, target_disp::Int, op::MPI_Op, win::MPI_Win)
    ```
    Let the other ranks of `comm` read and write `base`, the memory of the calling rank, with the one-sided
    communication of MPI (`MPI_Win_create`): `MPI_Put` writes `origin` to the memory of the rank `target_rank`, from
    its element number `target_disp` (counted from 0), `MPI_Get` reads into `origin` from there, and `MPI_Accumulate`
    combines `origin` into it with `op` (`MPI_SUM`, ...). They are done by the next `MPI_Win_fence` that all
    ranks call (the fences make the epochs of the communication), and `base` has to stay as it is until the window is
    freed (`MPI_Win_free`, which all ranks call).
    """
    @inline function MPI_Win_create(base::Buffer{T}, comm::Mpich.MPI_Comm) where T
        win = Base.RefValue(MPI_WIN_NULL)
        Mpich.MPI_Win_create_c(Ptr{Nothing}(⅋(base)), Mpich.MPI_Aint(length(base) * sizeof(T)), Mpich.MPI_Aint(sizeof(T)),
                               MPI_INFO_NULL, comm, ⅋(win))
        win[]
    end
    @inline MPI_Win_free(win::Mpich.MPI_Win) = with_pointer(Mpich.MPI_Win_free, win)
    @inline MPI_Win_fence(win::Mpich.MPI_Win, assert::Integer = 0) = Mpich.MPI_Win_fence(assert % Int32, win)
    @inline function MPI_Put(origin::Buffer{T}, target_rank, target_disp, win::Mpich.MPI_Win) where T
        Mpich.MPI_Put_c(Ptr{Nothing}(⅋(origin)), length(origin), datatype(origin), target_rank % Int32,
                        Mpich.MPI_Aint(target_disp), length(origin), datatype(origin), win)
    end
    @inline function MPI_Get(origin::Buffer{T}, target_rank, target_disp, win::Mpich.MPI_Win) where T
        Mpich.MPI_Get_c(Ptr{Nothing}(⅋(origin)), length(origin), datatype(origin), target_rank % Int32,
                        Mpich.MPI_Aint(target_disp), length(origin), datatype(origin), win)
    end
    @inline function MPI_Accumulate(origin::Reducing, target_rank, target_disp, op::Mpich.MPI_Op, win::Mpich.MPI_Win)
        Mpich.MPI_Accumulate_c(Ptr{Nothing}(⅋(origin)), length(origin), datatype(origin), target_rank % Int32,
                               Mpich.MPI_Aint(target_disp), length(origin), datatype(origin), op, win)
    end
    export MPI_Win_create, MPI_Win_free, MPI_Win_fence, MPI_Put, MPI_Get, MPI_Accumulate
    export MPI_WIN_NULL, MPI_MODE_NOCHECK, MPI_MODE_NOSTORE, MPI_MODE_NOPUT, MPI_MODE_NOPRECEDE, MPI_MODE_NOSUCCEED

    """
    ```julia
    n = MPI_Get_processor_name(name::Buffer{UInt8})
    n = MPI_Get_library_version(version::Buffer{UInt8})
    n = MPI_Error_string(errorcode::Int, message::Buffer{UInt8})
    ```
    Put the name of the node that the calling task runs on, the version of the MPI library, or the message for an
    error code in the buffer (of at least `MPI_MAX_PROCESSOR_NAME`, `MPI_MAX_LIBRARY_VERSION_STRING` or
    `MPI_MAX_ERROR_STRING` bytes), and return the length of the text, which is not ended by a zero.
    """
    @inline function MPI_Get_processor_name(name::Buffer{UInt8})
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Get_processor_name(⅋(name), ⅋(n))
        n[] % Int
    end
    @inline function MPI_Get_library_version(version::Buffer{UInt8})
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Get_library_version(⅋(version), ⅋(n))
        n[] % Int
    end
    @inline function MPI_Error_string(errorcode::Integer, message::Buffer{UInt8})
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Error_string(errorcode % Int32, ⅋(message), ⅋(n))
        n[] % Int
    end
    export MPI_Get_processor_name, MPI_Get_library_version, MPI_Error_string
    export MPI_MAX_PROCESSOR_NAME, MPI_MAX_LIBRARY_VERSION_STRING, MPI_MAX_ERROR_STRING


    # Requests that are done with some at a time
    """
    ```julia
    flag, index = MPI_Testany(requests::Buffer{MPI_Request}, status::Buffer{MPI_Status})
    flag, index, status = MPI_Testany(requests::Buffer{MPI_Request})
    n = MPI_Waitsome(requests::Buffer{MPI_Request}, indices::Buffer{Int32}, statuses::Buffer{MPI_Status})
    n = MPI_Testsome(requests::Buffer{MPI_Request}, indices::Buffer{Int32}, statuses::Buffer{MPI_Status})
    flag, status = MPI_Request_get_status(request::MPI_Request)
    MPI_Request_free(request::MPI_Request)
    ```
    `MPI_Testany` says whether one of the operations of the `requests` is finished, without waiting for it, and which
    (`index`, counted from 0 as `MPI_Waitany` does, or `MPI_UNDEFINED`); that one is done with. `MPI_Waitsome` waits
    until at least one is finished, and `MPI_Testsome` does not wait: each puts the indices of the ones that are finished
    in `indices` (and their statuses in the same places of `statuses`) and returns how many there are (`MPI_UNDEFINED`
    where all the requests are done with already). `MPI_Request_get_status` says whether the operation of a request
    is finished without making it done with, and `MPI_Request_free` frees a request that the program is done with: the
    operation finishes anyway.

    See also: `MPI_Test`, `MPI_Wait`, `MPI_Waitany`.
    """
    @inline function MPI_Testany(requests::Buffer{Mpich.MPI_Request}, status::Buffer{Mpich.MPI_Status})
        index = Base.RefValue(zero(Int32))
        flag = Base.RefValue(zero(Int32))
        Mpich.MPI_Testany(length(requests) % Int32, ⅋(requests), ⅋(index), ⅋(flag), ⅋(status))
        (flag[] != 0, index[] % Int)
    end
    @inline function MPI_Testany(requests::Buffer{Mpich.MPI_Request})
        status = Base.RefValue(MPI_STATUS_NULL)
        flag, index = MPI_Testany(requests, status)
        (flag, index, status[])
    end
    @inline function MPI_Waitsome(requests::Buffer{Mpich.MPI_Request}, indices::Buffer{Int32}, statuses::Buffer{Mpich.MPI_Status})
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Waitsome(length(requests) % Int32, ⅋(requests), ⅋(n), ⅋(indices), ⅋(statuses))
        n[] % Int
    end
    @inline function MPI_Testsome(requests::Buffer{Mpich.MPI_Request}, indices::Buffer{Int32}, statuses::Buffer{Mpich.MPI_Status})
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Testsome(length(requests) % Int32, ⅋(requests), ⅋(n), ⅋(indices), ⅋(statuses))
        n[] % Int
    end
    @inline function MPI_Request_get_status(request::Mpich.MPI_Request)
        flag = Base.RefValue(zero(Int32))
        status = Base.RefValue(MPI_STATUS_NULL)
        Mpich.MPI_Request_get_status(request, ⅋(flag), ⅋(status))
        (flag[] != 0, status[])
    end
    @inline MPI_Request_free(request::Mpich.MPI_Request) = with_pointer(Mpich.MPI_Request_free, request)
    export MPI_Testany, MPI_Waitsome, MPI_Testsome, MPI_Request_get_status, MPI_Request_free

    # Persistent requests: an operation that is set up once, with its buffers, and started as many times as needed
    """
    ```julia
    request = MPI_Send_init(buffer, dest, tag, comm)    # also MPI_Ssend_init, MPI_Rsend_init
    request = MPI_Recv_init(buffer, source, tag, comm)
    request = MPI_Barrier_init(comm)
    request = MPI_Bcast_init(buffer, root, comm)
    request = MPI_Reduce_init(sendbuf, recvbuf, op, root, comm)
    request = MPI_Allreduce_init(sendbuf, recvbuf, op, comm)
    request = MPI_Gather_init(sendbuf, recvbuf, root, comm)    # also MPI_Scatter_init
    request = MPI_Allgather_init(sendbuf, recvbuf, comm)       # also MPI_Alltoall_init
    MPI_Start(request)
    MPI_Startall(requests::Buffer{MPI_Request})
    ```
    The operations of `MPI_Send`, `MPI_Recv` and the collectives (`MPI_Barrier`, `MPI_Bcast`, ...), made as a persistent
    request that does nothing yet: `MPI_Start` starts it, as `MPI_Isend` and the others do, and `MPI_Wait` or `MPI_Test`
    finishes it, after which it can be started again with the same buffers (whose contents can have changed: they are
    read when it is started). `MPI_Startall` starts those of a buffer of requests. Free one that is no longer needed
    with `MPI_Request_free`, and the buffers have to stay as long as it does. Each takes the request to fill in as a last
    argument (a `Buffer{MPI_Request}`); the collectives take an `MPI_Info` before it, `MPI_INFO_NULL` for none.
    """
    @inline MPI_Start(request::Mpich.MPI_Request) = with_pointer(Mpich.MPI_Start, request)
    @inline MPI_Start(request::Buffer{Mpich.MPI_Request}) = Mpich.MPI_Start(⅋(request))
    @inline MPI_Startall(requests::Buffer{Mpich.MPI_Request}) = Mpich.MPI_Startall(length(requests) % Int32, ⅋(requests))

    @inline function MPI_Send_init(buffer, dest, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Send_init(buffer, dest, tag, comm, request)
        request[]
    end
    @inline MPI_Send_init(buffer::Buffer, dest, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Send_init_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, tag % Int32, comm, ⅋(request))
    @inline function MPI_Ssend_init(buffer, dest, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ssend_init(buffer, dest, tag, comm, request)
        request[]
    end
    @inline MPI_Ssend_init(buffer::Buffer, dest, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Ssend_init_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, tag % Int32, comm, ⅋(request))
    @inline function MPI_Rsend_init(buffer, dest, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Rsend_init(buffer, dest, tag, comm, request)
        request[]
    end
    @inline MPI_Rsend_init(buffer::Buffer, dest, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Rsend_init_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), dest % Int32, tag % Int32, comm, ⅋(request))
    @inline function MPI_Recv_init(buffer, source, tag, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Recv_init(buffer, source, tag, comm, request)
        request[]
    end
    @inline MPI_Recv_init(buffer::Buffer, source, tag, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Recv_init_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), source % Int32, tag % Int32, comm, ⅋(request))

    @inline function MPI_Barrier_init(comm::Mpich.MPI_Comm, info::Mpich.MPI_Info = MPI_INFO_NULL)
        request = Base.RefValue(MPI_REQUEST_NULL)
        Mpich.MPI_Barrier_init(comm, info, ⅋(request))
        request[]
    end
    @inline function MPI_Bcast_init(buffer, root, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info = MPI_INFO_NULL)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Bcast_init(buffer, root, comm, info, request)
        request[]
    end
    @inline MPI_Bcast_init(buffer::Buffer, root, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Bcast_init_c(Ptr{Nothing}(⅋(buffer)), length(buffer), datatype(buffer), root % Int32, comm, info, ⅋(request))
    @inline function MPI_Reduce_init(sendbuf, recvbuf, op, root, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info = MPI_INFO_NULL)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Reduce_init(sendbuf, recvbuf, op, root, comm, info, request)
        request[]
    end
    @inline MPI_Reduce_init(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, root, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info,
                            request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Reduce_init_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op,
                                root % Int32, comm, info, ⅋(request))
    @inline function MPI_Allreduce_init(sendbuf, recvbuf, op, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info = MPI_INFO_NULL)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Allreduce_init(sendbuf, recvbuf, op, comm, info, request)
        request[]
    end
    @inline MPI_Allreduce_init(sendbuf::Reducing, recvbuf::Reducing, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info,
                               request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Allreduce_init_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op,
                                   comm, info, ⅋(request))
    @inline function MPI_Gather_init(sendbuf, recvbuf, root, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info = MPI_INFO_NULL)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Gather_init(sendbuf, recvbuf, root, comm, info, request)
        request[]
    end
    @inline MPI_Gather_init(sendbuf::Buffer, recvbuf::Buffer, root, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Gather_init_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                                Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(recvbuf), root % Int32, comm, info, ⅋(request))
    @inline function MPI_Scatter_init(sendbuf, recvbuf, root, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info = MPI_INFO_NULL)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Scatter_init(sendbuf, recvbuf, root, comm, info, request)
        request[]
    end
    @inline MPI_Scatter_init(sendbuf::Buffer, recvbuf::Buffer, root, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Scatter_init_c(Ptr{Nothing}(⅋(sendbuf)), length(recvbuf), datatype(sendbuf),
                                 Ptr{Nothing}(⅋(recvbuf)), length(recvbuf), datatype(recvbuf), root % Int32, comm, info, ⅋(request))
    @inline function MPI_Allgather_init(sendbuf, recvbuf, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info = MPI_INFO_NULL)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Allgather_init(sendbuf, recvbuf, comm, info, request)
        request[]
    end
    @inline MPI_Allgather_init(sendbuf::Buffer, recvbuf::Buffer, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info, request::Buffer{Mpich.MPI_Request}) =
        Mpich.MPI_Allgather_init_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                                   Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(recvbuf), comm, info, ⅋(request))
    @inline function MPI_Alltoall_init(sendbuf, recvbuf, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info = MPI_INFO_NULL)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Alltoall_init(sendbuf, recvbuf, comm, info, request)
        request[]
    end
    @inline function MPI_Alltoall_init(sendbuf::Buffer, recvbuf::Buffer, comm::Mpich.MPI_Comm, info::Mpich.MPI_Info, request::Buffer{Mpich.MPI_Request})
        n = MPI_Comm_size(comm)
        Mpich.MPI_Alltoall_init_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf) ÷ n, datatype(sendbuf),
                                  Ptr{Nothing}(⅋(recvbuf)), length(recvbuf) ÷ n, datatype(recvbuf), comm, info, ⅋(request))
    end
    export MPI_Start, MPI_Startall, MPI_Send_init, MPI_Ssend_init, MPI_Rsend_init, MPI_Recv_init
    export MPI_Barrier_init, MPI_Bcast_init, MPI_Reduce_init, MPI_Allreduce_init, MPI_Gather_init, MPI_Scatter_init,
           MPI_Allgather_init, MPI_Alltoall_init

    # Operations of the program's own, for the reductions
    # (the type of the function that MPI calls: the numbers of the other rank and of this one, how many, and their datatype)
    const MPI_USER_FUNCTION = Tuple{Ptr{Cvoid},Ptr{Cvoid},Ptr{Int64},Ptr{UInt32}}
    @inline function apply_op!(f::F, ::Type{T}, invec::Ptr{Cvoid}, inoutvec::Ptr{Cvoid}, len::Ptr{Int64}) where {F,T}
        a, b = Ptr{T}(invec), Ptr{T}(inoutvec)
        for i in 1:unsafe_load(len)
            unsafe_store!(b, f(unsafe_load(a, i), unsafe_load(b, i)), i)
        end
        return nothing
    end

    """
    ```julia
    @mpi_op f(x::T, y::T) = ...
    op = MPI_Op_create(@mpi_function(f), commute::Bool)
    MPI_Op_free(op)
    MPI_Op_commutative(op)
    ```
    An operation for the reductions (`MPI_Reduce`, `MPI_Allreduce`, `MPI_Scan`, ...) that the program makes: `@mpi_op`
    defines the function `f` of two elements of the type `T` (a number, or a struct or tuple that has a datatype, and then
    the buffers are given with `MPI_Typed`), and also what MPI calls (the method of `f` for `MPI_USER_FUNCTION`) which
    applies it to each pair of elements: `y = f(x, y)`, with `x` from the lower rank of the two, so that `f` need only be
    associative, and `commute` says whether it also is commutative (when it is not, MPI keeps the order of the ranks).
    `@mpi_function(f)` is the address of that function, for `MPI_Op_create`.

    In an executable, the function has to be one that the compiler is told about, so that the linker has it
    (`compile_executable(main, types, path, name; also_expose = [(f, MPI_USER_FUNCTION)])`); it is a symbol, so its name
    should not be one of a function of C. `@mpi_function` is only for compiled code (in a session it is not an address).
    """
    macro mpi_op(def)
        call = def.args[1]
        call isa Expr && call.head === :call || error("`@mpi_op` is for a function definition `f(x::T, y::T) = ...`")
        name, first = call.args[1], call.args[2]
        first isa Expr && first.head === :(::) || error("`@mpi_op` needs the type of the first argument: `f(x::T, y::T)`")
        T = first.args[2]
        entry = :($name(invec::Ptr{Cvoid}, inoutvec::Ptr{Cvoid}, len::Ptr{Int64}, datatype::Ptr{UInt32})::Cvoid =
                  $(GlobalRef(@__MODULE__, :apply_op!))($name, $T, invec, inoutvec, len))
        return esc(Expr(:block, def, entry))
    end
    macro mpi_function(name)
        symbol = string(name isa Expr && name.head === :. ? name.args[end].value : name)
        # (the LLVM of Julia 1.11 has typed pointers, and that of 1.12 and later has `ptr`)
        ir = if Base.libllvm_version >= v"17"
            "declare void @$symbol(ptr, ptr, ptr, ptr)\ndefine ptr @addr_$symbol() {\n  ret ptr @$symbol\n}"
        else
            "declare void @$symbol(i8*, i8*, i8*, i8*)\ndefine i8* @addr_$symbol() {\n  ret i8* bitcast (void (i8*, i8*, i8*, i8*)* @$symbol to i8*)\n}"
        end
        return :(Base.llvmcall(($ir, $("addr_" * symbol)), Ptr{Cvoid}, Tuple{}))
    end
    @inline function MPI_Op_create(fn::Ptr{Cvoid}, commute::Bool)
        op = Base.RefValue(MPI_OP_NULL)
        Mpich.MPI_Op_create_c(fn, commute % Int32, ⅋(op))
        op[]
    end
    @inline MPI_Op_free(op::Mpich.MPI_Op) = with_pointer(Mpich.MPI_Op_free, op)
    @inline function MPI_Op_commutative(op::Mpich.MPI_Op)
        commute = Base.RefValue(zero(Int32))
        Mpich.MPI_Op_commutative(op, ⅋(commute))
        commute[] != 0
    end
    export @mpi_op, @mpi_function, MPI_USER_FUNCTION, MPI_Op_create, MPI_Op_free, MPI_Op_commutative

    # Groups of ranks, and communicators made of them
    """
    ```julia
    group = MPI_Comm_group(comm::MPI_Comm)
    newcomm = MPI_Comm_create(comm::MPI_Comm, group::MPI_Group)
    n = MPI_Group_size(group::MPI_Group)
    r = MPI_Group_rank(group::MPI_Group)
    newgroup = MPI_Group_incl(group::MPI_Group, ranks::Buffer{Int32})
    newgroup = MPI_Group_excl(group::MPI_Group, ranks::Buffer{Int32})
    newgroup = MPI_Group_union(group1::MPI_Group, group2::MPI_Group)
    newgroup = MPI_Group_intersection(group1::MPI_Group, group2::MPI_Group)
    newgroup = MPI_Group_difference(group1::MPI_Group, group2::MPI_Group)
    MPI_Group_translate_ranks(group1::MPI_Group, ranks1::Buffer{Int32}, group2::MPI_Group, ranks2::Buffer{Int32})
    c = MPI_Group_compare(group1::MPI_Group, group2::MPI_Group)
    MPI_Group_free(group::MPI_Group)
    ```
    The ranks of a communicator as a group (`MPI_Comm_group`), the groups made of some of them (`MPI_Group_incl` has the
    `ranks` of `group` that are listed, in that order; `MPI_Group_excl` has the others) or of two groups, and a
    communicator of the ranks of a group (`MPI_Comm_create`, which all ranks of `comm` call: the ranks that are not in
    `group` get `MPI_COMM_NULL`). `MPI_Group_rank` is `MPI_UNDEFINED` for a rank that is not in the group,
    `MPI_Group_translate_ranks` puts the ranks of `group2` that the ranks `ranks1` of `group1` are in `ranks2`
    (`MPI_UNDEFINED` for those that are not in it), and `MPI_Group_compare` is `MPI_IDENT`, `MPI_SIMILAR` (the same
    ranks, in another order) or `MPI_UNEQUAL`. Free a group that was made (`MPI_Group_free`) and a communicator
    (`MPI_Comm_free`).
    """
    @inline function MPI_Comm_group(comm::Mpich.MPI_Comm)
        group = Base.RefValue(MPI_GROUP_NULL)
        Mpich.MPI_Comm_group(comm, ⅋(group))
        group[]
    end
    @inline function MPI_Comm_create(comm::Mpich.MPI_Comm, group::Mpich.MPI_Group)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Comm_create(comm, group, ⅋(newcomm))
        newcomm[]
    end
    @inline function MPI_Group_size(group::Mpich.MPI_Group)
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Group_size(group, ⅋(n))
        n[] % Int
    end
    @inline function MPI_Group_rank(group::Mpich.MPI_Group)
        r = Base.RefValue(zero(Int32))
        Mpich.MPI_Group_rank(group, ⅋(r))
        r[] % Int
    end
    @inline function MPI_Group_incl(group::Mpich.MPI_Group, ranks::Buffer{Int32})
        newgroup = Base.RefValue(MPI_GROUP_NULL)
        Mpich.MPI_Group_incl(group, length(ranks) % Int32, ⅋(ranks), ⅋(newgroup))
        newgroup[]
    end
    @inline function MPI_Group_excl(group::Mpich.MPI_Group, ranks::Buffer{Int32})
        newgroup = Base.RefValue(MPI_GROUP_NULL)
        Mpich.MPI_Group_excl(group, length(ranks) % Int32, ⅋(ranks), ⅋(newgroup))
        newgroup[]
    end
    @inline function MPI_Group_union(group1::Mpich.MPI_Group, group2::Mpich.MPI_Group)
        newgroup = Base.RefValue(MPI_GROUP_NULL)
        Mpich.MPI_Group_union(group1, group2, ⅋(newgroup))
        newgroup[]
    end
    @inline function MPI_Group_intersection(group1::Mpich.MPI_Group, group2::Mpich.MPI_Group)
        newgroup = Base.RefValue(MPI_GROUP_NULL)
        Mpich.MPI_Group_intersection(group1, group2, ⅋(newgroup))
        newgroup[]
    end
    @inline function MPI_Group_difference(group1::Mpich.MPI_Group, group2::Mpich.MPI_Group)
        newgroup = Base.RefValue(MPI_GROUP_NULL)
        Mpich.MPI_Group_difference(group1, group2, ⅋(newgroup))
        newgroup[]
    end
    @inline MPI_Group_translate_ranks(group1::Mpich.MPI_Group, ranks1::Buffer{Int32}, group2::Mpich.MPI_Group, ranks2::Buffer{Int32}) =
        Mpich.MPI_Group_translate_ranks(group1, length(ranks1) % Int32, ⅋(ranks1), group2, ⅋(ranks2))
    @inline function MPI_Group_compare(group1::Mpich.MPI_Group, group2::Mpich.MPI_Group)
        c = Base.RefValue(zero(Int32))
        Mpich.MPI_Group_compare(group1, group2, ⅋(c))
        c[] % Int
    end
    @inline MPI_Group_free(group::Mpich.MPI_Group) = with_pointer(Mpich.MPI_Group_free, group)
    export MPI_Comm_group, MPI_Comm_create, MPI_Group_size, MPI_Group_rank, MPI_Group_incl, MPI_Group_excl, MPI_Group_union
    export MPI_Group_intersection, MPI_Group_difference, MPI_Group_translate_ranks, MPI_Group_compare, MPI_Group_free

    # Cartesian topologies
    """
    ```julia
    MPI_Dims_create(nnodes::Int, dims::Buffer{Int32})
    newcomm = MPI_Cart_create(comm::MPI_Comm, dims::Buffer{Int32}, periods::Buffer{Int32}, reorder::Bool = false)
    n = MPI_Cartdim_get(comm::MPI_Comm)
    MPI_Cart_coords(comm::MPI_Comm, rank::Int, coords::Buffer{Int32})
    rank = MPI_Cart_rank(comm::MPI_Comm, coords::Buffer{Int32})
    source, dest = MPI_Cart_shift(comm::MPI_Comm, direction::Int, displacement::Int)
    subcomm = MPI_Cart_sub(comm::MPI_Comm, remain_dims::Buffer{Int32})
    ```
    Ranks arranged on a grid (the lengths of `dims`, which is the size in each dimension: `periods` is 1 for the
    dimensions that wrap around and 0 for the others). `MPI_Dims_create` fills in the zeros of `dims` with a grid of
    `nnodes` ranks, `MPI_Cart_create` makes the communicator (the ranks that do not fit in the grid get
    `MPI_COMM_NULL`; all ranks of `comm` call it), `MPI_Cart_coords` and `MPI_Cart_rank` change between the rank and
    its coordinates (counted from 0), and `MPI_Cart_shift` is the ranks that a rank receives from and sends to when the
    data moves `displacement` places along the dimension `direction` (counted from 0), `MPI_PROC_NULL` past an
    edge that does not wrap around. `MPI_Cart_sub` makes a communicator of the dimensions that `remain_dims` has a 1
    for, one for each of the others.
    """
    @inline MPI_Dims_create(nnodes::Integer, dims::Buffer{Int32}) = Mpich.MPI_Dims_create(nnodes % Int32, length(dims) % Int32, ⅋(dims))
    @inline function MPI_Cart_create(comm::Mpich.MPI_Comm, dims::Buffer{Int32}, periods::Buffer{Int32}, reorder::Bool = false)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Cart_create(comm, length(dims) % Int32, ⅋(dims), ⅋(periods), reorder % Int32, ⅋(newcomm))
        newcomm[]
    end
    @inline function MPI_Cartdim_get(comm::Mpich.MPI_Comm)
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Cartdim_get(comm, ⅋(n))
        n[] % Int
    end
    @inline MPI_Cart_coords(comm::Mpich.MPI_Comm, rank::Integer, coords::Buffer{Int32}) =
        Mpich.MPI_Cart_coords(comm, rank % Int32, length(coords) % Int32, ⅋(coords))
    @inline function MPI_Cart_rank(comm::Mpich.MPI_Comm, coords::Buffer{Int32})
        rank = Base.RefValue(zero(Int32))
        Mpich.MPI_Cart_rank(comm, ⅋(coords), ⅋(rank))
        rank[] % Int
    end
    @inline function MPI_Cart_shift(comm::Mpich.MPI_Comm, direction::Integer, displacement::Integer)
        source = Base.RefValue(zero(Int32))
        dest = Base.RefValue(zero(Int32))
        Mpich.MPI_Cart_shift(comm, direction % Int32, displacement % Int32, ⅋(source), ⅋(dest))
        (source[] % Int, dest[] % Int)
    end
    @inline function MPI_Cart_sub(comm::Mpich.MPI_Comm, remain_dims::Buffer{Int32})
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Cart_sub(comm, ⅋(remain_dims), ⅋(newcomm))
        newcomm[]
    end
    export MPI_Dims_create, MPI_Cart_create, MPI_Cartdim_get, MPI_Cart_coords, MPI_Cart_rank, MPI_Cart_shift, MPI_Cart_sub
    @inline MPI_Cart_get(comm::Mpich.MPI_Comm, dims::Buffer{Int32}, periods::Buffer{Int32}, coords::Buffer{Int32}) =
        Mpich.MPI_Cart_get(comm, length(dims) % Int32, ⅋(dims), ⅋(periods), ⅋(coords))
    export MPI_Cart_get

    # Graph topologies
    """
    ```julia
    kind = MPI_Topo_test(comm::MPI_Comm)
    newcomm = MPI_Graph_create(comm::MPI_Comm, index::Buffer{Int32}, edges::Buffer{Int32}, reorder::Bool = false)
    nnodes, nedges = MPI_Graphdims_get(comm::MPI_Comm)
    MPI_Graph_get(comm::MPI_Comm, index::Buffer{Int32}, edges::Buffer{Int32})
    n = MPI_Graph_neighbors_count(comm::MPI_Comm, rank::Int)
    MPI_Graph_neighbors(comm::MPI_Comm, rank::Int, neighbors::Buffer{Int32})
    ```
    Ranks that are the nodes of a graph, in which each rank is connected to some others (this is the older, whole-graph
    description: see `MPI_Dist_graph_create_adjacent` for one that each rank gives its own part of). `index` has for
    each node the number of edges of it and of the nodes before it in total, and `edges` the nodes that the edges of each
    node go to, one node after another: for nodes 0, 1, 2 and 3 in a ring, `index = [2, 4, 6, 8]` and `edges =
    [1, 3, 0, 2, 1, 3, 0, 2]`. `MPI_Graph_create` makes the communicator (the ranks of `comm` that are not nodes get
    `MPI_COMM_NULL`; all ranks call it), `MPI_Topo_test` says what a communicator is (`MPI_GRAPH`, `MPI_CART`,
    `MPI_DIST_GRAPH` or `MPI_UNDEFINED`), and the others read back what was made. Free the communicator with `MPI_Comm_free`.
    """
    @inline function MPI_Topo_test(comm::Mpich.MPI_Comm)
        kind = Base.RefValue(zero(Int32))
        Mpich.MPI_Topo_test(comm, ⅋(kind))
        kind[] % Int
    end
    @inline function MPI_Graph_create(comm::Mpich.MPI_Comm, index::Buffer{Int32}, edges::Buffer{Int32}, reorder::Bool = false)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Graph_create(comm, length(index) % Int32, ⅋(index), ⅋(edges), reorder % Int32, ⅋(newcomm))
        newcomm[]
    end
    @inline function MPI_Graphdims_get(comm::Mpich.MPI_Comm)
        nnodes = Base.RefValue(zero(Int32))
        nedges = Base.RefValue(zero(Int32))
        Mpich.MPI_Graphdims_get(comm, ⅋(nnodes), ⅋(nedges))
        (nnodes[] % Int, nedges[] % Int)
    end
    @inline MPI_Graph_get(comm::Mpich.MPI_Comm, index::Buffer{Int32}, edges::Buffer{Int32}) =
        Mpich.MPI_Graph_get(comm, length(index) % Int32, length(edges) % Int32, ⅋(index), ⅋(edges))
    @inline function MPI_Graph_neighbors_count(comm::Mpich.MPI_Comm, rank::Integer)
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Graph_neighbors_count(comm, rank % Int32, ⅋(n))
        n[] % Int
    end
    @inline MPI_Graph_neighbors(comm::Mpich.MPI_Comm, rank::Integer, neighbors::Buffer{Int32}) =
        Mpich.MPI_Graph_neighbors(comm, rank % Int32, length(neighbors) % Int32, ⅋(neighbors))
    export MPI_Topo_test, MPI_Graph_create, MPI_Graphdims_get, MPI_Graph_get, MPI_Graph_neighbors_count, MPI_Graph_neighbors
    export MPI_GRAPH, MPI_CART, MPI_DIST_GRAPH

    # Graphs that each rank describes its own part of
    #
    # (what MPICH has for "no weights" is the pointer that its global `MPI_UNWEIGHTED` holds, a pointer to a variable of its own, so
    # it is read from the library when the program runs)
    @inline unweighted() = unsafe_load(Ptr{Ptr{Int32}}(StaticTools.dlsym(StaticTools.RTLD_DEFAULT, c"MPI_UNWEIGHTED")))
    """
    ```julia
    newcomm = MPI_Dist_graph_create_adjacent(comm::MPI_Comm, sources::Buffer{Int32}, destinations::Buffer{Int32}, reorder::Bool = false)
    newcomm = MPI_Dist_graph_create_adjacent(comm::MPI_Comm, sources::Buffer{Int32}, sourceweights::Buffer{Int32},
                                             destinations::Buffer{Int32}, destweights::Buffer{Int32}, reorder::Bool = false)
    newcomm = MPI_Dist_graph_create(comm::MPI_Comm, sources::Buffer{Int32}, degrees::Buffer{Int32}, destinations::Buffer{Int32}, reorder::Bool = false)
    indegree, outdegree, weighted = MPI_Dist_graph_neighbors_count(comm::MPI_Comm)
    MPI_Dist_graph_neighbors(comm::MPI_Comm, sources::Buffer{Int32}, destinations::Buffer{Int32})
    MPI_Dist_graph_neighbors(comm::MPI_Comm, sources::Buffer{Int32}, sourceweights::Buffer{Int32},
                             destinations::Buffer{Int32}, destweights::Buffer{Int32})
    ```
    A graph of the ranks of `comm` in which the edges have a direction. With `MPI_Dist_graph_create_adjacent` every
    rank gives the ranks that it receives from (`sources`) and those that it sends to (`destinations`), with the
    weights of the edges if they have some (all ranks call it). With `MPI_Dist_graph_create` the ranks give edges
    from anywhere: `sources[i]` has `degrees[i]` edges, to the next `degrees[i]` of the `destinations`. The ranks
    of the result are those of `comm` unless `reorder` is true. `MPI_Dist_graph_neighbors_count` and
    `MPI_Dist_graph_neighbors` read back the sources and destinations of the calling rank. Free the
    communicator with `MPI_Comm_free`.

    See also: `MPI_Neighbor_alltoall` and the other neighbor collectives, which send along these edges.
    """
    @inline function MPI_Dist_graph_create_adjacent(comm::Mpich.MPI_Comm, sources::Buffer{Int32}, sourceweights::Buffer{Int32},
                                                     destinations::Buffer{Int32}, destweights::Buffer{Int32}, reorder::Bool = false)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Dist_graph_create_adjacent(comm, length(sources) % Int32, ⅋(sources), ⅋(sourceweights), length(destinations) % Int32,
                                             ⅋(destinations), ⅋(destweights), MPI_INFO_NULL, reorder % Int32, ⅋(newcomm))
        newcomm[]
    end
    @inline function MPI_Dist_graph_create_adjacent(comm::Mpich.MPI_Comm, sources::Buffer{Int32}, destinations::Buffer{Int32}, reorder::Bool = false)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Dist_graph_create_adjacent(comm, length(sources) % Int32, ⅋(sources), unweighted(), length(destinations) % Int32,
                                             ⅋(destinations), unweighted(), MPI_INFO_NULL, reorder % Int32, ⅋(newcomm))
        newcomm[]
    end
    @inline function MPI_Dist_graph_create(comm::Mpich.MPI_Comm, sources::Buffer{Int32}, degrees::Buffer{Int32}, destinations::Buffer{Int32},
                                            weights::Buffer{Int32}, reorder::Bool = false)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Dist_graph_create(comm, length(sources) % Int32, ⅋(sources), ⅋(degrees), ⅋(destinations), ⅋(weights),
                                    MPI_INFO_NULL, reorder % Int32, ⅋(newcomm))
        newcomm[]
    end
    @inline function MPI_Dist_graph_create(comm::Mpich.MPI_Comm, sources::Buffer{Int32}, degrees::Buffer{Int32}, destinations::Buffer{Int32}, reorder::Bool = false)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Dist_graph_create(comm, length(sources) % Int32, ⅋(sources), ⅋(degrees), ⅋(destinations), unweighted(),
                                    MPI_INFO_NULL, reorder % Int32, ⅋(newcomm))
        newcomm[]
    end
    @inline function MPI_Dist_graph_neighbors_count(comm::Mpich.MPI_Comm)
        indegree = Base.RefValue(zero(Int32))
        outdegree = Base.RefValue(zero(Int32))
        weighted = Base.RefValue(zero(Int32))
        Mpich.MPI_Dist_graph_neighbors_count(comm, ⅋(indegree), ⅋(outdegree), ⅋(weighted))
        (indegree[] % Int, outdegree[] % Int, weighted[] != 0)
    end
    @inline MPI_Dist_graph_neighbors(comm::Mpich.MPI_Comm, sources::Buffer{Int32}, sourceweights::Buffer{Int32},
                                      destinations::Buffer{Int32}, destweights::Buffer{Int32}) =
        Mpich.MPI_Dist_graph_neighbors(comm, length(sources) % Int32, ⅋(sources), ⅋(sourceweights), length(destinations) % Int32,
                                       ⅋(destinations), ⅋(destweights))
    @inline MPI_Dist_graph_neighbors(comm::Mpich.MPI_Comm, sources::Buffer{Int32}, destinations::Buffer{Int32}) =
        Mpich.MPI_Dist_graph_neighbors(comm, length(sources) % Int32, ⅋(sources), unweighted(), length(destinations) % Int32,
                                       ⅋(destinations), unweighted())
    export MPI_Dist_graph_create_adjacent, MPI_Dist_graph_create, MPI_Dist_graph_neighbors_count, MPI_Dist_graph_neighbors

    # Collectives with the neighbors in a topology
    """
    ```julia
    indegree, outdegree = MPI_Neighbor_degrees(comm::MPI_Comm)
    MPI_Neighbor_allgather(sendbuf::Buffer, recvbuf::Buffer, comm::MPI_Comm)
    MPI_Neighbor_allgatherv(sendbuf::Buffer, recvbuf::Buffer, recvcounts::Buffer{Int}, displs::Buffer{Int}, comm::MPI_Comm)
    MPI_Neighbor_alltoall(sendbuf::Buffer, recvbuf::Buffer, comm::MPI_Comm)
    MPI_Neighbor_alltoallv(sendbuf::Buffer, sendcounts::Buffer{Int}, sdispls::Buffer{Int},
                           recvbuf::Buffer, recvcounts::Buffer{Int}, rdispls::Buffer{Int}, comm::MPI_Comm)
    request = MPI_Ineighbor_allgather(sendbuf, recvbuf, comm)    # and `MPI_Ineighbor_allgatherv`, `MPI_Ineighbor_alltoall`,
    request = MPI_Ineighbor_alltoallv(...)                       # `MPI_Ineighbor_alltoallv`, with a `request` buffer as the last argument to give one
    ```
    The collectives `MPI_Allgather`, `MPI_Allgatherv`, `MPI_Alltoall` and `MPI_Alltoallv`, but with only the ranks that a
    rank is connected to in the topology of `comm` (made by `MPI_Cart_create`, `MPI_Graph_create` or
    `MPI_Dist_graph_create_adjacent`) and not all of `comm`: a rank gets from its sources, and sends to its destinations
    (in a grid, from and to the neighbors along each dimension, the one before and the one after, in the order
    of the dimensions: so `2ndims` of them). `MPI_Neighbor_degrees` is how many a rank has of each. In
    the `alltoall`, `sendbuf` has the same number of elements for each destination, and `recvbuf` the same for each source,
    in the order of the neighbors (`MPI_Dist_graph_neighbors`); in the `allgather` every neighbor is sent all of `sendbuf`, and
    `recvbuf` has what each source sent, one after another. The `v` forms have the number and the place (counted in
    elements) of what is sent to, and received from, each neighbor.

    See also: `MPI_Cart_shift`, `MPI_Dist_graph_create_adjacent`.
    """
    @inline function MPI_Neighbor_degrees(comm::Mpich.MPI_Comm)
        topology = MPI_Topo_test(comm)
        if topology == MPI_CART
            n = 2 * MPI_Cartdim_get(comm)
            return (n, n)
        elseif topology == MPI_GRAPH
            n = MPI_Graph_neighbors_count(comm, MPI_Comm_rank(comm))
            return (n, n)
        elseif topology == MPI_DIST_GRAPH
            indegree, outdegree, _ = MPI_Dist_graph_neighbors_count(comm)
            return (indegree, outdegree)
        end
        return (0, 0)
    end
    @inline function MPI_Neighbor_allgather(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        Mpich.MPI_Neighbor_allgather_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                                       Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(recvbuf), comm)
    end
    @inline function MPI_Neighbor_allgatherv(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, recvcounts::Buffer{Int64}, displs::Buffer{Int64},
                                             comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        Mpich.MPI_Neighbor_allgatherv_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                                        Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(displs), datatype(recvbuf), comm)
    end
    @inline function MPI_Neighbor_alltoall(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        indegree, outdegree = MPI_Neighbor_degrees(comm)
        Mpich.MPI_Neighbor_alltoall_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf) ÷ max(outdegree, 1), datatype(sendbuf),
                                      Ptr{Nothing}(⅋(recvbuf)), length(recvbuf) ÷ max(indegree, 1), datatype(recvbuf), comm)
    end
    @inline function MPI_Neighbor_alltoallv(sendbuf::Buffer{Tₛ}, sendcounts::Buffer{Int64}, sdispls::Buffer{Int64},
                                            recvbuf::Buffer{Tᵣ}, recvcounts::Buffer{Int64}, rdispls::Buffer{Int64}, comm::Mpich.MPI_Comm) where {Tₛ, Tᵣ}
        Mpich.MPI_Neighbor_alltoallv_c(Ptr{Nothing}(⅋(sendbuf)), ⅋(sendcounts), ⅋(sdispls), datatype(sendbuf),
                                       Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(rdispls), datatype(recvbuf), comm)
    end
    @inline function MPI_Ineighbor_allgather(sendbuf, recvbuf, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ineighbor_allgather(sendbuf, recvbuf, comm, request)
        request[]
    end
    @inline function MPI_Ineighbor_allgather(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where {Tₛ, Tᵣ}
        Mpich.MPI_Ineighbor_allgather_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                                        Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(recvbuf), comm, ⅋(request))
    end
    @inline function MPI_Ineighbor_allgatherv(sendbuf, recvbuf, recvcounts, displs, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ineighbor_allgatherv(sendbuf, recvbuf, recvcounts, displs, comm, request)
        request[]
    end
    @inline function MPI_Ineighbor_allgatherv(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, recvcounts::Buffer{Int64}, displs::Buffer{Int64},
                                              comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where {Tₛ, Tᵣ}
        Mpich.MPI_Ineighbor_allgatherv_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf), datatype(sendbuf),
                                         Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(displs), datatype(recvbuf), comm, ⅋(request))
    end
    @inline function MPI_Ineighbor_alltoall(sendbuf, recvbuf, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ineighbor_alltoall(sendbuf, recvbuf, comm, request)
        request[]
    end
    @inline function MPI_Ineighbor_alltoall(sendbuf::Buffer{Tₛ}, recvbuf::Buffer{Tᵣ}, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where {Tₛ, Tᵣ}
        indegree, outdegree = MPI_Neighbor_degrees(comm)
        Mpich.MPI_Ineighbor_alltoall_c(Ptr{Nothing}(⅋(sendbuf)), length(sendbuf) ÷ max(outdegree, 1), datatype(sendbuf),
                                       Ptr{Nothing}(⅋(recvbuf)), length(recvbuf) ÷ max(indegree, 1), datatype(recvbuf), comm, ⅋(request))
    end
    @inline function MPI_Ineighbor_alltoallv(sendbuf, sendcounts, sdispls, recvbuf, recvcounts, rdispls, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ineighbor_alltoallv(sendbuf, sendcounts, sdispls, recvbuf, recvcounts, rdispls, comm, request)
        request[]
    end
    @inline function MPI_Ineighbor_alltoallv(sendbuf::Buffer{Tₛ}, sendcounts::Buffer{Int64}, sdispls::Buffer{Int64}, recvbuf::Buffer{Tᵣ},
                                             recvcounts::Buffer{Int64}, rdispls::Buffer{Int64}, comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request}) where {Tₛ, Tᵣ}
        Mpich.MPI_Ineighbor_alltoallv_c(Ptr{Nothing}(⅋(sendbuf)), ⅋(sendcounts), ⅋(sdispls), datatype(sendbuf),
                                        Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(rdispls), datatype(recvbuf), comm, ⅋(request))
    end
    export MPI_Neighbor_degrees, MPI_Neighbor_allgather, MPI_Neighbor_allgatherv, MPI_Neighbor_alltoall, MPI_Neighbor_alltoallv
    export MPI_Ineighbor_allgather, MPI_Ineighbor_allgatherv, MPI_Ineighbor_alltoall, MPI_Ineighbor_alltoallv

    """
    ```julia
    MPI_Alltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls, recvtypes, comm)
    request = MPI_Ialltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls, recvtypes, comm)
    MPI_Neighbor_alltoallw(...), request = MPI_Ineighbor_alltoallw(...)    # the same, with the neighbors of the topology
    ```
    `MPI_Alltoallv` with a datatype of its own for each rank: the rank `i` of `comm` gets `sendcounts[i]` elements of the
    datatype `sendtypes[i]` that start `sdispls[i]` **bytes** from the start of `sendbuf`, and puts those that it gets from the
    rank `i` as `recvcounts[i]` elements of `recvtypes[i]` that start `rdispls[i]` bytes from the start of `recvbuf`. The
    counts and displacements are `Buffer{Int64}`, the datatypes `Buffer{MPI_Datatype}`; the datatypes can be pieces of an
    array (`MPI_Type_subarray`), to exchange them without packing: the transpose of an array that is spread over the ranks,
    for example. The datatype of the receiving rank has to hold as much as the one of the sending rank.
    """
    @inline function MPI_Alltoallw(sendbuf::Buffer, sendcounts::Buffer{Int64}, sdispls::Buffer{Int64}, sendtypes::Buffer{Mpich.MPI_Datatype},
                                   recvbuf::Buffer, recvcounts::Buffer{Int64}, rdispls::Buffer{Int64}, recvtypes::Buffer{Mpich.MPI_Datatype},
                                   comm::Mpich.MPI_Comm)
        Mpich.MPI_Alltoallw_c(Ptr{Nothing}(⅋(sendbuf)), ⅋(sendcounts), ⅋(sdispls), ⅋(sendtypes),
                              Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(rdispls), ⅋(recvtypes), comm)
    end
    @inline function MPI_Neighbor_alltoallw(sendbuf::Buffer, sendcounts::Buffer{Int64}, sdispls::Buffer{Int64}, sendtypes::Buffer{Mpich.MPI_Datatype},
                                            recvbuf::Buffer, recvcounts::Buffer{Int64}, rdispls::Buffer{Int64}, recvtypes::Buffer{Mpich.MPI_Datatype},
                                            comm::Mpich.MPI_Comm)
        Mpich.MPI_Neighbor_alltoallw_c(Ptr{Nothing}(⅋(sendbuf)), ⅋(sendcounts), ⅋(sdispls), ⅋(sendtypes),
                                       Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(rdispls), ⅋(recvtypes), comm)
    end
    @inline function MPI_Ialltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls, recvtypes, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ialltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls, recvtypes, comm, request)
        request[]
    end
    @inline function MPI_Ialltoallw(sendbuf::Buffer, sendcounts::Buffer{Int64}, sdispls::Buffer{Int64}, sendtypes::Buffer{Mpich.MPI_Datatype},
                                    recvbuf::Buffer, recvcounts::Buffer{Int64}, rdispls::Buffer{Int64}, recvtypes::Buffer{Mpich.MPI_Datatype},
                                    comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request})
        Mpich.MPI_Ialltoallw_c(Ptr{Nothing}(⅋(sendbuf)), ⅋(sendcounts), ⅋(sdispls), ⅋(sendtypes),
                               Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(rdispls), ⅋(recvtypes), comm, ⅋(request))
    end
    @inline function MPI_Ineighbor_alltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls, recvtypes, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Ineighbor_alltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls, recvtypes, comm, request)
        request[]
    end
    @inline function MPI_Ineighbor_alltoallw(sendbuf::Buffer, sendcounts::Buffer{Int64}, sdispls::Buffer{Int64}, sendtypes::Buffer{Mpich.MPI_Datatype},
                                             recvbuf::Buffer, recvcounts::Buffer{Int64}, rdispls::Buffer{Int64}, recvtypes::Buffer{Mpich.MPI_Datatype},
                                             comm::Mpich.MPI_Comm, request::Buffer{Mpich.MPI_Request})
        Mpich.MPI_Ineighbor_alltoallw_c(Ptr{Nothing}(⅋(sendbuf)), ⅋(sendcounts), ⅋(sdispls), ⅋(sendtypes),
                                        Ptr{Nothing}(⅋(recvbuf)), ⅋(recvcounts), ⅋(rdispls), ⅋(recvtypes), comm, ⅋(request))
    end
    export MPI_Alltoallw, MPI_Ialltoallw, MPI_Neighbor_alltoallw, MPI_Ineighbor_alltoallw


    # Info
    """
    ```julia
    info = MPI_Info_create()
    MPI_Info_set(info::MPI_Info, key, value)
    n = MPI_Info_get_string(info::MPI_Info, key, value::Buffer{UInt8})
    n = MPI_Info_get_nkeys(info::MPI_Info)
    MPI_Info_get_nthkey(info::MPI_Info, n::Int, key::Buffer{UInt8})
    MPI_Info_delete(info::MPI_Info, key)
    newinfo = MPI_Info_dup(info::MPI_Info)
    MPI_Info_free(info::MPI_Info)
    newcomm = MPI_Comm_dup_with_info(comm::MPI_Comm, info::MPI_Info)
    ```
    Hints, as keys and values that are text (zero-ended: a `c"..."` or a `String`), that functions that take an `info`
    (`MPI_File_open`, `MPI_Comm_dup_with_info`) are given; `MPI_INFO_NULL` is none. `MPI_Info_get_string` puts the
    value of a key in `value` (and is the length of the text, or -1 where there is no such key), and
    `MPI_Info_get_nthkey` the key that is number `n` (counted from 0, of at most `MPI_MAX_INFO_KEY` bytes and ended by
    a zero). Free an info that was made (`MPI_Info_free`).
    """
    @inline function MPI_Info_create()
        info = Base.RefValue(MPI_INFO_NULL)
        Mpich.MPI_Info_create(⅋(info))
        info[]
    end
    @inline MPI_Info_set(info::Mpich.MPI_Info, key::AbstractString, value::AbstractString) =
        GC.@preserve key value Mpich.MPI_Info_set(info, ⅋(key), ⅋(value))
    @inline function MPI_Info_get_string(info::Mpich.MPI_Info, key::AbstractString, value::Buffer{UInt8})
        buflen = Base.RefValue(length(value) % Int32)
        flag = Base.RefValue(zero(Int32))
        GC.@preserve key Mpich.MPI_Info_get_string(info, ⅋(key), ⅋(buflen), ⅋(value), ⅋(flag))
        flag[] != 0 ? (buflen[] % Int) - 1 : -1
    end
    @inline function MPI_Info_get_nkeys(info::Mpich.MPI_Info)
        n = Base.RefValue(zero(Int32))
        Mpich.MPI_Info_get_nkeys(info, ⅋(n))
        n[] % Int
    end
    @inline MPI_Info_get_nthkey(info::Mpich.MPI_Info, n::Integer, key::Buffer{UInt8}) = Mpich.MPI_Info_get_nthkey(info, n % Int32, ⅋(key))
    @inline MPI_Info_delete(info::Mpich.MPI_Info, key::AbstractString) = GC.@preserve key Mpich.MPI_Info_delete(info, ⅋(key))
    @inline function MPI_Info_dup(info::Mpich.MPI_Info)
        newinfo = Base.RefValue(MPI_INFO_NULL)
        Mpich.MPI_Info_dup(info, ⅋(newinfo))
        newinfo[]
    end
    @inline MPI_Info_free(info::Mpich.MPI_Info) = with_pointer(Mpich.MPI_Info_free, info)
    @inline function MPI_Comm_dup_with_info(comm::Mpich.MPI_Comm, info::Mpich.MPI_Info)
        newcomm = Base.RefValue(MPI_COMM_NULL)
        Mpich.MPI_Comm_dup_with_info(comm, info, ⅋(newcomm))
        newcomm[]
    end
    export MPI_Info_create, MPI_Info_set, MPI_Info_get_string, MPI_Info_get_nkeys, MPI_Info_get_nthkey, MPI_Info_delete, MPI_Info_dup,
        MPI_Info_free, MPI_Comm_dup_with_info, MPI_MAX_INFO_KEY, MPI_MAX_INFO_VAL

    # One-sided communication with locks, and atomic operations
    """
    ```julia
    MPI_Win_lock(lock_type::Int, target_rank::Int, win::MPI_Win, assert::Int = 0)
    MPI_Win_unlock(target_rank::Int, win::MPI_Win)
    MPI_Win_lock_all(win::MPI_Win, assert::Int = 0)
    MPI_Win_unlock_all(win::MPI_Win)
    MPI_Win_flush(target_rank::Int, win::MPI_Win)
    MPI_Win_flush_all(win::MPI_Win)
    MPI_Win_sync(win::MPI_Win)
    MPI_Fetch_and_op(origin::Reducing, result::Reducing, op::MPI_Op, target_rank::Int, target_disp::Int, win::MPI_Win)
    MPI_Compare_and_swap(origin::Buffer{T}, compare::Buffer{T}, result::Buffer{T}, target_rank::Int, target_disp::Int, win::MPI_Win)
    MPI_Get_accumulate(origin::Reducing, result::Reducing, op::MPI_Op, target_rank::Int, target_disp::Int, win::MPI_Win)
    ```
    One-sided communication (see `MPI_Put`) of a rank that does not wait for the others to fence: it locks the window
    of the rank `target_rank` (with `MPI_LOCK_EXCLUSIVE`, or `MPI_LOCK_SHARED` where others may too; `MPI_Win_lock_all`
    locks the window of every rank), puts, gets and accumulates, and unlocks it (`MPI_Win_unlock`), which is where they
    are done (`MPI_Win_flush` does that without unlocking). `MPI_Fetch_and_op` combines the one element `origin` into
    the element `target_disp` of the memory of the rank with `op` (`MPI_SUM`, `MPI_REPLACE` to set it, `MPI_NO_OP` to
    only read it) and puts what was there in `result`; `MPI_Compare_and_swap` sets it to `origin` where it was
    `compare` (integers) and puts what was there in `result`; `MPI_Get_accumulate` does the same for `origin` and
    `result` of several elements. They are atomic, but `result` is only what it was after the window is unlocked or
    flushed: it is not to be read before.
    """
    @inline MPI_Win_lock(lock_type::Integer, target_rank::Integer, win::Mpich.MPI_Win, assert::Integer = 0) =
        Mpich.MPI_Win_lock(lock_type % Int32, target_rank % Int32, assert % Int32, win)
    @inline MPI_Win_unlock(target_rank::Integer, win::Mpich.MPI_Win) = Mpich.MPI_Win_unlock(target_rank % Int32, win)
    @inline MPI_Win_lock_all(win::Mpich.MPI_Win, assert::Integer = 0) = Mpich.MPI_Win_lock_all(assert % Int32, win)
    @inline MPI_Win_unlock_all(win::Mpich.MPI_Win) = Mpich.MPI_Win_unlock_all(win)
    @inline MPI_Win_flush(target_rank::Integer, win::Mpich.MPI_Win) = Mpich.MPI_Win_flush(target_rank % Int32, win)
    @inline MPI_Win_flush_all(win::Mpich.MPI_Win) = Mpich.MPI_Win_flush_all(win)
    @inline MPI_Win_sync(win::Mpich.MPI_Win) = Mpich.MPI_Win_sync(win)
    @inline function MPI_Fetch_and_op(origin::Reducing, result::Reducing, op::Mpich.MPI_Op, target_rank, target_disp, win::Mpich.MPI_Win)
        Mpich.MPI_Fetch_and_op(Ptr{Nothing}(⅋(origin)), Ptr{Nothing}(⅋(result)), datatype(origin), target_rank % Int32,
                               Mpich.MPI_Aint(target_disp), op, win)
    end
    const Swappable = Union{Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64}
    @inline function MPI_Compare_and_swap(origin::Buffer{T}, compare::Buffer{T}, result::Buffer{T}, target_rank, target_disp, win::Mpich.MPI_Win) where T<:Swappable
        Mpich.MPI_Compare_and_swap(Ptr{Nothing}(⅋(origin)), Ptr{Nothing}(⅋(compare)), Ptr{Nothing}(⅋(result)), datatype(origin),
                                   target_rank % Int32, Mpich.MPI_Aint(target_disp), win)
    end
    @inline function MPI_Get_accumulate(origin::Reducing, result::Reducing, op::Mpich.MPI_Op, target_rank, target_disp, win::Mpich.MPI_Win)
        Mpich.MPI_Get_accumulate(Ptr{Nothing}(⅋(origin)), length(origin) % Int32, datatype(origin), Ptr{Nothing}(⅋(result)),
                                 length(result) % Int32, datatype(result), target_rank % Int32, Mpich.MPI_Aint(target_disp),
                                 length(origin) % Int32, datatype(origin), op, win)
    end
    export MPI_Win_lock, MPI_Win_unlock, MPI_Win_lock_all, MPI_Win_unlock_all, MPI_Win_flush, MPI_Win_flush_all, MPI_Win_sync
    export MPI_Fetch_and_op, MPI_Compare_and_swap, MPI_Get_accumulate, MPI_LOCK_EXCLUSIVE, MPI_LOCK_SHARED

    # Derived datatypes
    # (the types that `mpitype` has a method for are the predefined ones, which are not made and are not freed)
    @generated is_derived(::Type{T}) where T = !hasmethod(Mpich.mpitype, Tuple{Type{T}})

    """
    ```julia
    dt = MPI_Type_create(T::Type)
    dt = MPI_Type_vector(T::Type, count::Int, blocklength::Int, stride::Int)
    MPI_Type_free(dt::MPI_Datatype)
    MPI_Type_size(dt::MPI_Datatype)
    ```
    `MPI_Type_create`: the datatype of a type that has its fields in memory without pointers (`isbitstype`): a
    struct, a `Tuple` or a `NamedTuple`, of fields that have a datatype (numbers, `NTuple`s of them, and structs of
    these), with the padding that Julia puts between them. For the types that already have one (`mpitype`) it is
    that one. `MPI_Type_vector`: `count` blocks of `blocklength` elements of `T`, that start `stride` elements from
    one another (the row of a matrix that is stored by columns, for example). Use a datatype for a buffer with
    `MPI_Typed`, and free it with `MPI_Type_free` when it is no longer needed. A datatype can be sent, received and
    broadcast, gathered and scattered, and reduced with an operation made for it (`@mpi_op`).
    """
    @generated function MPI_Type_create(::Type{T}) where T
        hasmethod(Mpich.mpitype, Tuple{Type{T}}) && return :(Mpich.mpitype(T))
        (isconcretetype(T) && isbitstype(T) && fieldcount(T) > 0) ||
            error("`MPI_Type_create` is for the types that have a datatype (`mpitype`), and for structs, tuples and named tuples of them")
        n = fieldcount(T)
        stmts = Expr[]
        inners = Symbol[]
        for i in 1:n
            F = fieldtype(T, i)
            blocklength = 1
            element = nothing
            if hasmethod(Mpich.mpitype, Tuple{Type{F}})
                element = :(Mpich.mpitype($F))
            elseif F <: Tuple && !isempty(F.parameters) && all(==(F.parameters[1]), F.parameters) && hasmethod(Mpich.mpitype, Tuple{Type{F.parameters[1]}})
                blocklength = length(F.parameters)
                element = :(Mpich.mpitype($(F.parameters[1])))
            else
                inner = Symbol("inner", i)
                push!(stmts, :($inner = MPI_Type_create($F)))
                push!(inners, inner)
                element = inner
            end
            push!(stmts, :(blocklengths[$i] = Int32($blocklength)))
            push!(stmts, :(displacements[$i] = Mpich.MPI_Aint($(Int(fieldoffset(T, i))))))
            push!(stmts, :(types[$i] = $element))
        end
        frees = [:(with_pointer(Mpich.MPI_Type_free, $inner)) for inner in inners]
        return quote
            blocklengths = mzeros(Int32, $n)
            displacements = mzeros(Mpich.MPI_Aint, $n)
            types = mzeros(Mpich.MPI_Datatype, $n)
            $(stmts...)
            packed = Base.RefValue(MPI_DATATYPE_NULL)
            Mpich.MPI_Type_create_struct(Int32($n), ⅋(blocklengths), ⅋(displacements), ⅋(types), ⅋(packed))
            $(frees...)
            # (with the extent of the struct, padding at the end included, for the arrays of it)
            resized = Base.RefValue(MPI_DATATYPE_NULL)
            Mpich.MPI_Type_create_resized(packed[], Mpich.MPI_Aint(0), Mpich.MPI_Aint($(sizeof(T))), ⅋(resized))
            with_pointer(Mpich.MPI_Type_free, packed[])
            Mpich.MPI_Type_commit(⅋(resized))
            free(blocklengths), free(displacements), free(types)
            resized[]
        end
    end
    @inline function MPI_Type_vector(::Type{T}, count, blocklength, stride) where T
        element = MPI_Type_create(T)
        vector = Base.RefValue(MPI_DATATYPE_NULL)
        Mpich.MPI_Type_vector(count % Int32, blocklength % Int32, stride % Int32, element, ⅋(vector))
        free_derived(T, element)
        Mpich.MPI_Type_commit(⅋(vector))
        vector[]
    end
    @inline free_derived(::Type{T}, element) where T = is_derived(T) ? with_pointer(Mpich.MPI_Type_free, element) : nothing
    @inline MPI_Type_free(datatype::Mpich.MPI_Datatype) = with_pointer(Mpich.MPI_Type_free, datatype)
    @inline function MPI_Type_size(datatype::Mpich.MPI_Datatype)
        size = Base.RefValue(zero(Int32))
        Mpich.MPI_Type_size(datatype, ⅋(size))
        size[] % Int
    end
    @inline function MPI_Get_count(status::Mpich.MPI_Status, datatype::Mpich.MPI_Datatype)
        count = Base.RefValue(zero(Int64))
        with_pointer(status) do p
            Mpich.MPI_Get_count_c(p, datatype, ⅋(count))
        end
        count[]
    end
    @inline function MPI_Type_get_extent(datatype::Mpich.MPI_Datatype)
        lb = Base.RefValue(Mpich.MPI_Aint(0))
        extent = Base.RefValue(Mpich.MPI_Aint(0))
        Mpich.MPI_Type_get_extent(datatype, ⅋(lb), ⅋(extent))
        (lb[].x % Int, extent[].x % Int)
    end

    # The datatypes that are made from one of elements of a type `T` have the same pattern: make the datatype of the
    # element, make the new one from it, free the element's if it was made here (MPI keeps what it needs of it), commit
    @inline function committed(make, ::Type{T}) where T
        element = MPI_Type_create(T)
        new = Base.RefValue(MPI_DATATYPE_NULL)
        make(element, ⅋(new))
        free_derived(T, element)
        Mpich.MPI_Type_commit(⅋(new))
        new[]
    end

    """
    ```julia
    dt = MPI_Type_contiguous(T::Type, count)
    dt = MPI_Type_indexed(T::Type, blocklengths::Buffer{Int32}, displacements::Buffer{Int32})
    dt = MPI_Type_indexed_block(T::Type, blocklength, displacements::Buffer{Int32})
    dt = MPI_Type_subarray(T::Type, sizes::NTuple{N}, ranges::NTuple{N,UnitRange})
    dt = MPI_Type_resized(dt, lb, extent)
    (lb, extent) = MPI_Type_get_extent(dt)
    ```
    More datatypes, of elements of the type `T` (anything that `MPI_Type_create` takes), to use with `MPI_Typed` and
    free with `MPI_Type_free`. `MPI_Type_contiguous`: `count` elements in a row. `MPI_Type_indexed`: blocks of
    `blocklengths[i]` elements, that start `displacements[i]` elements (counting from 0) from the start of the buffer.
    `MPI_Type_indexed_block`: the same, with blocks of one `blocklength`. `MPI_Type_subarray`: the part `ranges` (in
    Julia's 1-based indices) of an array of `T` that has the size `sizes`, stored by columns as Julia's arrays are, for
    the halo of a block or a piece of a matrix (send it as `MPI_Typed(A, dt, 1)`: it is the part of the whole array).
    `MPI_Type_resized`: the same elements with the lower bound and the extent (the distance, in bytes, from one to the
    next in an array) that are given, to interleave them. `MPI_Type_get_extent` gives the lower bound and the extent.
    """
    @inline MPI_Type_contiguous(::Type{T}, count) where T =
        committed(T) do element, new
            Mpich.MPI_Type_contiguous(count % Int32, element, new)
        end
    @inline MPI_Type_indexed(::Type{T}, blocklengths::Buffer{Int32}, displacements::Buffer{Int32}) where T =
        committed(T) do element, new
            Mpich.MPI_Type_indexed(length(blocklengths) % Int32, ⅋(blocklengths), ⅋(displacements), element, new)
        end
    @inline MPI_Type_indexed_block(::Type{T}, blocklength, displacements::Buffer{Int32}) where T =
        committed(T) do element, new
            Mpich.MPI_Type_create_indexed_block(length(displacements) % Int32, blocklength % Int32, ⅋(displacements), element, new)
        end
    @inline function MPI_Type_subarray(::Type{T}, sizes::NTuple{N,Integer}, ranges::NTuple{N,AbstractUnitRange{<:Integer}}) where {T,N}
        # (the sizes, the sizes of the part and where it starts, one after the other: read through a pointer, they are in memory)
        dims = mzeros(Int32, 3N)
        for (i, size) in enumerate(sizes)
            dims[i] = size % Int32
        end
        for (i, range) in enumerate(ranges)
            dims[N + i] = length(range) % Int32
            dims[2N + i] = (first(range) - 1) % Int32
        end
        base = Ptr{Int32}(⅋(dims))
        subarray = committed(T) do element, new
            Mpich.MPI_Type_create_subarray(N % Int32, base, base + 4N, base + 8N, Int32(Mpich.MPI_ORDER_FORTRAN), element, new)
        end
        free(dims)
        subarray
    end
    @inline function MPI_Type_resized(datatype::Mpich.MPI_Datatype, lb, extent)
        new = Base.RefValue(MPI_DATATYPE_NULL)
        Mpich.MPI_Type_create_resized(datatype, Mpich.MPI_Aint(lb), Mpich.MPI_Aint(extent), ⅋(new))
        Mpich.MPI_Type_commit(⅋(new))
        new[]
    end
    export MPI_Type_create, MPI_Type_vector, MPI_Type_free, MPI_Type_size, MPI_Type_get_extent
    export MPI_Type_contiguous, MPI_Type_indexed, MPI_Type_indexed_block, MPI_Type_subarray, MPI_Type_resized


    # File IO
    @inline function MPI_File_open(comm, filename, amode)
        file = Base.RefValue(MPI_FILE_NULL)
        MPI_File_open(comm, filename, amode, MPI_INFO_NULL, file)
        file[]
    end
    @inline function MPI_File_open(comm::Mpich.MPI_Comm, filename::AbstractString, amode::Integer, info::Mpich.MPI_Info, file::Buffer{Mpich.MPI_File})
        GC.@preserve filename Mpich.MPI_File_open(comm, ⅋(filename), amode%Int32, info, ⅋(file))
    end
    export MPI_File_open

    @inline MPI_File_close(file::Mpich.MPI_File) = with_pointer(Mpich.MPI_File_close, file)
    @inline MPI_File_close(file::Buffer{Mpich.MPI_File}) = Mpich.MPI_File_close(⅋(file))
    export MPI_File_close

    # What a rank sees of the file: the datatype `filetype` (of elements of `T`, from the byte `disp`) is repeated along it,
    # and the reads and writes with the file pointer go to its parts (the data representation is "native": as in memory)
    @inline function MPI_File_set_view(file::Mpich.MPI_File, disp::Integer, ::Type{T}, filetype::Mpich.MPI_Datatype, info::Mpich.MPI_Info = MPI_INFO_NULL) where T
        datarep = c"native"
        GC.@preserve datarep Mpich.MPI_File_set_view(file, Mpich.MPI_Offset(disp), MPI_Type_create(T), filetype, ⅋(datarep), info)
    end
    export MPI_File_set_view

    # Blocking read and write at
    @inline function MPI_File_read_at(file, offset, buffer)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_File_read_at(file, offset, buffer, status)
        status[]
    end
    @inline function MPI_File_read_at(file::Mpich.MPI_File, offset::Int64, buffer::Buffer{T}, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_read_at_c(file, offset, bufptr, length(buffer), datatype(buffer), ⅋(status))
    end
    export MPI_File_read_at

    @inline function MPI_File_read_at_all(file, offset, buffer)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_File_read_at_all(file, offset, buffer, status)
        status[]
    end
    @inline function MPI_File_read_at_all(file::Mpich.MPI_File, offset::Int64, buffer::Buffer{T}, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_read_at_all_c(file, offset, bufptr, length(buffer), datatype(buffer), ⅋(status))
    end
    export MPI_File_read_at_all

    @inline function MPI_File_write_at(file, offset, buffer)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_File_write_at(file, offset, buffer, status)
        status[]
    end
    @inline function MPI_File_write_at(file::Mpich.MPI_File, offset::Int64, buffer::Buffer{T}, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_write_at_c(file, offset, bufptr, length(buffer), datatype(buffer), ⅋(status))
    end
    export MPI_File_write_at

    @inline function MPI_File_write_at_all(file, offset, buffer)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_File_write_at_all(file, offset, buffer, status)
        status[]
    end
    @inline function MPI_File_write_at_all(file::Mpich.MPI_File, offset::Int64, buffer::Buffer{T}, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_write_at_all_c(file, offset, bufptr, length(buffer), datatype(buffer), ⅋(status))
    end
    export MPI_File_write_at_all

    # Nonblocking read and write at
    @inline function MPI_File_iread_at(file, offset, buffer)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_File_iread_at(file, offset, buffer, request)
        request[]
    end
    @inline function MPI_File_iread_at(file::Mpich.MPI_File, offset::Int64, buffer::Buffer{T}, request::Buffer{Mpich.MPI_Request}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_iread_at_c(file, offset, bufptr, length(buffer), datatype(buffer), ⅋(request))
    end
    export MPI_File_iread_at

    @inline function MPI_File_iwrite_at(file, offset, buffer)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_File_iwrite_at(file, offset, buffer, request)
        request[]
    end
    @inline function MPI_File_iwrite_at(file::Mpich.MPI_File, offset::Int64, buffer::Buffer{T}, request::Buffer{Mpich.MPI_Request}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_iwrite_at_c(file, offset, bufptr, length(buffer), datatype(buffer), ⅋(request))
    end
    export MPI_File_iwrite_at


    @inline function MPI_File_read(file, buffer)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_File_read(file, buffer, status)
        status[]
    end
    @inline function MPI_File_read(file::Mpich.MPI_File, buffer::Buffer{T}, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_read_c(file, bufptr, length(buffer), datatype(buffer), ⅋(status))
    end
    export MPI_File_read

    @inline function MPI_File_read_all(file, buffer)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_File_read_all(file, buffer, status)
        status[]
    end
    @inline function MPI_File_read_all(file::Mpich.MPI_File, buffer::Buffer{T}, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_read_all_c(file, bufptr, length(buffer), datatype(buffer), ⅋(status))
    end
    export MPI_File_read_all

    @inline function MPI_File_write(file, buffer)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_File_write(file, buffer, status)
        status[]
    end
    @inline function MPI_File_write(file::Mpich.MPI_File, buffer::Buffer{T}, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_write_c(file, bufptr, length(buffer), datatype(buffer), ⅋(status))
    end
    export MPI_File_write

    @inline function MPI_File_write_all(file, buffer)
        status = Base.RefValue(MPI_STATUS_NULL)
        MPI_File_write_all(file, buffer, status)
        status[]
    end
    @inline function MPI_File_write_all(file::Mpich.MPI_File, buffer::Buffer{T}, status::Buffer{Mpich.MPI_Status}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_write_all_c(file, bufptr, length(buffer), datatype(buffer), ⅋(status))
    end
    export MPI_File_write_all


    @inline function MPI_File_iread(file, buffer)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_File_iread(file, buffer, request)
        request[]
    end
    @inline function MPI_File_iread(file::Mpich.MPI_File, buffer::Buffer{T}, request::Buffer{Mpich.MPI_Request}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_iread_c(file, bufptr, length(buffer), datatype(buffer), ⅋(request))
    end
    export MPI_File_iread

    @inline function MPI_File_iwrite(file, buffer)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_File_iwrite(file, buffer, request)
        request[]
    end
    @inline function MPI_File_iwrite(file::Mpich.MPI_File, buffer::Buffer{T}, request::Buffer{Mpich.MPI_Request}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_iwrite_c(file, bufptr, length(buffer), datatype(buffer), ⅋(request))
    end
    export MPI_File_iwrite


end # module
