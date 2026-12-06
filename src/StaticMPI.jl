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
    # Defined instances of MPI types
    export MPI_COMM_WORLD, MPI_COMM_SELF, MPI_COMM_NULL, MPI_REQUEST_NULL,
    MPI_STATUS_NULL, MPI_MESSAGE_NULL, MPI_FILE_NULL, MPI_DATATYPE_NULL,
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
    MPI_Reduce(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::MPI_Op, root::Int, comm::MPI_Comm)
    ```
    Combine the elements of `sendbuf` of the ranks of `comm`, one by one, with the operation `op`
    (`MPI_SUM`, `MPI_MAX`, ...), and put the result in `recvbuf` on the rank `root`.

    See also: `MPI_Allreduce`.
    """
    @inline function MPI_Reduce(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::Mpich.MPI_Op, root::Int, comm::Mpich.MPI_Comm) where T<:Reducible
        Mpich.MPI_Reduce_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op, root%Int32, comm)
    end
    export MPI_Reduce

    """
    ```julia
    MPI_Allreduce(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::MPI_Op, comm::MPI_Comm)
    ```
    Like `MPI_Reduce`, with the result in `recvbuf` on every rank of `comm`.
    """
    @inline function MPI_Allreduce(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm) where T<:Reducible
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
    MPI_Scan(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::MPI_Op, comm::MPI_Comm)
    MPI_Exscan(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::MPI_Op, comm::MPI_Comm)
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
    @inline function MPI_Scan(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm) where T<:Reducible
        Mpich.MPI_Scan_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op, comm)
    end
    @inline function MPI_Exscan(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm) where T<:Reducible
        Mpich.MPI_Exscan_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op, comm)
    end
    export MPI_Alltoall, MPI_Scan, MPI_Exscan

    """
    ```julia
    request = MPI_Ibcast(buffer::Buffer, root::Int, comm::MPI_Comm)
    request = MPI_Igather(sendbuf::Buffer, recvbuf::Buffer, root::Int, comm::MPI_Comm)
    request = MPI_Ireduce(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::MPI_Op, root::Int, comm::MPI_Comm)
    request = MPI_Iallreduce(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::MPI_Op, comm::MPI_Comm)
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
    @inline function MPI_Ireduce(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::Mpich.MPI_Op, root::Int, comm::Mpich.MPI_Comm,
                                 request::Buffer{Mpich.MPI_Request}) where T<:Reducible
        Mpich.MPI_Ireduce_c(Ptr{Nothing}(⅋(sendbuf)), Ptr{Nothing}(⅋(recvbuf)), length(sendbuf), datatype(sendbuf), op,
                            root % Int32, comm, ⅋(request))
    end
    @inline function MPI_Iallreduce(sendbuf, recvbuf, op, comm::Mpich.MPI_Comm)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_Iallreduce(sendbuf, recvbuf, op, comm, request)
        request[]
    end
    @inline function MPI_Iallreduce(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm,
                                    request::Buffer{Mpich.MPI_Request}) where T<:Reducible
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
    MPI_Reduce_scatter_block(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::MPI_Op, comm::MPI_Comm)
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
    @inline function MPI_Reduce_scatter_block(sendbuf::Buffer{T}, recvbuf::Buffer{T}, op::Mpich.MPI_Op, comm::Mpich.MPI_Comm) where T<:Reducible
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
    @inline function MPI_Accumulate(origin::Buffer{T}, target_rank, target_disp, op::Mpich.MPI_Op, win::Mpich.MPI_Win) where T<:Reducible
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
    broadcast, gathered and scattered, but not reduced (`MPI_Reduce` has no operation for it).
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
    export MPI_Type_create, MPI_Type_vector, MPI_Type_free, MPI_Type_size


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
        MPI_File_read_all(file, buffer, status)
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
    export MPI_File_iwrite_at

    @inline function MPI_File_iwrite(file, buffer)
        request = Base.RefValue(MPI_REQUEST_NULL)
        MPI_File_iwrite(file, buffer, request)
        request[]
    end
    @inline function MPI_File_iwrite(file::Mpich.MPI_File, buffer::Buffer{T}, request::Buffer{Mpich.MPI_Request}) where T
        bufptr = Ptr{Nothing}(⅋(buffer))
        Mpich.MPI_File_iwrite_c(file, bufptr, length(buffer), datatype(buffer), ⅋(request))
    end
    export MPI_File_iwrite_at


end # module
