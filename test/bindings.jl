# Whether each binding of `src/mpich.jl` (`@inline MPI_x(params) = @symbolcall MPI_x(args)::T`) calls the function it is named for,
# Every binding `@inline MPI_x(params) = @symbolcall MPI_x(args)::T` has the same name and
# arguments, the types of the arguments agree with the parameters, and the call says what it returns
function bindings(path)
    ex = Meta.parseall(read(path, String); filename = path)
    found = Tuple{Symbol,Any,Any,Int}[]
    walk(e::Expr) = begin
        if e.head === :(=) && e.args[1] isa Expr && e.args[1].head === :call
            lhs, rhs = e.args
            rhs = unwrap(rhs)
            if rhs isa Expr && rhs.head === :macrocall && rhs.args[1] === Symbol("@symbolcall")
                push!(found, (lhs.args[1], lhs, rhs, 0))
            end
        end
        for a in e.args; a isa Expr && walk(a); end
    end
    unwrap(r) = r isa Expr && r.head === :block ? (i = findfirst(x -> !(x isa LineNumberNode), r.args); i === nothing ? r : unwrap(r.args[i])) : r
    walk(ex)
    return found
end
const HANDLE = Dict(:MPI_File => :(Ptr{UInt8}), :MPI_Aint => :Int64, :MPI_Count => :Int64)
# (the aliases: `MPI_Offset` is `Int64`)
normalize(t) = t === :MPI_Offset ? :Int64 : t isa Expr ? Expr(t.head, map(normalize, t.args)...) : t
function expected(ptype)
    ptype isa Symbol && startswith(string(ptype), "MPI_") && ptype in (:MPI_Comm, :MPI_Group, :MPI_Win, :MPI_Request, :MPI_Message, :MPI_Datatype, :MPI_Op, :MPI_Errhandler, :MPI_Info, :MPI_Fint) && return :UInt32
    return get(HANDLE, ptype, nothing)
end
function check(path)
    bad = 0
    for (name, lhs, rhs, _) in bindings(path)
        params = [(p.args[1], p.args[2]) for p in lhs.args[2:end] if p isa Expr && p.head === :(::)]
        call = [a for a in rhs.args[3:end] if !(a isa LineNumberNode)]
        # the call is `@symbolcall callee(args)::T`, as a `::` expression
        c = call[1]
        if !(c isa Expr && c.head === :(::))
            println(name, ": the call does not say what it returns"); bad += 1; continue
        end
        callexpr = c.args[1]
        callee = callexpr.args[1]
        callee isa Expr && (callee = callee.args[end]) # (`@inline` mistakenly in the call)
        callee === name || (println(name, ": calls ", callee); bad += 1)
        args = callexpr.args[2:end]
        if length(args) != length(params)
            println(name, ": ", length(params), " parameters, ", length(args), " arguments"); bad += 1; continue
        end
        for ((pname, ptype), a) in zip(params, args)
            if !(a isa Expr && a.head === :(::))
                println(name, ": argument ", a, " has no type"); bad += 1; continue
            end
            aname, atype = a.args
            if aname isa Expr && aname.head === :(.) # `x.x`
                base = aname.args[1]; field = aname.args[2]
                base === pname || (println(name, ": ", aname, " for parameter ", pname); bad += 1)
                want = expected(ptype)
                (want === nothing || atype == want) || (println(name, ": ", pname, "::", ptype, " is passed as ", atype, ", not ", want); bad += 1)
            else
                aname === pname || (println(name, ": ", aname, " for parameter ", pname); bad += 1)
                atype == normalize(ptype) || (println(name, ": ", pname, "::", ptype, " is passed as ", atype); bad += 1)
            end
        end
    end
    return bad
end
