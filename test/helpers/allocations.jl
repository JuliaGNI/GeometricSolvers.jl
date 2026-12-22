# Minimum heap allocations across `n` warm calls of `f(args...; kw...)` through a function
# barrier with concrete argument types. One warm-up call runs first to compile the call and fill
# any persistent cache; taking the minimum of `n` subsequent readings filters out stray runtime
# or cross-thread allocations.
function min_allocated(n::Int, f::F, args...; kw...) where {F}
    f(args...; kw...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated f(args...; kw...))
    end
    return bytes
end
min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)
