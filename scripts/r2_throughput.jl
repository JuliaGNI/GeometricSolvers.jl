# R2 batched throughput benchmark:
#   F(x, b) = A * x + sin.(x) / 10 - b
# for diagonally dominant A in Float32 across batch sizes and system dimensions n.
#
# Usage:
#   julia --startup-file=no --threads=auto --project=. scripts/r2_throughput.jl [device] [N_sys,…] [n,…]
#
# `N_sys,…` is a comma-separated list of batch sizes, `10³, 10⁴, …, 10⁷` by default, and `n,…` one of
# system dimensions, `2,4,8,12,16` by default.
# `device` is `cpu` (the default), `jlarray`, `metal` or `cuda`. The package depends on neither
# Metal.jl nor CUDA.jl: install the one you select in an environment on the load path, such as the
# default `@v1.x` environment. A device that is not present prints one line and no rows.
#
# The right-hand sides `b` reach the kernel in two layouts. The array of structures (AoS) is one
# `SVector` per system, `PerSystem(Vector{SVector{n}})`. The structure of arrays (SoA) is one array
# per component, `PerSystem(SoAColumns)`, whose entry `i` gathers component `j` of system `i` from
# array `j`. A second SoA variant also holds the iterates in a `SoAColumns` and the statuses in a
# `SoAStatus`, one array per field of `SolverStatus`. Every variant solves the same systems from
# the same starts, and the script stops with an error where an SoA root differs by more than
# `ROOT_RTOL` relative to the AoS root, or where the SoA statuses differ from the AoS ones in their
# code or their iteration count.
#
# Rows, each in Msys/s: R2 `Newton()` with AoS right-hand sides, with SoA right-hand sides, with
# SoA right-hand sides, iterates and statuses, and in the counts-only form of `solve_batch!` (AoS,
# no status vector); R2 `Newton(; reuse = 4)`; R2 `Newton(; globalization = Backtracking())`; R2
# `Newton()` on a problem and starts whose iteration counts spread ("spread": `A x + sin.(x) - b`,
# ten times the nonlinearity of the other rows, and the start of system `i` is its root plus a
# perturbation whose scale grows geometrically from 10⁻³ to 10 over the batch); and two CPU
# baselines of the R1 `solve!!` loop over the systems: `Threads.@threads :static` over the Julia
# threads, and one thread. After the table, one line per row gives the histogram of the iteration
# counts of the spread run and the count of each return code.
#
# Each figure is one run. A table for the survey repeats the run five times, each in a fresh
# process, and reports the best and the median of the five.

using GeometricSolvers
using GeometricSolvers: Adapt, Options, ReturnCode, SolverStatus, ToReal, init_state,
                        isconverged, solve!!
using KernelAbstractions
using LinearAlgebra
using Printf
using Random
using StaticArrays

include(joinpath(@__DIR__, "hardware", "common.jl"))

# The largest relative difference between the AoS and the SoA root of a system that the check
# accepts. Both layouts run the same arithmetic on the same values, so the roots agree to a few
# ulps (`cpu 1000,2000 2` gives a difference of 0.0); 8 ulps leave room for FMA contraction and
# reduction order.
const ROOT_RTOL = 8 * eps(Float32)

function make_A(::Val{N}, ::Type{T}; seed::Int = 42) where {N, T}
    rng = Xoshiro(seed)
    M = randn(rng, T, N, N) ./ T(N)
    return SMatrix{N, N, T, N * N}(M + T(2) * I)
end

function make_batch(::Val{N}, ::Type{T}, n_sys::Int; seed::Int = 7) where {N, T}
    rng = Xoshiro(seed)
    X_star = [SVector{N, T}(randn(rng, T, N)) for _ in 1:n_sys]
    X0 = [x .+ SVector{N, T}(T(0.2) .* randn(rng, T, N)) for x in X_star]
    return X_star, X0
end

# The perturbation scale of the start of system `i` of `n_sys` in the spread run: geometric from
# `SPREAD_SCALES[1]` for the first system to `SPREAD_SCALES[2]` for the last. With the nonlinearity
# `SPREAD_C`, a CPU probe at 2000 systems gives iteration counts from 1 to 20, with fewer than 1 %
# of the systems at `MAXITERS`, at n = 2 and n = 8.
const SPREAD_SCALES = (1.0e-3, 10.0)
const SPREAD_C = 1.0

function spread_scale(i::Int, n_sys::Int)
    lo, hi = SPREAD_SCALES
    n_sys == 1 && return lo
    return lo * (hi / lo)^((i - 1) / (n_sys - 1))
end

# Starts whose distance from the roots `X_star` spreads over the batch, so that the iteration
# counts of the systems differ.
function make_spread_starts(X_star::Vector{SVector{N, T}}; seed::Int = 11) where {N, T}
    rng = Xoshiro(seed)
    n_sys = length(X_star)
    return [X_star[i] .+ SVector{N, T}(T(spread_scale(i, n_sys)) .* randn(rng, T, N))
            for i in 1:n_sys]
end

struct ThroughputResidual{N, T, L}
    A::SMatrix{N, N, T, L}
end

@inline function (f::ThroughputResidual)(x::SVector{N, T}, b::SVector{N, T}) where {N, T}
    return f.A * x + sin.(x) ./ T(10) - b
end

struct ThroughputJacobian{N, T, L}
    A::SMatrix{N, N, T, L}
end

@inline function (j::ThroughputJacobian{N, T})(
        x::SVector{N, T}, ::SVector{N, T}) where {N, T}
    return j.A + Diagonal(cos.(x) ./ T(10))
end

function make_problem(::Val{N}, ::Type{T}; seed::Int = 42) where {N, T}
    A = make_A(Val(N), T; seed)
    f = ThroughputResidual(A)
    j = ThroughputJacobian(A)
    return NonlinearProblem(f, j)
end

# The problem of the spread run: `A x + c sin.(x) - b`, whose nonlinearity `c = SPREAD_C` is ten
# times that of the other rows, so that the distance of a start from its root changes the number
# of Newton steps.
struct SpreadResidual{N, T, L}
    A::SMatrix{N, N, T, L}
    c::T
end

@inline function (f::SpreadResidual)(x::SVector{N, T}, b::SVector{N, T}) where {N, T}
    return f.A * x + f.c .* sin.(x) - b
end

struct SpreadJacobian{N, T, L}
    A::SMatrix{N, N, T, L}
    c::T
end

@inline function (j::SpreadJacobian{N, T})(x::SVector{N, T}, ::SVector{N, T}) where {N, T}
    return j.A + Diagonal(j.c .* cos.(x))
end

function make_spread_problem(::Val{N}, ::Type{T}; seed::Int = 42) where {N, T}
    A = make_A(Val(N), T; seed)
    c = T(SPREAD_C)
    return NonlinearProblem(SpreadResidual(A, c), SpreadJacobian(A, c))
end

function make_rhs(prob::NonlinearProblem, X_star::Vector{SVector{N, T}}) where {N, T}
    return [prob.F(x, zero(SVector{N, T})) for x in X_star]
end

# A vector of `SVector`s as a structure of arrays: `cols[j][i]` is component `j` of system `i`, and
# entry `i` is the `SVector` of system `i`. It holds the right-hand sides, which `PerSystem` hands
# to the residual, and the iterates, which the kernel reads and writes.
struct SoAColumns{N, T, V <: AbstractVector{T}} <: AbstractVector{SVector{N, T}}
    cols::NTuple{N, V}
end

function SoAColumns(cols::NTuple{N, V}) where {N, V <: AbstractVector}
    SoAColumns{N, eltype(V), V}(cols)
end

Adapt.adapt_structure(to, s::SoAColumns) = SoAColumns(map(c -> Adapt.adapt(to, c), s.cols))

Base.size(s::SoAColumns) = size(s.cols[1])

KernelAbstractions.get_backend(s::SoAColumns) = get_backend(s.cols[1])

Base.@propagate_inbounds function Base.getindex(s::SoAColumns{N}, i::Integer) where {N}
    return SVector{N}(ntuple(j -> s.cols[j][i], Val(N)))
end

Base.@propagate_inbounds function Base.setindex!(s::SoAColumns{N}, x, i::Integer) where {N}
    ntuple(j -> (s.cols[j][i] = x[j]), Val(N))
    return s
end

function soa_columns(B::Vector{SVector{N, T}}, array_ctor) where {N, T}
    return SoAColumns(ntuple(j -> array_ctor([b[j] for b in B]), Val(N)))
end

# Copy the columns of `src` into those of `dst`, each with one `copyto!` on their backend.
function copy_columns!(dst::SoAColumns{N}, src::SoAColumns{N}) where {N}
    foreach(copyto!, dst.cols, src.cols)
    return dst
end

# The entries of `s` as a host `Vector` of `SVector`s, from one copy of each column to the host.
function host_vector(s::SoAColumns{N}) where {N}
    cols = map(Array, s.cols)
    return [SVector{N}(ntuple(j -> cols[j][i], Val(N))) for i in eachindex(cols[1])]
end

# A vector of `SolverStatus{R}` as a structure of arrays: `cols[k][i]` is field `k` of the status
# of system `i`.
const STATUS_FIELDS = fieldcount(SolverStatus{Float32})

struct SoAStatus{R, C <: Tuple} <: AbstractVector{SolverStatus{R}}
    cols::C
end

SoAStatus{R}(cols::C) where {R, C <: Tuple} = SoAStatus{R, C}(cols)

function Adapt.adapt_structure(to, s::SoAStatus{R}) where {R}
    SoAStatus{R}(map(
        c -> Adapt.adapt(to, c), s.cols))
end

Base.size(s::SoAStatus) = size(s.cols[1])

KernelAbstractions.get_backend(s::SoAStatus) = get_backend(s.cols[1])

# The fields have different types, so a kernel needs each field's access unrolled with a literal
# index: an `ntuple` over the fields leaves a dynamic `getfield` there.
@generated function status_entry(::Type{S}, cols::Tuple, i::Integer) where {S}
    return :(S($((:(@inbounds cols[$k][i]) for k in 1:fieldcount(S))...)))
end

@generated function set_status_entry!(cols::Tuple, st, i::Integer)
    sets = (:(@inbounds cols[$k][i] = getfield(st, $k)) for k in 1:fieldcount(st))
    return Expr(:block, sets..., :(return nothing))
end

Base.@propagate_inbounds function Base.getindex(s::SoAStatus{R}, i::Integer) where {R}
    return status_entry(SolverStatus{R}, s.cols, i)
end

Base.@propagate_inbounds function Base.setindex!(s::SoAStatus, st::SolverStatus, i::Integer)
    set_status_entry!(s.cols, st, i)
    return s
end

function soa_status(::Type{R}, n_sys::Int, array_ctor) where {R}
    S = SolverStatus{R}
    return SoAStatus{R}(ntuple(
        k -> array_ctor(Vector{fieldtype(S, k)}(undef, n_sys)), Val(STATUS_FIELDS)))
end

# The statuses of `s` as a host `Vector`, from one copy of each column to the host.
function host_vector(s::SoAStatus{R}) where {R}
    cols = map(Array, s.cols)
    return [status_entry(SolverStatus{R}, cols, i) for i in eachindex(cols[1])]
end

# The histogram of the iteration counts of the statuses `S`, as `iterations => systems` pairs in
# increasing order of the count, and the count of each return code that occurs.
function iteration_histogram(S::Vector{<:SolverStatus})
    its = sort(unique(s.iterations for s in S))
    hist = [Int(k) => count(s -> s.iterations == k, S) for k in its]
    codes = [c => count(s -> s.code == c, S) for c in instances(ReturnCode)]
    return hist, filter(p -> p.second > 0, codes)
end

# The largest difference between the roots `X_aos` and `X_soa` of one system, relative to the norm
# of the AoS root.
function max_root_difference(X_aos::Vector{<:SVector}, X_soa::Vector{<:SVector})
    return maximum(i -> norm(X_aos[i] - X_soa[i]) / norm(X_aos[i]), eachindex(X_aos, X_soa))
end

# The R1 `solve!!` loop over the systems, on the Julia threads or on one thread.
function cpu_loop!(
        X::Vector{SVector{N, T}},
        S::Vector{SolverStatus{R}},
        prob::NonlinearProblem,
        method,
        B::Vector{SVector{N, T}},
        opt::Options{R};
        threaded::Bool
) where {N, T, R}
    m = Adapt.adapt(ToReal{R}(), method)
    state0 = init_state(m, prob, zero(SVector{N, T}), nothing)
    if threaded
        Threads.@threads :static for i in eachindex(X)
            @inbounds begin
                x, st, _ = solve!!(state0, prob, X[i], m, B[i], opt)
                X[i] = x
                S[i] = st
            end
        end
    else
        for i in eachindex(X)
            @inbounds begin
                x, st, _ = solve!!(state0, prob, X[i], m, B[i], opt)
                X[i] = x
                S[i] = st
            end
        end
    end
    return S
end

function _best_time_s(f!; reps::Int = 3)
    f!() # warmup
    best = Inf
    for _ in 1:reps
        t = @elapsed f!()
        best = min(best, t)
    end
    return best
end

function measure_row(
        ::Val{N},
        n_sys::Int,
        backend_name::String,
        array_ctor;
        reps::Int = 3,
        io::IO = stdout
) where {N}
    T = Float32
    R = Float32
    prob = make_problem(Val(N), T)
    X_star, X0_host = make_batch(Val(N), T, n_sys)
    B_host = make_rhs(prob, X_star)
    opt = Options(R; f_abstol = 1.0f-5, f_reltol = 1.0f-5, max_iterations = 20)

    # 1. CPU R1 loops: threaded, and on one thread
    X_cpu = similar(X0_host)
    S_cpu = Vector{SolverStatus{R}}(undef, n_sys)
    t_cpu = _best_time_s(; reps) do
        copyto!(X_cpu, X0_host)
        cpu_loop!(X_cpu, S_cpu, prob, Newton(), B_host, opt; threaded = true)
    end
    rate_cpu = n_sys / t_cpu
    t_serial = _best_time_s(; reps) do
        copyto!(X_cpu, X0_host)
        cpu_loop!(X_cpu, S_cpu, prob, Newton(), B_host, opt; threaded = false)
    end
    rate_serial = n_sys / t_serial

    # 2. R2 solve_batch! with Newton(), AoS right-hand sides
    X0_dev = array_ctor(X0_host)
    X_dev = similar(X0_dev)
    S_dev = array_ctor(Vector{SolverStatus{R}}(undef, n_sys))
    P_dev = PerSystem(array_ctor(B_host))
    t_r2 = _best_time_s(; reps) do
        copyto!(X_dev, X0_dev)
        solve_batch!(X_dev, S_dev, prob, Newton(), P_dev; options = opt)
    end
    rate_r2 = n_sys / t_r2
    X_aos = Array(X_dev)
    S_aos = Array(S_dev)

    # 3. R2 solve_batch! with Newton(), SoA right-hand sides, and the check of its roots
    X_soa_dev = similar(X0_dev)
    P_soa = PerSystem(soa_columns(B_host, array_ctor))
    t_soa = _best_time_s(; reps) do
        copyto!(X_soa_dev, X0_dev)
        solve_batch!(X_soa_dev, S_dev, prob, Newton(), P_soa; options = opt)
    end
    rate_soa = n_sys / t_soa
    root_diff = max_root_difference(X_aos, Array(X_soa_dev))
    root_diff <= ROOT_RTOL || error(
        "SoA and AoS roots differ by $(root_diff) relative to the AoS root at N_sys = $n_sys, " *
        "n = $N; the check accepts $(ROOT_RTOL)")

    # 3b. R2 solve_batch! with Newton(), SoA right-hand sides, iterates and statuses, and the check
    # of its roots and statuses
    X0_soa = soa_columns(X0_host, array_ctor)
    X_soa_cols = soa_columns(X0_host, array_ctor)
    S_soa = soa_status(R, n_sys, array_ctor)
    t_soa_xs = _best_time_s(; reps) do
        copy_columns!(X_soa_cols, X0_soa)
        solve_batch!(X_soa_cols, S_soa, prob, Newton(), P_soa; options = opt)
    end
    rate_soa_xs = n_sys / t_soa_xs
    root_diff_xs = max_root_difference(X_aos, host_vector(X_soa_cols))
    root_diff_xs <= ROOT_RTOL || error(
        "SoA iterates and AoS roots differ by $(root_diff_xs) relative to the AoS root at " *
        "N_sys = $n_sys, n = $N; the check accepts $(ROOT_RTOL)")
    S_soa_host = host_vector(S_soa)
    all(
        i -> (S_soa_host[i].code, S_soa_host[i].iterations) ==
             (S_aos[i].code, S_aos[i].iterations),
        eachindex(S_aos, S_soa_host)) || error(
        "the SoA statuses differ from the AoS ones in their code or iteration count at " *
        "N_sys = $n_sys, n = $N")

    # 3c. R2 solve_batch! with Newton() in the counts-only form, AoS right-hand sides
    t_counts = _best_time_s(; reps) do
        copyto!(X_dev, X0_dev)
        solve_batch!(X_dev, prob, Newton(), P_dev; options = opt)
    end
    rate_counts = n_sys / t_counts

    # 4. R2 solve_batch! with Newton(; reuse = 4)
    t_reuse = _best_time_s(; reps) do
        copyto!(X_dev, X0_dev)
        solve_batch!(X_dev, S_dev, prob, Newton(; reuse = 4), P_dev; options = opt)
    end
    rate_reuse = n_sys / t_reuse

    # 5. R2 solve_batch! with Newton(; globalization = Backtracking()): the row that runs a line
    # search in the kernel
    t_ls = _best_time_s(; reps) do
        copyto!(X_dev, X0_dev)
        solve_batch!(X_dev, S_dev, prob, Newton(; globalization = Backtracking()), P_dev;
            options = opt)
    end
    rate_ls = n_sys / t_ls

    # Verify convergence on the last run, the Backtracking row's
    S_got = Array(S_dev)
    n_conv = count(isconverged, S_got)

    # 6. R2 solve_batch! with Newton() on the spread problem from the spread starts, AoS
    # right-hand sides
    prob_spread = make_spread_problem(Val(N), T)
    P_spread = PerSystem(array_ctor(make_rhs(prob_spread, X_star)))
    X0_spread = array_ctor(make_spread_starts(X_star))
    t_spread = _best_time_s(; reps) do
        copyto!(X_dev, X0_spread)
        solve_batch!(X_dev, S_dev, prob_spread, Newton(), P_spread; options = opt)
    end
    rate_spread = n_sys / t_spread
    hist, codes = iteration_histogram(Array(S_dev))

    @printf(io,
        "| %s | %d | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.2f | %.1e | %.1e | %d/%d |\n",
        backend_name,
        n_sys,
        N,
        rate_r2 / 1e6,
        rate_soa / 1e6,
        rate_soa_xs / 1e6,
        rate_counts / 1e6,
        rate_reuse / 1e6,
        rate_ls / 1e6,
        rate_spread / 1e6,
        rate_cpu / 1e6,
        rate_serial / 1e6,
        rate_r2 / rate_cpu,
        root_diff,
        root_diff_xs,
        n_conv,
        n_sys)
    return (
        n = N,
        n_sys = n_sys,
        rate_r2 = rate_r2,
        rate_soa = rate_soa,
        rate_soa_xs = rate_soa_xs,
        rate_counts = rate_counts,
        rate_reuse = rate_reuse,
        rate_ls = rate_ls,
        rate_spread = rate_spread,
        rate_cpu = rate_cpu,
        rate_serial = rate_serial,
        root_diff = root_diff,
        root_diff_xs = root_diff_xs,
        spread_histogram = hist,
        spread_codes = codes
    )
end

# The line after the table that gives the histogram and the return codes of the spread run of
# `row`.
function spread_line(row)
    hist = join(("$k: $c" for (k, c) in row.spread_histogram), ", ")
    codes = join(("$c $k" for (c, k) in row.spread_codes), ", ")
    return "spread (N_sys=$(row.n_sys), n=$(row.n)): iterations => systems $hist; codes $codes"
end

function run_tables(io, dev, nsys_list, n_list)
    print_header(io, "R2 batched throughput in Float32 (scripts/r2_throughput.jl)", dev)
    println(
        io, "| device | N_sys | n | R2 Newton AoS | R2 Newton SoA | R2 Newton SoA x, S | ",
        "R2 Newton counts-only | R2 reuse=4 | R2 Backtracking | R2 Newton spread | ",
        "CPU R1 threaded | CPU R1 one thread | R2 AoS / CPU threaded | ",
        "SoA-AoS root difference | SoA x, S-AoS root difference | Backtracking converged |")
    println(io, "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    rows = NamedTuple[]
    crossovers = String[]
    for n_sys in nsys_list
        rows_n = NamedTuple[]
        for n in n_list
            push!(rows_n, measure_row(Val(n), n_sys, dev.name, dev.array; io))
        end
        # R4 crossover n where R2 Newton throughput drops below CPU threaded R1 loop, printed
        # after the table so that its rows stay one Markdown table
        crossover = findfirst(r -> r.rate_r2 < r.rate_cpu, rows_n)
        push!(crossovers,
            crossover === nothing ?
            "R4 crossover (N_sys=$n_sys): none in n=$(n_list) (R2 >= CPU-thr across all tested n)" :
            "R4 crossover (N_sys=$n_sys): n=$(rows_n[crossover].n)")
        append!(rows, rows_n)
    end
    println(io)
    foreach(l -> println(io, l), crossovers)
    println(io)
    foreach(r -> println(io, spread_line(r)), rows)
    return rows
end

function main(args = ARGS; io::IO = stdout)
    dev = select_device(length(args) >= 1 ? args[1] : "cpu"; io)
    dev === nothing && return nothing
    nsys_list = length(args) >= 2 ? parse.(Int, split(args[2], ',')) : 10 .^ (3:7)
    n_list = length(args) >= 3 ? parse.(Int, split(args[3], ',')) : [2, 4, 8, 12, 16]
    return Base.invokelatest(run_tables, io, dev, nsys_list, n_list)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
