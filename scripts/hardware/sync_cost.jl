# One R3 Newton step split into host synchronisations and arithmetic, with the count of each.
#
# Usage, from the root of the repository:
#   julia --startup-file=no --project=<env> scripts/hardware/sync_cost.jl [device] [n,…] [reps] [warmup]
#
# `device` is `cpu` (the default), `jlarray`, `metal` or `cuda`; `n,…` is a comma-separated list of
# sizes, `64,256,1024` by default; `reps` is the number of timed repetitions, 5 by default, after
# `warmup` untimed ones, 3 by default. `<env>` is an environment that holds GeometricSolvers,
# KernelAbstractions and the device package, as for `ka_lu_large.jl`. A device that is not present
# prints one line and no rows. Each figure is one run: a table for the survey repeats the run five
# times, each in a fresh process, and reports the best and the median of the five.
#
# The problem is `F(x) = A x + sin.(x) / 10 - b` in `Float32`, with `A = randn(n, n) / √n + 2I` and
# `b` such that a random `x⋆` is its root, and its analytic Jacobian `A + Diagonal(cos.(x) / 10)`.
# The step is one `step!!` of `Newton()`, adapted to `Float32` with `ToReal` as `solve` adapts it:
# `LUFactorization`, the `Static` full step, no refinement and no regularisation, from a start
# `x⋆ + 0.1 randn(n)`.
#
# The script times the step as one call, and its phases one by one, each a call of the functions
# that `step!!` calls, in its order, each followed by a device synchronisation. A repetition times
# both, the step first in odd repetitions and the phases first in even ones, so that a drift of
# the machine over the run reaches both alike:
#
# | phase | calls |
# |:--|:--|
# | jacobian | `jacobian!!` |
# | gradient ratio | `grad_ratio_and_norm`: `rnorm(J)`, `Jᴴ F`, `rnorm(Jᴴ F)` |
# | factorize | `regularize!!`, `factorize!!`, `factor_diagnostics` |
# | direction | `newton_direction`: `ldiv!!`, the sign change, `refine!!` |
# | update | `newton_line`: `rnorm(d)`, `x + d`, the residual, `rnorm(F)`, two copies |
#
# A wait is a point at which the host waits for the device: a reduction whose value the host reads,
# a `synchronize`, or a copy of the factor status to the host. A launch is a device operation whose
# result stays on the device: a kernel of the package, a broadcast, a copy, a matrix-vector product,
# or one call of a vendor library. The launches per phase are those of the source of the step on
# that path, and so are the waits on `metal` and `cuda`. On `jlarray` the script counts the host
# reads of each phase, every copy from the device to the host, in one extra untimed pass of the
# phases; its waits are those reads and the bare `synchronize` calls of the source. On `cpu` the
# step runs on the host, with no waits and no launches. A vendor call that returns a status to the
# host counts as one launch and one wait; any wait inside a vendor solve that returns nothing is not
# counted.
#
# `t_drained` is the median cost of one drained wait, a wait that has to finish queued work:
# `DRAIN_LAUNCHES` launches of a broadcast over `n` entries with a wait after each, less the same
# launches with one wait after the last, over the `DRAIN_LAUNCHES - 1` waits the first has in
# addition. The two are timed alternately, in the order of the step and the phases above. The
# synchronisation time of the step is `waits × t_drained`, and its arithmetic time is the measured
# step less that. `t_wait`, the median time of one wait with no work queued (a `synchronize` and a
# reduction of a one-entry array read by the host), is in the note for comparison: it is the
# floor of a wait, not its cost in a step. The timed step ends with one synchronisation of the
# measurement, and the timed phases with five, none of them in `waits`; the phases are therefore
# not summed into the arithmetic time, and the note says when they do not sum to within 10 % of
# the measured step.

using GeometricSolvers
using GeometricSolvers: Adapt, Newton, NonlinearProblem, ToReal, factorize!!, init_state,
                        residual!!, rnorm, step!!
using KernelAbstractions: KernelAbstractions
using LinearAlgebra
using Printf
using Random: Xoshiro

include(joinpath(@__DIR__, "common.jl"))

const T_SYNC = Float32

# The residual `A x + sin.(x) / 10 - b`, in place, from the parameters `(A, b)`.
struct SyncResidual end

function (::SyncResidual)(r, x, p)
    mul!(r, p.A, x)
    r .+= sin.(x) ./ 10 .- p.b
    return r
end

# Its Jacobian `A + Diagonal(cos.(x) / 10)`, in place.
struct SyncJacobian end

function (::SyncJacobian)(J, x, p)
    copyto!(J, p.A)
    view(J, diagind(J)) .+= cos.(x) ./ 10
    return J
end

# Launches of the residual and of the Jacobian above: `mul!` and one broadcast, and a copy and one
# broadcast.
const RESIDUAL_LAUNCHES = 2
const JACOBIAN_LAUNCHES = 2

function make_problem(dev, n::Int)
    rng = Xoshiro(n)
    A = randn(rng, T_SYNC, n, n) ./ sqrt(T_SYNC(n)) + T_SYNC(2) * I
    x_star = randn(rng, T_SYNC, n)
    b = A * x_star + sin.(x_star) ./ 10
    x0 = x_star + T_SYNC(0.1) * randn(rng, T_SYNC, n)
    p = (A = dev.array(A), b = dev.array(b))
    return NonlinearProblem(SyncResidual(), SyncJacobian()), p, dev.array(x0)
end

# The state, the iterate and the residual at the start of a solve from `x0`, as `solve!!` prepares
# them before its first step.
function start_step(m, prob, x0, p)
    state = init_state(m, prob, x0, p)
    x = copy(x0)
    Fx = residual!!(GeometricSolvers.residual_buffer(state), prob, x, p)
    state = GeometricSolvers.start!!(state, m, prob, x, Fx, p, rnorm(Fx))
    return state, x, Fx
end

seconds() = time_ns() / 1e9

# The phases of `step!!` for this method, each measured by `clock` with a synchronisation after
# it: `seconds` gives the time of each phase, `host_reads` its count of host reads.
function step_phases(m, prob, x0, p, sync; clock = seconds)
    state, x, Fx = start_step(m, prob, x0, p)
    sync()
    G = GeometricSolvers
    times = zeros(5)
    R = real(eltype(x))
    fnorm = R(G.residual_norm(Fx, state.merit, state.fnorm))
    t0 = clock()
    Jmat = G.jacobian!!(state.J, state.jacprep, prob, x, p)
    sync()
    times[1] = clock() - t0
    t0 = clock()
    G.grad_ratio_and_norm(state.d, Jmat, Fx, fnorm)
    sync()
    times[2] = clock() - t0
    t0 = clock()
    Jreg = G.regularize!!(Jmat, m.regularization)
    fac = factorize!!(state.fac, m.linsolve, Jreg)
    G.factor_diagnostics(state.d, fac, Fx, fnorm)
    sync()
    times[3] = clock() - t0
    fac.info == 0 || error("the factorisation of the step returned info = $(fac.info)")
    t0 = clock()
    d, _ = G.newton_direction(m, state, prob, x, Fx, p, fac, Jreg)
    sync()
    times[4] = clock() - t0
    t0 = clock()
    G.newton_line(m, state, prob, x, Fx, p, fac, d, true)
    sync()
    times[5] = clock() - t0
    return times
end

function step_time(m, prob, x0, p, sync)
    state, x, Fx = start_step(m, prob, x0, p)
    sync()
    t0 = seconds()
    _, _, _, info = step!!(state, m, prob, x, Fx, p)
    sync()
    t = seconds() - t0
    info.code == SUCCESS || error("the step returned $(info.code)")
    return t
end

# The launches and the waits of each phase on the path of `fac`: the host (`cpu`), the KA kernels,
# or the vendor library of the device `device`.
function phase_counts(path::Symbol, n::Int, device::AbstractString)
    path === :host && return fill((0, 0), 5)
    # The Jacobian buffer of a `Newton` state on a device array is the factor's own storage, so
    # `factorize!!` copies nothing before it factorises. On both paths `factorize!!` first reads
    # `matrix_exponent`'s maximum of the matrix (`load_factors!`).
    if path === :ka
        # factorize: status fill, ⌈n / KA_LU_BLOCK⌉ panel and ⌈n / KA_LU_BLOCK⌉ - 1 trailing
        # kernels; the maximum, synchronize and status copy.
        # direction: `rhs_exponent`'s maximum and the backsolve's synchronize; copy, permuted
        # forward solve, n - 1 column and one diagonal kernel, sign change.
        fac = (2 * cld(n, GeometricSolvers.KA_LU_BLOCK), 3)
        dir = (n + 3, 2)
    else
        # factorize: the maximum; the library factorisation, whose status the host reads; on
        # Metal also the broadcast of the pivots that MPS returns in a new array into the factor's
        # own (`_mps_lu_finish!` of the Metal extension).
        # direction: `rhs_exponent`'s maximum; copy, the library solve, sign change.
        fac = device == "metal" ? (2, 2) : (1, 2)
        dir = (3, 1)
    end
    return [
        (JACOBIAN_LAUNCHES, 0),
        (1, 2),
        fac,
        dir,
        (1 + RESIDUAL_LAUNCHES + 2, 2)
    ]
end

# The host reads on `JLArray`. Every copy from a `JLArray` to a host `Array` goes through JLArrays'
# `copyto!(::Array, ::Integer, ::JLArray, ::Integer, ::Integer)`: a reduction whose value the host
# reads, `Array`, a scalar read and the status copy. A more specific method counts each copy and
# then calls that one. It is defined only when the script runs on `JLArray`, and only once.
const HOST_READS = Ref(0)
const HOST_READ_COUNTER = Ref(false)

function count_host_reads!(jl::Module)
    HOST_READ_COUNTER[] && return nothing
    JL = jl.JLArray
    @eval function Base.copyto!(
            dest::Array{T}, d::Int, src::$JL{T}, s::Int, n::Int) where {T}
        HOST_READS[] += 1
        return invoke(Base.copyto!, Tuple{Array{T}, Integer, $JL{T}, Integer, Integer},
            dest, d, src, s, n)
    end
    HOST_READ_COUNTER[] = true
    return nothing
end

host_reads() = Float64(HOST_READS[])

# The bare `synchronize` calls of each phase on the KA path, from the source: the factorisation's
# before its status copy, and the backsolve's. The counter does not see them.
const KA_SYNCS = (0, 0, 1, 1, 0)

function factor_path(fac, m, J)
    J isa Array && return :host
    method = which(factorize!!, (typeof(fac), typeof(m.linsolve), typeof(J)))
    return parentmodule(method) === GeometricSolvers ? :ka : :vendor
end

# One wait with no work queued: a synchronisation and a one-entry reduction read by the host.
function wait_time(dev; reps::Int)
    one_entry = dev.array(ones(T_SYNC, 1))
    return time_calls(() -> sum(one_entry), () -> device_sync(one_entry); reps).median
end

# The launches of the drained-wait measurement.
const DRAIN_LAUNCHES = 32

# The time of `DRAIN_LAUNCHES` launches of `launch!`, with a wait after each (`each = true`) or
# one wait after the last.
function drain_run(launch!, sync; each::Bool)
    t0 = time_ns()
    for _ in 1:DRAIN_LAUNCHES
        launch!()
        each && sync()
    end
    each || sync()
    return (time_ns() - t0) / 1e9
end

# `warmup + reps` repetitions of `a()` and `b()`, `a` first in odd repetitions and `b` first in even
# ones, and the values of `a` and of `b` in the last `reps`.
function alternate(a, b; reps::Int, warmup::Int)
    as = Any[]
    bs = Any[]
    for r in 1:(warmup + reps)
        if isodd(r)
            va = a()
            vb = b()
        else
            vb = b()
            va = a()
        end
        r > warmup || continue
        push!(as, va)
        push!(bs, vb)
    end
    return as, bs
end

# The cost of one drained wait at size `n`: the median over `reps` repetitions, after `warmup`, of
# the extra time of a wait after each launch over one wait after the last, per extra wait.
function drained_wait_time(dev, n::Int; reps::Int, warmup::Int)
    v = dev.array(ones(T_SYNC, n))
    # `v` stays at one, so the work of a launch is the same in every repetition
    launch! = () -> (v .= v .* T_SYNC(0.5) .+ T_SYNC(0.5); nothing)
    sync = () -> device_sync(v)
    sync()
    t_each, t_once = alternate(() -> drain_run(launch!, sync; each = true),
        () -> drain_run(launch!, sync; each = false); reps, warmup)
    return sample_median((Float64.(t_each) .- Float64.(t_once)) ./ (DRAIN_LAUNCHES - 1))
end

const PHASES = ("jacobian", "gradient ratio", "factorize", "direction", "update")

ms(t) = @sprintf("%.4f", 1e3 * t)

function measure_size(io, dev, n::Int; reps::Int, warmup::Int)
    # adapted to the real type of the iterate, as `solve` adapts it
    m = Adapt.adapt(ToReal{T_SYNC}(), Newton())
    prob, p, x0 = make_problem(dev, n)
    sync = () -> device_sync(x0)
    state0 = init_state(m, prob, x0, p)
    path = factor_path(state0.fac, m, state0.J)
    counts = phase_counts(path, n, dev.name)
    # on `JLArray`, the waits of each phase are its counted host reads and its bare
    # synchronisations from the source
    counted = dev.name == "jlarray"
    reads = counted ? Int.(step_phases(m, prob, x0, p, sync; clock = host_reads)) : nothing
    if counted
        counts = [(l, r + s) for ((l, _), r, s) in zip(counts, reads, KA_SYNCS)]
    end
    t_wait = path === :host ? 0.0 : wait_time(dev; reps)
    t_drained = path === :host ? 0.0 : drained_wait_time(dev, n; reps, warmup)
    # `warmup` untimed repetitions, then `reps` timed ones, the step and the phases alternating
    steps, phase_list = alternate(() -> step_time(m, prob, x0, p, sync),
        () -> step_phases(m, prob, x0, p, sync); reps, warmup)
    t_step = sample_median(Float64.(steps))
    phases = [sample_median(Float64[pl[k] for pl in phase_list]) for k in 1:5]
    for k in 1:5
        launches, waits = counts[k]
        note = counted ? "$(reads[k]) host reads counted, $(KA_SYNCS[k]) synchronize" : ""
        @printf(io, "| %d | %s | %s | %s | %d | %d | %s |\n", n, path, PHASES[k],
            ms(phases[k]), launches, waits, note)
    end
    waits = sum(last, counts)
    launches = sum(first, counts)
    t_sync = waits * t_drained
    t_arith = t_step - t_sync
    @printf(io, "| %d | %s | step (measured) | %s | | | |\n", n, path, ms(t_step))
    @printf(io,
        "| %d | %s | synchronisations | %s | | %d | t_drained = %s ms, t_wait = %s ms |\n",
        n, path, ms(t_sync), waits, ms(t_drained), ms(t_wait))
    @printf(io, "| %d | %s | arithmetic | %s | %d | | %s |\n", n, path, ms(t_arith),
        launches, phase_note(phases, t_step))
    return (n = n, path = path, phases = phases, step = t_step, t_wait = t_wait,
        t_drained = t_drained, waits = waits, launches = launches, sync = t_sync,
        arithmetic = t_arith, method = m, reads = reads)
end

function run_tables(io, dev, ns, reps, warmup)
    print_header(io,
        "One R3 Newton step in Float32: synchronisations and arithmetic " *
        "(scripts/hardware/sync_cost.jl)",
        dev;
        extra = ["reps" => string(reps), "warmup" => string(warmup),
            "drain launches" => string(DRAIN_LAUNCHES),
            "waits" =>
                dev.name == "jlarray" ? "host reads counted, synchronize from src/" :
                "from src/"])
    println(io, "| n | path | phase | ms (median) | launches (from src/) | waits | note |")
    println(io, "|--:|:--|:--|--:|--:|--:|:--|")
    return [measure_size(io, dev, n; reps, warmup) for n in ns]
end

function main(args = ARGS; io::IO = stdout)
    dev = select_device(length(args) >= 1 ? args[1] : "cpu"; io)
    dev === nothing && return nothing
    ns = length(args) >= 2 ? parse.(Int, split(args[2], ',')) : [64, 256, 1024]
    reps = length(args) >= 3 ? parse(Int, args[3]) : 5
    warmup = length(args) >= 4 ? parse(Int, args[4]) : 3
    reps >= 1 || throw(ArgumentError("reps must be at least 1, got $reps"))
    warmup >= 0 || throw(ArgumentError("warmup must be at least 0, got $warmup"))
    # defined before `run_tables`, so that the latest world it runs in holds the counter
    dev.name == "jlarray" && count_host_reads!(dev.mod)
    return Base.invokelatest(run_tables, io, dev, ns, reps, warmup)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
