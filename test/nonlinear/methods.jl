# `NonlinearMethod`: the public supertype of the nonlinear methods. The set of method types is
# derived from the package's own methods of `init_state`, so a method type that gains an
# `init_state` method and lacks the supertype fails here.

using Test

using GeometricSolvers
using GeometricSolvers: AbstractNonlinearProblem, BlockEliminated, Deflated, PerSystem,
                        Reparametrized, VariableProjection, init_state

@testset "NonlinearMethod is a public abstract type" begin
    @test isabstracttype(NonlinearMethod)
    @test :NonlinearMethod in names(GeometricSolvers)
    # `fieldcount` raises on an abstract type; its list of field types is the definite answer.
    @test isempty(NonlinearMethod.types)
    @test Docs.hasdoc(GeometricSolvers, :NonlinearMethod)
end

@testset "every method type of init_state subtypes NonlinearMethod" begin
    # Other test files add `init_state` methods for their own fixture types, and a worker keeps
    # them across files. One such method, defined here in an anonymous module, makes every run
    # reach the filter on the defining module below.
    fixture = Module()
    Core.eval(fixture, :(import GeometricSolvers))
    Core.eval(fixture, :(struct FixtureStep end))
    Core.eval(fixture,
        :(GeometricSolvers.init_state(m::FixtureStep, prob, x, p) = nothing))

    # The first argument of each `init_state` method of the package is the method: take the bound
    # of a type variable (`m::M … where {M <: T}`), split every `Union` (the combinator list of
    # `composition/implicit.jl`, the `MultisecantMethod` alias), unwrap each member to its type
    # name, and leave out `Any`: the deflated, reparametrized, stationarity and eliminated
    # problems take the method untyped and pass it on to their inner problem.
    derived = Set{Any}()
    for m in methods(init_state)
        m.module === GeometricSolvers || continue
        first_arg = Base.unwrap_unionall(m.sig).parameters[2]
        first_arg isa TypeVar && (first_arg = first_arg.ub)
        for member in Base.uniontypes(first_arg)
            member === Any && continue
            push!(derived, Base.unwrap_unionall(member).name.wrapper)
        end
    end

    @test derived == Set{Any}([Newton, Picard, Additive, Anderson, Broyden, Continuation,
        Fallback, Multiplicative, LeftPreconditioned, RAS, Repeat, Switch])
    @testset "$(nameof(T))" for T in derived
        @test T <: NonlinearMethod
    end
end

@testset "the constructors of a Newton return a NonlinearMethod" begin
    @test GaussNewton() isa NonlinearMethod
    @test QuasiNewton(2) isa NonlinearMethod
end

@testset "the problem transforms are not methods" begin
    @testset "$(nameof(T))" for T in (Deflated, BlockEliminated, VariableProjection,
        Reparametrized, PerSystem)
        @test !(T <: NonlinearMethod)
    end
    @test Deflated <: AbstractNonlinearProblem
end
