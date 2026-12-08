# JET.jl static analysis of this package's own code. See https://github.com/aviatesk/JET.jl.
#
# `target_modules = (GeometricSolvers,)` keeps the reports whose innermost frame is in this
# package; a report raised inside a dependency is not this file's concern. The file fails on any
# report: KernelAbstractions 0.10 defines the launch of a kernel and `synchronize` for every
# backend through KernelInterface, so the analysis finds neither missing where Metal or JLArrays
# is not loaded.

using GeometricSolvers
using JET
using Test

# On a Julia it does not support, JET loads empty stubs that throw. JET 0.12 exports
# `JET_AVAILABLE` to say so; JET 0.9 and 0.10 name the same flag `JET_LOADABLE`.
const JET_WORKS = isdefined(JET, :JET_AVAILABLE) ? JET.JET_AVAILABLE : JET.JET_LOADABLE

@testset "JET report_package" begin
    if JET_WORKS
        result = JET.report_package(GeometricSolvers; target_modules = (GeometricSolvers,),
            toplevel_logger = nothing)
        reports = JET.get_reports(result)
        isempty(reports) || show(result)
        @test isempty(reports)
    else
        @test_skip JET_WORKS  # issue #8
    end
end
