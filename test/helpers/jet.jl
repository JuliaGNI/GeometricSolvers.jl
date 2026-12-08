# On a Julia it does not support, JET loads empty stubs that throw (issue #8). JET 0.12 says so in
# `JET_AVAILABLE`; JET 0.9 and 0.10 name the same flag `JET_LOADABLE`.

using JET: JET
using Test: @test_skip

const JET_WORKS = isdefined(JET, :JET_AVAILABLE) ? JET.JET_AVAILABLE : JET.JET_LOADABLE

"""
    @jet ex

Run the JET assertions in `ex` where JET works. Elsewhere `ex` is not expanded, and one skipped
test is recorded in its place.
"""
macro jet(ex)
    JET_WORKS && return esc(ex)
    return :(@test_skip "JET does not load on Julia $(VERSION)")  # issue #8
end
