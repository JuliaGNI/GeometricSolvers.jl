# Generate dark and light animated WebP figures for the GeometricSolvers.jl README:
#   Rosenbrock nonlinear system solved with DogLeg trust-region vs Newton + Backtracking.
#
# Run from the repository root using the scripts environment, with `img2webp` on PATH:
#
#   julia --startup-file=no --project=scripts -e 'using Pkg; Pkg.instantiate()'
#   julia --startup-file=no --project=scripts scripts/readme_animations.jl --results-dir results
#
# Pass `--keyframes-only` to render static keyframe PNGs without encoding animations.

using CairoMakie
using CairoMakie: Point2f, RGBf, RGBAf
using GeometricSolvers
using LinearAlgebra: norm
using StaticArrays: SVector

struct ThemeSpec
    name::String
    bg::RGBf
    panel_bg::RGBf
    border::RGBf
    grid::RGBAf
    text::RGBf
    subtext::RGBf
    contour_line::RGBAf
    geo_color::RGBf
    geo_glow::RGBAf
    base_color::RGBf
    base_glow::RGBAf
    star_core::RGBf
    star_glow::RGBAf
end

const DARK_THEME = ThemeSpec(
    "dark",
    RGBf(0.051, 0.067, 0.090),        # #0D1117 GitHub Dark
    RGBf(0.075, 0.098, 0.133),        # #131922 elevated slate
    RGBf(0.165, 0.208, 0.275),        # #2A3546 card border
    RGBAf(1.0, 1.0, 1.0, 0.065),
    RGBf(0.902, 0.929, 0.953),        # #E6EDF3 primary text
    RGBf(0.580, 0.635, 0.714),        # #94A2B6 muted text
    RGBAf(0.65, 0.74, 0.86, 0.24),
    RGBf(0.220, 0.741, 0.973),        # #38BDF8 sky cyan (DogLeg)
    RGBAf(0.220, 0.741, 0.973, 0.30),
    RGBf(0.984, 0.573, 0.235),        # #FB923C coral-amber (Newton + Backtracking)
    RGBAf(0.984, 0.573, 0.235, 0.28),
    RGBf(0.996, 0.878, 0.278),        # #FEE047 star core
    RGBAf(0.980, 0.749, 0.141, 0.26)
)

const LIGHT_THEME = ThemeSpec(
    "light",
    RGBf(1.0, 1.0, 1.0),              # #FFFFFF GitHub Light
    RGBf(0.973, 0.980, 0.988),        # #F8FAFC slate-50
    RGBf(0.847, 0.878, 0.914),        # #D8E0E9 card border
    RGBAf(0.05, 0.10, 0.20, 0.065),
    RGBf(0.059, 0.090, 0.165),        # #0F172A slate text
    RGBf(0.329, 0.392, 0.482),        # #54647B muted text
    RGBAf(0.15, 0.25, 0.40, 0.20),
    RGBf(0.008, 0.518, 0.780),        # #0284C7 ocean blue (DogLeg)
    RGBAf(0.008, 0.518, 0.780, 0.22),
    RGBf(0.918, 0.345, 0.047),        # #EA580C vermilion-orange (Newton + Backtracking)
    RGBAf(0.918, 0.345, 0.047, 0.20),
    RGBf(0.918, 0.600, 0.031),        # #EA9908 golden star
    RGBAf(0.961, 0.620, 0.043, 0.22)
)

function style_axis!(ax::Axis, th::ThemeSpec)
    ax.backgroundcolor = th.panel_bg
    ax.xgridcolor = th.grid
    ax.ygridcolor = th.grid
    ax.xminorgridvisible = false
    ax.yminorgridvisible = false
    ax.topspinecolor = th.border
    ax.bottomspinecolor = th.border
    ax.leftspinecolor = th.border
    ax.rightspinecolor = th.border
    ax.spinewidth = 1.0
    ax.xlabelcolor = th.subtext
    ax.ylabelcolor = th.subtext
    ax.xticklabelcolor = th.subtext
    ax.yticklabelcolor = th.subtext
    ax.xtickcolor = th.border
    ax.ytickcolor = th.border
    ax.titlecolor = th.text
    ax.xlabelsize = 12.5
    ax.ylabelsize = 12.5
    ax.xticklabelsize = 10.5
    ax.yticklabelsize = 10.5
    ax.titlesize = 12.5
    ax.titlegap = 6
    return ax
end

function find_img2webp()
    img2webp = Sys.which("img2webp")
    img2webp === nothing &&
        error("`img2webp` is not on PATH; install `webp` (e.g. `brew install webp` or `apt install webp`)")
    return img2webp
end

function encode_webp(frames_dir::String, out_webp::String; fps::Int = 24,
        hold_ms::Int = 1600, quality::Int = 84)
    img2webp = find_img2webp()
    pngs = sort(filter(f -> endswith(f, ".png"), readdir(frames_dir; join = true)))
    frame_ms = round(Int, 1000 / fps)
    args = String["-loop", "0", "-mixed", "-q", string(quality), "-m", "4"]
    for (i, p) in enumerate(pngs)
        d = (i == length(pngs)) ? hold_ms : frame_ms
        push!(args, "-d", string(d), p)
    end
    out_dir = dirname(abspath(out_webp))
    tmp_webp = tempname(out_dir; cleanup = false) * ".webp"
    push!(args, "-o", tmp_webp)
    errbuf = IOBuffer()
    try
        run(pipeline(Cmd([img2webp; args]); stdout = devnull, stderr = errbuf))
        mv(tmp_webp, out_webp; force = true)
    catch err
        isfile(tmp_webp) && rm(tmp_webp; force = true)
        msg = strip(String(take!(errbuf)))
        isempty(msg) ? rethrow(err) : error("img2webp failed: $msg")
    end
    return filesize(out_webp)
end

# Curved-valley Rosenbrock stationarity system ∇f(x) = 0 with root at (1, 1).
function rosenbrock_grad(x::SVector{2}, p::Real)
    return SVector(
        -2.0 * (1.0 - x[1]) - 4.0 * p * x[1] * (x[2] - x[1]^2),
        2.0 * p * (x[2] - x[1]^2)
    )
end

function trace_method(prob, x0::SVector{2, Float64}, method, p::Float64; max_k::Int = 40)
    xs = SVector{2, Float64}[x0]
    fnorms = Float64[max(norm(rosenbrock_grad(x0, p)), 1e-16)]
    for k in 1:max_k
        opts = Options(Float64;
            max_iterations = k, f_abstol = 1e-15, f_reltol = 0.0,
            x_abstol = 0.0, x_reltol = 0.0, rate_test = false)
        xk, st = solve(prob, x0, method, p; options = opts)
        push!(xs, xk)
        fn = max(norm(rosenbrock_grad(xk, p)), 1e-16)
        push!(fnorms, fn)
        st.code === SUCCESS && break
    end
    return (; xs, fnorms)
end

function compute_solver_data()
    p = 5.0
    prob = NonlinearProblem(rosenbrock_grad)
    x0 = SVector(-1.2, 1.0)
    tr_dl = trace_method(prob, x0, Newton(; globalization = DogLeg()), p; max_k = 40)
    tr_bt = trace_method(prob, x0, Newton(; globalization = Backtracking()), p; max_k = 40)

    x1g = collect(range(-1.55, 1.55; length = 180))
    x2g = collect(range(-0.78, 2.05; length = 180))
    Z = [log10(max(norm(rosenbrock_grad(SVector(x1, x2), p)), 1e-6))
         for x1 in x1g, x2 in x2g]

    return (; p, x0, tr_dl, tr_bt, x1g, x2g, Z)
end

function interp_trace(xs::Vector{SVector{2, Float64}}, s::Float64)
    n = length(xs)
    s <= 0.0 && return xs[1]
    s >= n - 1 && return xs[end]
    k = floor(Int, s) + 1
    α = s - (k - 1)
    return (1 - α) * xs[k] + α * xs[k + 1]
end

function render_solvers(data, th::ThemeSpec, outdir::String;
        nframes::Int = 160, fps::Int = 24, keyframes_only::Bool = false)
    fig = Figure(size = (960, 500), backgroundcolor = th.bg,
        figure_padding = (14, 18, 12, 14))

    iter_str = Observable("iteration k =  0")
    left = fig[1, 1] = GridLayout(; halign = :left)
    Label(left[1, 1], "Nonlinear Globalization on Rosenbrock Valley";
        fontsize = 16.5, font = :bold, color = th.text, halign = :left, tellwidth = false)
    Label(
        left[2, 1], "∇f(x) = 0  (a = 1, b = 5)  •  start x₀ = (−1.2, 1.0)  →  root (1, 1)";
        fontsize = 11.5, color = th.subtext, halign = :left, tellwidth = false)
    rowgap!(left, 1, 2)

    right = fig[1, 2] = GridLayout(; halign = :right)
    leg_elems = [
        [LineElement(color = th.geo_color, linewidth = 2.6),
            MarkerElement(color = th.geo_color, marker = :circle, markersize = 8)],
        [LineElement(color = th.base_color, linewidth = 2.6),
            MarkerElement(color = th.base_color, marker = :circle, markersize = 8)]
    ]
    Legend(right[1, 1], leg_elems, ["Newton + DogLeg", "Newton + Backtracking"];
        orientation = :horizontal, framevisible = false, labelcolor = th.text,
        labelsize = 12.0, patchsize = (22, 12), colgap = 18, halign = :right,
        padding = (0, 0, 0, 0))
    Label(right[2, 1], iter_str;
        fontsize = 11.5, color = th.subtext, halign = :right, tellwidth = false)
    rowgap!(right, 1, 2)

    ax_xy = Axis(fig[2, 1];
        title = "Iterate Path on log₁₀‖F(x)‖₂ Contours",
        xlabel = L"x_1", ylabel = L"x_2",
        limits = ((-1.52, 1.52), (-0.75, 1.92)),
        xticks = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
        yticks = [-0.5, 0.0, 0.5, 1.0, 1.5]
    )
    style_axis!(ax_xy, th)

    contour!(ax_xy, data.x1g, data.x2g, data.Z;
        levels = [-2.0, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        color = th.contour_line, linewidth = 0.95)
    # Parabolic valley floor x₂ = x₁²
    xv = range(-1.4, 1.4; length = 200)
    lines!(ax_xy, xv, xv .^ 2; color = th.contour_line, linestyle = :dash, linewidth = 1.0)
    # Root marker at (1, 1)
    scatter!(ax_xy, [1.0], [1.0]; color = th.star_glow, markersize = 26)
    scatter!(ax_xy, [1.0], [1.0]; color = th.star_core, marker = :star5, markersize = 13)

    max_iters = max(length(data.tr_dl.xs), length(data.tr_bt.xs)) - 1
    ax_res = Axis(fig[2, 2];
        title = "Residual Norm  ‖F(xₖ)‖₂",
        xlabel = "Iteration k", ylabel = L"\|F(x_k)\|_2",
        yscale = log10,
        limits = ((0.0, max_iters + 1.0), (1e-16, 1e3)),
        yticks = ([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e2],
            [L"10^{-15}", L"10^{-12}", L"10^{-9}",
                L"10^{-6}", L"10^{-3}", L"10^{0}", L"10^{2}"])
    )
    style_axis!(ax_res, th)
    hlines!(
        ax_res, [eps(Float64)]; color = th.contour_line, linestyle = :dot, linewidth = 1.0)
    text!(ax_res, 22.5, 5e-15; text = "machine precision (~10⁻¹⁶)",
        color = th.subtext, fontsize = 9.5, align = (:center, :bottom))

    colsize!(fig.layout, 1, Relative(0.52))
    colsize!(fig.layout, 2, Relative(0.48))
    rowsize!(fig.layout, 1, Auto())
    rowgap!(fig.layout, 1, 10)
    colgap!(fig.layout, 1, 16)

    dl_path = Observable(Point2f[Point2f(data.x0[1], data.x0[2])])
    bt_path = Observable(Point2f[Point2f(data.x0[1], data.x0[2])])
    dl_pts = Observable(Point2f[Point2f(data.x0[1], data.x0[2])])
    bt_pts = Observable(Point2f[Point2f(data.x0[1], data.x0[2])])
    dl_head = Observable(Point2f[Point2f(data.x0[1], data.x0[2])])
    bt_head = Observable(Point2f[Point2f(data.x0[1], data.x0[2])])

    dl_k = Observable(Float64[0.0])
    dl_f = Observable(Float64[data.tr_dl.fnorms[1]])
    bt_k = Observable(Float64[0.0])
    bt_f = Observable(Float64[data.tr_bt.fnorms[1]])

    lines!(ax_xy, bt_path; color = th.base_color, linewidth = 2.4)
    lines!(ax_xy, dl_path; color = th.geo_color, linewidth = 2.6)
    scatter!(ax_xy, bt_pts; color = th.base_color, markersize = 5.5)
    scatter!(ax_xy, dl_pts; color = th.geo_color, markersize = 5.5)
    scatter!(ax_xy, bt_head; color = th.base_glow, markersize = 20)
    scatter!(ax_xy, bt_head; color = th.base_color, markersize = 9.0,
        strokecolor = th.bg, strokewidth = 1.1)
    scatter!(ax_xy, dl_head; color = th.geo_glow, markersize = 20)
    scatter!(ax_xy, dl_head; color = th.geo_color, markersize = 9.0,
        strokecolor = th.bg, strokewidth = 1.1)

    lines!(ax_res, bt_k, bt_f; color = th.base_color, linewidth = 2.2)
    scatter!(ax_res, bt_k, bt_f; color = th.base_color, markersize = 6.5,
        strokecolor = th.bg, strokewidth = 0.8)
    lines!(ax_res, dl_k, dl_f; color = th.geo_color, linewidth = 2.4)
    scatter!(ax_res, dl_k, dl_f; color = th.geo_color, markersize = 6.5,
        strokecolor = th.bg, strokewidth = 0.8)

    function update_frame!(frac::Float64)
        s = frac * max_iters
        k_disp = round(Int, s)
        iter_str[] = "iteration k = $(lpad(string(k_disp), 2))"

        # DogLeg
        k_dl = min(floor(Int, s), length(data.tr_dl.xs) - 1)
        p_dl = interp_trace(data.tr_dl.xs, s)
        pts_dl = [Point2f(x[1], x[2]) for x in data.tr_dl.xs[1:(k_dl + 1)]]
        dl_pts[] = pts_dl
        dl_path[] = vcat(pts_dl, [Point2f(p_dl[1], p_dl[2])])
        dl_head[] = [Point2f(p_dl[1], p_dl[2])]
        dl_k[] = Float64.(0:k_dl)
        dl_f[] = data.tr_dl.fnorms[1:(k_dl + 1)]

        # Backtracking
        k_bt = min(floor(Int, s), length(data.tr_bt.xs) - 1)
        p_bt = interp_trace(data.tr_bt.xs, s)
        pts_bt = [Point2f(x[1], x[2]) for x in data.tr_bt.xs[1:(k_bt + 1)]]
        bt_pts[] = pts_bt
        bt_path[] = vcat(pts_bt, [Point2f(p_bt[1], p_bt[2])])
        bt_head[] = [Point2f(p_bt[1], p_bt[2])]
        bt_k[] = Float64.(0:k_bt)
        bt_f[] = data.tr_bt.fnorms[1:(k_bt + 1)]
    end

    if keyframes_only
        update_frame!(1.0)
        out_png = joinpath(outdir, "nonlinear_solvers_$(th.name)_keyframe.png")
        save(out_png, fig; px_per_unit = 1.5)
        return out_png
    end

    out_webp = joinpath(outdir, "nonlinear_solvers_$(th.name).webp")
    mktempdir() do fdir
        for fi in 1:nframes
            update_frame!((fi - 1) / (nframes - 1))
            save(joinpath(fdir, "frame_$(lpad(fi, 4, '0')).png"), fig; px_per_unit = 1.25)
        end
        encode_webp(fdir, out_webp; fps = fps, hold_ms = 1600, quality = 84)
    end
    return out_webp
end

function parse_args(args::Vector{String})
    results_dir = joinpath(pwd(), "results")
    keyframes_only = false
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--results-dir"
            i < length(args) || error("--results-dir requires a path argument")
            val = args[i + 1]
            (isempty(val) || startswith(val, "-")) &&
                error("--results-dir requires a path argument")
            results_dir = val
            i += 2
        elseif startswith(arg, "--results-dir=")
            val = String(split(arg, "="; limit = 2)[2])
            isempty(val) && error("--results-dir requires a path argument")
            results_dir = val
            i += 1
        elseif arg == "--keyframes-only"
            keyframes_only = true
            i += 1
        else
            error("unknown argument: $arg")
        end
    end
    return (; results_dir, keyframes_only)
end

function main(args::Vector{String} = ARGS)
    opts = parse_args(args)
    opts.keyframes_only || find_img2webp()
    mkpath(opts.results_dir)
    data = compute_solver_data()
    outputs = String[]
    for th in (DARK_THEME, LIGHT_THEME)
        push!(outputs, render_solvers(data, th, opts.results_dir;
            keyframes_only = opts.keyframes_only))
    end
    return outputs
end

if abspath(PROGRAM_FILE) == @__FILE__
    for path in main()
        println("Wrote ", path, " (", round(filesize(path) / 1024; digits = 1), " KiB)")
    end
end
