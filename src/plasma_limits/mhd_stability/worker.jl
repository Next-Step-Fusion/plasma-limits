using GeneralizedPerturbedEquilibrium, JSON, LinearAlgebra, Logging
import GeneralizedPerturbedEquilibrium as GPEC

BLAS.set_num_threads(1)
const CHECKOUT = realpath(joinpath(@__DIR__, "../../../dependencies/GPEC"))
const PIN = strip(read(joinpath(@__DIR__, "GPEC_COMMIT"), String))
realpath(dirname(dirname(pathof(GPEC)))) == CHECKOUT || error("Julia loaded GPEC outside dependencies/GPEC")
strip(read(`git -C $CHECKOUT rev-parse HEAD`, String)) == PIN || error("GPEC checkout differs from the pinned commit")
isempty(strip(read(`git -C $CHECKOUT status --porcelain --untracked-files=no`, String))) || error("Pinned GPEC has tracked modifications")

struct WarningLog <: AbstractLogger
    messages::Vector{String}
end
Logging.min_enabled_level(::WarningLog) = Logging.Warn
Logging.shouldlog(::WarningLog, args...) = true
Logging.catch_exceptions(::WarningLog) = false
Logging.handle_message(logger::WarningLog, level, message, args...; kwargs...) = push!(logger.messages, string(message))

keywords(table) = (; (Symbol(k) => v for (k, v) in table)...)

function evaluate(request)
    state, settings = request["state"], request["settings"]
    E = GPEC.Equilibrium
    config = E.EquilibriumConfig(; keywords(settings["equilibrium"])...)
    r, z, knots = Float64.(state["R"]), Float64.(state["Z"]), Float64.(state["psi_n"])
    flux = permutedims(reduce(hcat, (Float64.(row) for row in state["psi"])))
    span = state["psi_boundary"] - state["psi_axis"]
    flux = (state["psi_boundary"] .- flux) .* sign(span)
    profiles = hcat(abs.(state["F"]), max.(state["pressure"] .* E.mu0, 0.0), state["q"], sqrt.(knots))
    ingest = E.DirectIngest(knots, profiles, r, z, flux, first(r), last(r), first(z), last(z), abs(span), Int(sign(state["F"][end])), Int(sign(state["Ip"])))
    equilibrium = E.PlasmaEquilibrium(config, E.build_direct_from_ingest(config, ingest))
    wall = settings["wall"] == "none" ? nothing : GPEC.Vacuum.ConformalWall(; standoff_fraction=settings["standoff_fraction"])
    problem = GPEC.ForceBalanceProblem(equilibrium; wall, keywords(settings["force_balance"])...)
    algorithm = settings["algorithm"] == "Forward" ? GPEC.Forward : GPEC.Riccati
    result = GPEC.solve(problem, algorithm(; keywords(settings["integration"])...); verbose=false)
    free = result.free_boundary
    index = argmin(real.(free.et))
    energy = free.et[index]
    anti(a) = norm(a - a') / max(norm(a + a'), eps())
    return Dict(
        "beta_n" => result.equil.params.betan, "q0" => result.equil.params.q0,
        "delta_w" => real(energy), "delta_w_imag" => imag(energy),
        "imaginary_energy_fraction" => abs(imag(energy)) / max(abs(free.ep[index]) + abs(free.ev[index]), eps()),
        "plasma_asymmetry" => anti(free.wp), "vacuum_asymmetry" => anti(free.wv),
        "internal_crossings" => result.diagnostics === nothing ? -1 : result.diagnostics.nzero,
        "psi_start" => result.psilow, "psi_end" => result.psilim,
        "radial_nodes" => length(result.equil.profiles.xs), "poloidal_modes" => result.mpert
    )
end

println(
    JSON.json(
        Dict(
            "status" => "ready",
            "provenance" => Dict(
                "gpec_commit" => PIN, "gpec_source" => CHECKOUT, "julia_version" => string(VERSION),
                "julia_threads" => Threads.nthreads(), "blas_threads" => BLAS.get_num_threads())
        )
    )
)
flush(stdout)
for line in eachline(stdin)
    messages = String[]
    response = try
        diagnostics = redirect_stdout(stderr) do
            with_logger(WarningLog(messages)) do
                evaluate(JSON.parse(line))
            end
        end
        Dict("status" => "completed", "diagnostics" => diagnostics, "warnings" => messages)
    catch exception
        exception isa InterruptException && rethrow()
        Dict("status" => "failed", "error" => sprint(showerror, exception, catch_backtrace()), "warnings" => messages)
    end
    println(JSON.json(response))
    flush(stdout)
    GC.gc()
end
