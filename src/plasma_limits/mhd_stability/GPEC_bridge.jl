# Julia side of GPEC_interface.py: one ideal MHD run of GPEC from in-memory arrays.
module GPECBridge

using GeneralizedPerturbedEquilibrium, LinearAlgebra, Logging
const GPEC = GeneralizedPerturbedEquilibrium

# Keeps the texts of warnings and errors; @info and @debug are dropped.
struct WarningLog <: AbstractLogger
    messages::Vector{String}
end
Logging.min_enabled_level(::WarningLog) = Logging.Warn
Logging.shouldlog(::WarningLog, args...) = true
Logging.catch_exceptions(::WarningLog) = false
Logging.handle_message(logger::WarningLog, level, message, args...; kwargs...) =
    push!(logger.messages, string(message))

"""A NamedTuple of the keywords; juliacall converts the values of a Python dict given as `**d`."""
namedtuple(; kw...) = NamedTuple(kw)

"""An IMAS dd with one equilibrium time slice, filled from the dict of `_gpec_inputs`."""
function make_dd(inputs)
    dd = GPEC.IMASdd.dd()
    dd.global_time = 0.0
    dd.equilibrium.time = [0.0]
    resize!(dd.equilibrium.time_slice, 1)
    eqt = dd.equilibrium.time_slice[1]
    eqt.time = 0.0
    eqt.global_quantities.psi_axis = inputs.psi_axis
    eqt.global_quantities.psi_boundary = inputs.psi_boundary
    eqt.global_quantities.ip = inputs.ip
    eqt.profiles_1d.psi = Vector{Float64}(inputs.psi_1d)
    eqt.profiles_1d.f = Vector{Float64}(inputs.f)
    eqt.profiles_1d.pressure = Vector{Float64}(inputs.pressure)
    eqt.profiles_1d.q = Vector{Float64}(inputs.q)
    resize!(eqt.profiles_2d, 1)
    p2 = eqt.profiles_2d[1]
    p2.grid_type.index = 1
    p2.grid_type.name = "rectangular"
    p2.grid.dim1 = Vector{Float64}(inputs.R)
    p2.grid.dim2 = Vector{Float64}(inputs.Z)
    p2.psi = Matrix{Float64}(inputs.psi)
    return dd
end

antisymmetry(a) = norm(a - a') / max(norm(a + a'), eps())

"""The diagnostics of the least stable free-boundary mode, with the names of the GPECResult fields."""
function diagnostics(result)
    free = result.free_boundary
    i = argmin(real.(free.et))
    energy = free.et[i]
    return (delta_W=real(energy), delta_W_imag=imag(energy),
        beta_N=result.equil.params.betan, q0=result.equil.params.q0,
        internal_crossings=result.diagnostics === nothing ? -1 : result.diagnostics.nzero,
        imag_energy_fraction=abs(imag(energy)) / max(abs(free.ep[i]) + abs(free.ev[i]), eps()),
        plasma_asymmetry=antisymmetry(free.wp), vacuum_asymmetry=antisymmetry(free.wv),
        psi_N_start=result.psilow, psi_N_end=result.psilim,
        radial_nodes=length(result.equil.profiles.xs), poloidal_modes=result.mpert)
end

function solve_ideal(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction)
    equilibrium = GPEC.PlasmaEquilibrium(make_dd(inputs); equilibrium_kw...)
    wall = standoff_fraction === nothing ? nothing : GPEC.Vacuum.ConformalWall(; standoff_fraction)
    problem = GPEC.ForceBalanceProblem(equilibrium; wall, force_balance_kw...)
    integrator = algorithm == "Riccati" ? GPEC.Riccati(; integrator_kw...) : GPEC.Forward(; integrator_kw...)
    return diagnostics(GPEC.solve(problem, integrator; verbose=false))
end

"""
    evaluate(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction)

One run; standoff_fraction `nothing` means no wall. Returns `(diagnostics, error, warnings)`:
on a Julia exception, diagnostics is `nothing` and error is the error text with its backtrace.
"""
function evaluate(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction)
    logger = WarningLog(String[])
    try
        result = with_logger(logger) do
            solve_ideal(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction)
        end
        return (result, nothing, logger.messages)
    catch exception
        exception isa InterruptException && rethrow()
        return (nothing, sprint(showerror, exception, catch_backtrace()), logger.messages)
    end
end

end
