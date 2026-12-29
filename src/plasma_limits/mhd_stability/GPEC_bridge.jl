# Julia side of GPEC_interface.py: one GPEC run from in-memory arrays.
module GPECBridge

using GeneralizedPerturbedEquilibrium, LinearAlgebra, Logging
const GPEC = GeneralizedPerturbedEquilibrium

const CROSSING_RECORD = r"^Zero crossing detected at ψ = (\S+)$"

# Keeps the texts of warnings and errors, and the ψ_N of each zero crossing that GPEC counts
# (its @info record). Other @info and @debug records are dropped.
struct RunLog <: AbstractLogger
    messages::Vector{String}
    crossing_psi::Vector{Float64}
end
RunLog() = RunLog(String[], Float64[])
Logging.min_enabled_level(::RunLog) = Logging.Info
Logging.shouldlog(::RunLog, args...) = true
Logging.catch_exceptions(::RunLog) = false
function Logging.handle_message(logger::RunLog, level, message, args...; kwargs...)
    text = string(message)
    if level >= Logging.Warn
        push!(logger.messages, text)
    elseif (crossing = match(CROSSING_RECORD, text)) !== nothing
        push!(logger.crossing_psi, parse(Float64, crossing[1]))
    end
end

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

"""
The SLAYER parameters of each surface of `result`, in the order of `result.surfaces`, from the dict of
`_kinetic_inputs`; nothing without kinetic profiles, or with a warning if GPEC cannot compute them.
A MethodError or UndefVarError (a call that does not match GPEC) is rethrown.
The kinetic data is not attached to the equilibrium.
"""
function slayer_parameters(result, kinetics, slayer_kw)
    kinetics === nothing && return nothing
    try
        psi = Vector{Float64}(kinetics.psi)
        profiles = GPEC.Utilities.KineticProfiles(; psi, n_e=Vector{Float64}(kinetics.n_e),
            T_e=Vector{Float64}(kinetics.T_e), T_i=Vector{Float64}(kinetics.T_i),
            omega_E=Vector{Float64}(kinetics.omega_E))
        return GPEC.InnerLayer.SLAYER.build_slayer_inputs(result.equil, result.surfaces, profiles; slayer_kw...,
            dc_type=Symbol(slayer_kw.dc_type), zeff=GPEC.Utilities.cubic_interp(psi, Vector{Float64}(kinetics.zeff)))
    catch exception
        exception isa Union{InterruptException,MethodError,UndefVarError} && rethrow()  # a code error stays an error
        @warn "Delta_crit not computed: $(sprint(showerror, exception))"
        return nothing
    end
end

entry(v, k) = v === nothing ? nothing : v[k]

"""
One NamedTuple per rational surface of the solved domain, core to edge. delta_prime: real diagonal of
GPEC's Δ′ matrix (ψ_N reference), or nothing when GPEC gives no matrix or its size differs from the surface list.
With the SLAYER parameters `params`: delta_prime_rs (the same diagonal referenced to r_s, by GPEC's
conversion), delta_crit (`dc_tmp`) and delta_eff = delta_prime_rs - delta_crit; else nothing.
"""
function rational_surfaces(result, params)
    surfaces = result.surfaces
    dp = result.delta_prime
    matrix = (dp === nothing || size(dp.matrix, 1) != length(surfaces)) ? nothing : dp.matrix
    d = matrix === nothing ? nothing : real.(diag(matrix))
    d_rs = (matrix === nothing || params === nothing) ? nothing :
           real.(diag(GPEC.Tearing.delta_prime_to_rs_reference(matrix, params)))
    dc = params === nothing ? nothing : [p.dc_tmp for p in params]
    eff = (d_rs === nothing || dc === nothing) ? nothing : d_rs .- dc
    return [(m=s.m[1], n=s.n[1], psi_N=s.psifac, q=s.q, delta_prime=entry(d, k), delta_prime_rs=entry(d_rs, k),
             delta_crit=entry(dc, k), delta_eff=entry(eff, k))
            for (k, s) in enumerate(surfaces)]
end

"""
The diagnostics of the least stable free-boundary mode, with the names of the GPECResult fields.
`crossing_psi`: ψ_N of the zero crossings that GPEC counted; `params`: see `rational_surfaces`.
"""
function diagnostics(result, crossing_psi, params)
    free = result.free_boundary
    i = argmin(real.(free.et))
    energy = free.et[i]
    power = abs2.(free.wt[:, i])
    k = argmax(power)
    return (delta_W=real(energy), delta_W_imag=imag(energy),
        delta_W_plasma=real(free.ep[i]), delta_W_vacuum=real(free.ev[i]),
        mode_m=result.mlow + k - 1, mode_m_share=power[k] / sum(power),
        beta_N=result.equil.params.betan, q0=result.equil.params.q0,
        internal_crossings=result.diagnostics === nothing ? -1 : result.diagnostics.nzero,
        crossing_psi_N=crossing_psi, crossing_q=result.equil.profiles.q_spline.(crossing_psi),
        rational_surfaces=rational_surfaces(result, params),
        imag_energy_fraction=abs(imag(energy)) / max(abs(free.ep[i]) + abs(free.ev[i]), eps()),
        plasma_asymmetry=antisymmetry(free.wp), vacuum_asymmetry=antisymmetry(free.wv),
        psi_N_start=result.psilow, psi_N_end=result.psilim,
        radial_nodes=length(result.equil.profiles.xs), poloidal_modes=result.mpert)
end

function run_once(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction, kinetics,
                  slayer_kw, logger)
    equilibrium = GPEC.PlasmaEquilibrium(make_dd(inputs); equilibrium_kw...)
    wall = standoff_fraction === nothing ? nothing : GPEC.Vacuum.ConformalWall(; standoff_fraction)
    problem = GPEC.ForceBalanceProblem(equilibrium; wall, force_balance_kw...)
    integrator = algorithm == "Riccati" ? GPEC.Riccati(; integrator_kw...) : GPEC.Forward(; integrator_kw...)
    result = GPEC.solve(problem, integrator; verbose=false)
    return diagnostics(result, logger.crossing_psi, slayer_parameters(result, kinetics, slayer_kw))
end

"""
    evaluate(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction, kinetics,
             slayer_kw)

One run; standoff_fraction `nothing` means no wall; kinetics `nothing` means no tearing threshold.
Returns `(diagnostics, error, warnings)`: on a Julia exception outside the SLAYER step (see `slayer_parameters`),
diagnostics is `nothing` and error is the error text with its backtrace.
"""
function evaluate(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction, kinetics,
                  slayer_kw)
    logger = RunLog()
    try
        result = with_logger(logger) do
            run_once(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction, kinetics,
                     slayer_kw, logger)
        end
        return (result, nothing, logger.messages)
    catch exception
        exception isa InterruptException && rethrow()
        return (nothing, sprint(showerror, exception, catch_backtrace()), logger.messages)
    end
end

end
