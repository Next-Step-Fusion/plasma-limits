# Julia side of GPEC_interface.py: one GPEC run from in-memory arrays.
module GPECBridge

using GeneralizedPerturbedEquilibrium, LinearAlgebra, Logging
const GPEC = GeneralizedPerturbedEquilibrium

const RS_METHOD = :flux  # GPEC's toroidal-flux radius, the radial label of r_s, Δ′ per r_s and Δ_crit

const CROSSING_RECORD = r"^Zero crossing detected at ψ = (\S+)$"

# Range in ψ_N and relative tolerance of check_q. The axis and the edge are left out, because the q of consistent
# equilibria can differ there by more than the tolerance.
const Q_CHECK_RANGE = (0.05, 0.90)
const Q_TOLERANCE = 0.01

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

"""
An IMAS dd with one equilibrium time slice, filled from the dict of `_gpec_inputs`.
GPEC stores `profiles_1d.q` but computes its own q from psi and F.
"""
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

"""
Gives a warning if |q| differs from GPEC's q, which is always positive, by more than `Q_TOLERANCE` in `Q_CHECK_RANGE`.
q is on a uniform ψ_N grid from 0 to 1.
"""
function check_q(equilibrium, q)
    psi_N = range(0.0, 1.0, length(q))
    inside = findall(x -> Q_CHECK_RANGE[1] <= x <= Q_CHECK_RANGE[2], psi_N)
    difference = abs.(q[inside]) ./ equilibrium.profiles.q_spline.(psi_N[inside]) .- 1
    k = argmax(abs.(difference))
    if abs(difference[k]) > Q_TOLERANCE
        percent = (difference[k] > 0 ? "+" : "") * string(round(100difference[k]; digits=1))
        @warn "q differs from GPEC's q by up to $percent % (at psi_N $(round(psi_N[inside[k]]; digits=3))): " *
              "q does not match psi and F"
    end
end

antisymmetry(a) = norm(a - a') / max(norm(a + a'), eps())

# The errors of GPEC's layer code for profiles that it cannot use. Other errors are code errors.
is_data_error(e) = e isa Union{ArgumentError,DomainError}

"""
Δ_crit (`dc_tmp` of GPEC's SLAYER parameters) of each surface of `result`, in the order of `result.surfaces`, from
the dict of `_kinetic_inputs`. It is nothing on all surfaces without kinetic profiles, and nothing with a warning
on a surface where GPEC rejects the profiles (`is_data_error`); other errors are rethrown. The kinetic data is not
attached to the equilibrium.
"""
function delta_crits(result, kinetics, slayer_kw)
    kinetics === nothing && return fill(nothing, length(result.surfaces))
    psi = Vector{Float64}(kinetics.psi)
    profiles = GPEC.Utilities.KineticProfiles(; psi, n_e=Vector{Float64}(kinetics.n_e),
        T_e=Vector{Float64}(kinetics.T_e), T_i=Vector{Float64}(kinetics.T_i),
        omega_E=Vector{Float64}(kinetics.omega_E))
    zeff = GPEC.Utilities.cubic_interp(psi, Vector{Float64}(kinetics.zeff))
    return map(result.surfaces) do s
        try
            only(GPEC.InnerLayer.SLAYER.build_slayer_inputs(result.equil, [s], profiles; slayer_kw...,
                rs_method=RS_METHOD, dc_type=Symbol(slayer_kw.dc_type), zeff)).dc_tmp
        catch exception
            is_data_error(exception) || rethrow()
            @warn "Delta_crit not computed at $(s.m[1])/$(s.n[1]): $(sprint(showerror, exception))"
            nothing
        end
    end
end

"""The diagonal of GPEC's Δ′ matrix (real part), or nothing without a matrix, or with a warning if its size is wrong."""
function delta_primes(result)
    result.delta_prime === nothing && return nothing
    matrix = result.delta_prime.matrix
    n, n_surfaces = size(matrix, 1), length(result.surfaces)
    n == n_surfaces && return real.(diag(matrix))
    @warn "Delta_prime not computed: GPEC gives a Delta' matrix for $n of $n_surfaces rational surfaces"
    return nothing
end

"""
The r_s reference of each surface of `result`, in the order of `result.surfaces`, from the equilibrium only.
r_s: minor radius [m] on the label `RS_METHOD`. factor: K^(2α), which converts the diagonal Δ′ from the ψ_N
reference to r_s, as GPEC's `delta_prime_to_rs_reference`; K = r_s/(dr/dψ_N), α is the Mercier exponent.
"""
function rs_reference(result)
    r_at, dr_dpsi_at = GPEC.InnerLayer.SLAYER.radial_label(result.equil; rs_method=RS_METHOD)
    return map(result.surfaces) do s
        r_s = r_at(s.psifac)
        K = r_s / dr_dpsi_at(s.psifac)
        rg = s.restype
        alpha = sqrt(max(-(rg.E + rg.F + rg.H - 0.25), 0.0))
        return (; r_s, factor=K^(2alpha))
    end
end

"""
One NamedTuple per rational surface of the solved domain, core to edge. r_s: see `rs_reference`.
delta_prime: see `delta_primes` (ψ_N reference); delta_prime_rs: the same Δ′ referenced to r_s; both are nothing
without a matrix. delta_crit: from `delta_crit`, one value or nothing per surface (see `delta_crits`).
delta_eff = delta_prime_rs - delta_crit, or nothing when one of them is nothing.
"""
function rational_surfaces(result, delta_crit)
    delta_prime = delta_primes(result)
    return map(enumerate(result.surfaces), rs_reference(result), delta_crit) do (k, s), reference, dc
        d = delta_prime === nothing ? nothing : delta_prime[k]
        d_rs = d === nothing ? nothing : reference.factor * d
        (m=s.m[1], n=s.n[1], psi_N=s.psifac, q=s.q, r_s=reference.r_s, delta_prime=d, delta_prime_rs=d_rs,
         delta_crit=dc, delta_eff=(d_rs === nothing || dc === nothing) ? nothing : d_rs - dc)
    end
end

"""
The diagnostics of the least stable free-boundary mode, with the names of the GPECResult fields.
`crossing_psi`: ψ_N of the zero crossings that GPEC counted; `delta_crit`: see `delta_crits`.
"""
function diagnostics(result, crossing_psi, delta_crit)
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
        rational_surfaces=rational_surfaces(result, delta_crit),
        imag_energy_fraction=abs(imag(energy)) / max(abs(free.ep[i]) + abs(free.ev[i]), eps()),
        plasma_asymmetry=antisymmetry(free.wp), vacuum_asymmetry=antisymmetry(free.wv),
        psi_N_start=result.psilow, psi_N_end=result.psilim,
        radial_nodes=length(result.equil.profiles.xs), poloidal_modes=result.mpert)
end

function run_once(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction, kinetics,
                  slayer_kw, logger)
    equilibrium = GPEC.PlasmaEquilibrium(make_dd(inputs); equilibrium_kw...)
    check_q(equilibrium, inputs.q)
    wall = standoff_fraction === nothing ? nothing : GPEC.Vacuum.ConformalWall(; standoff_fraction)
    problem = GPEC.ForceBalanceProblem(equilibrium; wall, force_balance_kw...)
    integrator = algorithm == "Riccati" ? GPEC.Riccati(; integrator_kw...) : GPEC.Forward(; integrator_kw...)
    result = GPEC.solve(problem, integrator; verbose=false)
    return diagnostics(result, logger.crossing_psi, delta_crits(result, kinetics, slayer_kw))
end

"""
    evaluate(inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction, kinetics,
             slayer_kw)

One run; standoff_fraction `nothing` means no wall; kinetics `nothing` means no tearing threshold.
Returns `(diagnostics, error, warnings)`: on a Julia exception that `delta_crits` does not catch,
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
