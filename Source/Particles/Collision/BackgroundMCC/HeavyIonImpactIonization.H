/*
 * Final-state sampling for impact ionization by a heavy incident particle (an ion, mass M >> m_e),
 * in the binary-encounter approximation.
 *
 * The incident particle transfers Q = W + I to a target electron (I: ionization energy, W: kinetic
 * energy of the freed electron), with the Rutherford (Thomson) spectrum dsigma/dQ ~ 1/Q^2 for
 * I <= Q <= Q_max, Q_max being the largest transfer to a free electron at rest. The total cross
 * section still comes from the tabulated data; only the final state is sampled here. The incident
 * particle loses Q and keeps its direction (its deflection is at most m_e/M). The electron leaves at
 * the binary-encounter angle to the incident direction, cos^2(theta) = Q/Q_max, with a uniform
 * azimuth.
 *
 * For 2.46 MeV D+ on Ar (I = 15.76 eV): Q_max = 2.68 keV, mean W about 66 eV.
 */
#ifndef WARPX_PARTICLES_COLLISION_HEAVY_ION_IMPACT_IONIZATION_H_
#define WARPX_PARTICLES_COLLISION_HEAVY_ION_IMPACT_IONIZATION_H_

#include "Utils/WarpXConst.H"

#include <AMReX_Algorithm.H>
#include <AMReX_Random.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace HeavyIonImpactIonization
{
    using namespace amrex::literals;

    /** Largest energy (eV) a particle of rest energy mc2_ev and kinetic energy t_ev gives a free
     * electron at rest: 2 m_e c^2 beta^2 gamma^2 / (1 + 2 gamma m_e/M + (m_e/M)^2).
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal maxTransfer (
        amrex::ParticleReal const t_ev,
        amrex::ParticleReal const mc2_ev,
        amrex::ParticleReal const electron_rest_energy_ev) noexcept
    {
        using amrex::ParticleReal;
        const ParticleReal gamma = 1.0_prt + t_ev/mc2_ev;
        const ParticleReal ratio = electron_rest_energy_ev/mc2_ev;
        return 2.0_prt*electron_rest_energy_ev*(gamma*gamma - 1.0_prt)
            / (1.0_prt + 2.0_prt*gamma*ratio + ratio*ratio);
    }

    /** Sample the energy transfer Q (eV) from dsigma/dQ ~ 1/Q^2 on [I, q_max] (inverse CDF).
     * Returns I when q_max <= I.
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal sampleTransfer (
        amrex::ParticleReal const ionization_energy_ev,
        amrex::ParticleReal const q_max,
        amrex::RandomEngine const& engine) noexcept
    {
        using amrex::ParticleReal;
        const ParticleReal I = ionization_energy_ev;
        if (q_max <= I) { return I; }
        const ParticleReal u = amrex::Random(engine);
        const ParticleReal inv_q = 1.0_prt/I - u*(1.0_prt/I - 1.0_prt/q_max);
        return amrex::min(amrex::max(1.0_prt/inv_q, I), q_max);
    }

    /** Binary-encounter polar angle of the freed electron to the incident direction. */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::ParticleReal electronPolarAngle (
        amrex::ParticleReal const q,
        amrex::ParticleReal const q_max) noexcept
    {
        using amrex::ParticleReal;
        if (q_max <= 0.0_prt) { return 0.5_prt*MathConst::pi; }
        return std::acos(amrex::min(std::sqrt(amrex::max(q/q_max, 0.0_prt)), 1.0_prt));
    }
}

#endif // WARPX_PARTICLES_COLLISION_HEAVY_ION_IMPACT_IONIZATION_H_
