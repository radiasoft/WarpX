/* Copyright 2024 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Roelof Groenewald (TAE Technologies)
 *
 * License: BSD-3-Clause-LBNL
 */
/*
 * This file was copied and edited from PoissonSolver.H in the same directory.
 */
#ifndef ABLASTR_EFFECTIVE_POTENTIAL_POISSON_SOLVER_H
#define ABLASTR_EFFECTIVE_POTENTIAL_POISSON_SOLVER_H

#include <ablastr/constant.H>
#include <ablastr/profiler/ProfilerWrapper.H>
#include <ablastr/utils/Communication.H>
#include <ablastr/utils/TextMsg.H>
#include <ablastr/warn_manager/WarnManager.H>
#include <ablastr/math/fft/AnyFFT.H>
#include <ablastr/fields/Interpolate.H>
#include "PoissonSolver.H"

#if defined(WARPX_USE_FFT) && defined(WARPX_DIM_3D)
#include <ablastr/fields/IntegratedGreenFunctionSolver.H>
#endif

#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_BLassert.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Config.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_FabArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuControl.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IndexType.H>
#include <AMReX_IntVect.H>
#include <AMReX_LO_BCTYPES.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFInterp_C.H>
#include <AMReX_MLMG.H>
#include <AMReX_MLLinOp.H>
#include <AMReX_MLNodeLaplacian.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Parser.H>
#include <AMReX_REAL.H>
#include <AMReX_SPACE.H>
#include <AMReX_Vector.H>
#include <AMReX_MLEBNodeFDLaplacian.H>
#ifdef AMREX_USE_EB
#   include <AMReX_EBFabFactory.H>
#endif

#include <array>
#include <optional>


namespace ablastr::fields {

/** Coefficients of div(sigma grad phi) for an effective potential that acts along z only
 *
 * Returns a cell-centered MultiFab with one component per direction: 1 for the directions across z and `sigma` for z.
 * In RZ, amrex::MLNodeLaplacian solves the equation multiplied by r, so all components carry the radius of the cell center.
 *
 * \param[in] sigma cell-centered dielectric (1 + chi), one component
 * \param[in] geom geometry of the level
 */
inline amrex::MultiFab
makeSigmaAlongZ (amrex::MultiFab const & sigma, [[maybe_unused]] amrex::Geometry const & geom)
{
    amrex::MultiFab directional_sigma(sigma.boxArray(), sigma.DistributionMap(), AMREX_SPACEDIM, 0);
    constexpr int iz = AMREX_SPACEDIM - 1;
#ifdef WARPX_DIM_RZ
    ABLASTR_ALWAYS_ASSERT_WITH_MESSAGE( geom.ProbLo(0) == 0.,
        "The effective potential along z only needs a radial domain that starts at r = 0");
    amrex::Real const dr = geom.CellSize(0);
#endif
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( amrex::MFIter mfi(directional_sigma, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        amrex::Array4<amrex::Real> const & out = directional_sigma.array(mfi);
        amrex::Array4<amrex::Real const> const & sigma_arr = sigma.const_array(mfi);
        amrex::ParallelFor(mfi.tilebox(), AMREX_SPACEDIM,
            [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
                using namespace amrex::literals;
                amrex::Real value = (n == iz) ? sigma_arr(i, j, k) : 1._rt;
#ifdef WARPX_DIM_RZ
                value *= (static_cast<amrex::Real>(i) + 0.5_rt)*dr;
#endif
                out(i, j, k, n) = value;
            });
    }
    return directional_sigma;
}

/** Right-hand side of the RZ equation multiplied by r, as amrex::MLNodeLaplacian expects it
 *
 * The weight of node i is the integral of r times its linear shape function, over dr: r_i, and dr/3 on the axis
 * (where the operator counts the mirrored half as well).
 *
 * \param[out] out nodal right-hand side times r
 * \param[in] in nodal right-hand side
 * \param[in] geom geometry of the level
 */
inline void
multiplyByNodalRadius (amrex::MultiFab & out, amrex::MultiFab const & in, amrex::Geometry const & geom)
{
    amrex::Real const dr = geom.CellSize(0);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( amrex::MFIter mfi(out, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        amrex::Array4<amrex::Real> const & out_arr = out.array(mfi);
        amrex::Array4<amrex::Real const> const & in_arr = in.const_array(mfi);
        amrex::ParallelFor(mfi.tilebox(),
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                using namespace amrex::literals;
                amrex::Real const radius = (i == 0) ? dr/3._rt : static_cast<amrex::Real>(i)*dr;
                out_arr(i, j, k) = radius*in_arr(i, j, k);
            });
    }
}


/** Compute the potential `phi` by solving the Poisson equation with a modifed dielectric function
 *
 * Uses `rho` as a source. This uses the AMReX solver.
 *
 * More specifically, this solves the equation
 * \f[
 *   \nabla \cdot \sigma \nabla \phi = - \rho/\epsilon_0
 * \f]
 *
 * \tparam T_PostPhiCalculationFunctor a calculation per level directly after phi was calculated
 * \tparam T_BoundaryHandler handler for boundary conditions, for example @see ElectrostaticSolver::PoissonBoundaryHandler
 * \tparam T_FArrayBoxFactory usually nothing or an amrex::EBFArrayBoxFactory (EB ONLY)
 * \param[in] rho The charge density a given species
 * \param[out] phi The potential to be computed by this function
 * \param[in] sigma The matrix representing the mass operator used to lower the local plasma frequency
 * \param[in] relative_tolerance The relative convergence threshold for the MLMG solver
 * \param[in] absolute_tolerance The absolute convergence threshold for the MLMG solver
 * \param[in] max_iters The maximum number of iterations allowed for the MLMG solver
 * \param[in] verbosity The verbosity setting for the MLMG solver
 * \param[in] geom the geometry per level (e.g., from AmrMesh)
 * \param[in] dmap the distribution mapping per level (e.g., from AmrMesh)
 * \param[in] grids the grids per level (e.g., from AmrMesh)
 * \param[in] grid_type grid type (e.g., collocated, staggered, hybrid)
 * \param[in] is_solver_igf_on_lev0 boolean to select the Poisson solver: 1 for FFT on level 0 & Multigrid on other levels, 0 for Multigrid on all levels
 * \param[in] eb_enabled whether embedded boundaries are enabled
 * \param[in] do_single_precision_comms perform communications in single precision
 * \param[in] rel_ref_ratio mesh refinement ratio between levels (default: 1)
 * \param[in] post_phi_calculation perform a calculation per level directly after phi was calculated; required for embedded boundaries (default: none)
 * \param[in] boundary_handler a handler for boundary conditions, for example @see ElectrostaticSolver::PoissonBoundaryHandler
 * \param[in] current_time the current time; required for embedded boundaries (default: none)
 * \param[in] eb_farray_box_factory a factory for field data, @see amrex::EBFArrayBoxFactory; required for embedded boundaries (default: none)
 * \param[in] along_z_only if true, sigma multiplies only the z derivative (the other directions keep the vacuum operator); not available with embedded boundaries (default: false)
 */
template<
    typename T_PostPhiCalculationFunctor = std::nullopt_t,
    typename T_BoundaryHandler = std::nullopt_t,
    typename T_FArrayBoxFactory = void
>
void
computeEffectivePotentialPhi (
    ablastr::fields::MultiLevelScalarField const& rho,
    ablastr::fields::MultiLevelScalarField const& phi,
    amrex::MultiFab const & sigma,
    amrex::Real relative_tolerance,
    amrex::Real absolute_tolerance,
    int max_iters,
    int verbosity,
    amrex::Vector<amrex::Geometry> const& geom,
    amrex::Vector<amrex::DistributionMapping> const& dmap,
    amrex::Vector<amrex::BoxArray> const& grids,
    [[maybe_unused]] utils::enums::GridType grid_type,
    bool is_solver_igf_on_lev0,
    bool eb_enabled = false,
    bool do_single_precision_comms = false,
    std::optional<amrex::Vector<amrex::IntVect> > rel_ref_ratio = std::nullopt,
    [[maybe_unused]] T_PostPhiCalculationFunctor post_phi_calculation = std::nullopt,
    [[maybe_unused]] T_BoundaryHandler const& boundary_handler = std::nullopt,
    [[maybe_unused]] std::optional<amrex::Real const> current_time = std::nullopt, // only used for EB
    [[maybe_unused]] const std::optional<amrex::Vector<T_FArrayBoxFactory const *> >& eb_farray_box_factory = std::nullopt, // only used for EB
    bool along_z_only = false
) {
    using namespace amrex::literals;

    ABLASTR_PROFILE("computeEffectivePotentialPhi");

    if (!rel_ref_ratio.has_value()) {
        ABLASTR_ALWAYS_ASSERT_WITH_MESSAGE(rho.size() == 1u,
                                           "rel_ref_ratio must be set if mesh-refinement is used");
        rel_ref_ratio = amrex::Vector<amrex::IntVect>{{amrex::IntVect(AMREX_D_DECL(1, 1, 1))}};
    }

#if !defined(AMREX_USE_EB)
    ABLASTR_ALWAYS_ASSERT_WITH_MESSAGE(!eb_enabled,
                                       "Embedded boundary solve requested but not compiled in");
#endif
    if (eb_enabled && std::is_same_v<void, T_FArrayBoxFactory>) {
        throw std::runtime_error("EB requested by eb_farray_box_factory not provided!");
    }

    ABLASTR_ALWAYS_ASSERT_WITH_MESSAGE( !is_solver_igf_on_lev0,
        "FFT solver cannot be used with effective potential Poisson solve");

#ifdef WARPX_DIM_RZ
        constexpr bool is_rz = true;
#else
        constexpr bool is_rz = false;
#endif

    ABLASTR_ALWAYS_ASSERT_WITH_MESSAGE( !(along_z_only && eb_enabled),
        "The effective potential along z only is not available with embedded boundaries");
#if (AMREX_SPACEDIM == 1)
    ABLASTR_ALWAYS_ASSERT_WITH_MESSAGE( !along_z_only,
        "The effective potential along z only needs a 2D, RZ or 3D geometry");
#endif

    auto const finest_level = static_cast<int>(rho.size() - 1);

    const amrex::LPInfo info;

    for (int lev=0; lev<=finest_level; lev++) {

        // Use the Multigrid (MLMG) solver but first scale rho appropriately
        using namespace ablastr::constant::SI;
        rho[lev]->mult(-1._rt/epsilon_0);

        // Right-hand side given to the solver: rho itself, unless it needs a radial weight
        amrex::MultiFab * rhs = rho[lev];
        amrex::MultiFab weighted_rhs;

        std::unique_ptr<amrex::MLNodeLinOp> linop;
        // In the presence of EB or RZ the EB enabled linear solver is used
        if (eb_enabled)
        {
#if defined(AMREX_USE_EB)
            auto linop_nodelap = std::make_unique<amrex::MLEBNodeFDLaplacian>();
            linop_nodelap->define(
                amrex::Vector<amrex::Geometry>{geom[lev]},
                amrex::Vector<amrex::BoxArray>{grids[lev]},
                amrex::Vector<amrex::DistributionMapping>{dmap[lev]},
                info,
                amrex::Vector<amrex::EBFArrayBoxFactory const*>{eb_farray_box_factory.value()[lev]}
            );
            if constexpr (!std::is_same_v<T_BoundaryHandler, std::nullopt_t>) {
                // if the EB potential only depends on time, the potential can be passed
                // as a float instead of a callable
                if (boundary_handler.phi_EB_only_t) {
                    linop_nodelap->setEBDirichlet(boundary_handler.potential_eb_t(current_time.value()));
                } else {
                    linop_nodelap->setEBDirichlet(boundary_handler.getPhiEB(current_time.value()));
                }
            }
            if (is_rz) {
                linop_nodelap->setRZ(true);
            }
            linop_nodelap->setSigma(lev, sigma);
            linop = std::move(linop_nodelap);
#endif
        }
        else if (along_z_only)
        {
            // Only MLNodeLaplacian takes a different variable coefficient in each direction
            auto linop_nodelap = std::make_unique<amrex::MLNodeLaplacian>();
            linop_nodelap->define(
                amrex::Vector<amrex::Geometry>{geom[lev]},
                amrex::Vector<amrex::BoxArray>{grids[lev]},
                amrex::Vector<amrex::DistributionMapping>{dmap[lev]},
                info
            );
#if (AMREX_SPACEDIM == 2)
            // WarpX's RZ geometry is Cartesian for AMReX: ask for the cylindrical terms explicitly
            linop_nodelap->setRZCorrection(is_rz);
#endif
            // The RAP strategy, AMReX's default in builds with embedded boundaries, would use the
            // first component of sigma for all directions
            linop_nodelap->setCoarseningStrategy(amrex::MLNodeLinOp::CoarseningStrategy::Sigma);
            amrex::MultiFab const directional_sigma = makeSigmaAlongZ(sigma, geom[lev]);
            linop_nodelap->setSigma(lev, directional_sigma);
            linop = std::move(linop_nodelap);
            if (is_rz) {
                weighted_rhs.define(rho[lev]->boxArray(), rho[lev]->DistributionMap(), 1, 0);
                multiplyByNodalRadius(weighted_rhs, *rho[lev], geom[lev]);
                rhs = &weighted_rhs;
            }
        }
        else if (is_rz)
        {
            auto linop_nodelap = std::make_unique<amrex::MLEBNodeFDLaplacian>();
            linop_nodelap->define(
                amrex::Vector<amrex::Geometry>{geom[lev]},
                amrex::Vector<amrex::BoxArray>{grids[lev]},
                amrex::Vector<amrex::DistributionMapping>{dmap[lev]},
                info
            );
            linop_nodelap->setRZ(true);
            linop_nodelap->setSigma(lev, sigma);
            linop = std::move(linop_nodelap);
        }
        else
        {
            auto linop_nodelap = std::make_unique<amrex::MLNodeLaplacian>();
            linop_nodelap->define(
                amrex::Vector<amrex::Geometry>{geom[lev]},
                amrex::Vector<amrex::BoxArray>{grids[lev]},
                amrex::Vector<amrex::DistributionMapping>{dmap[lev]},
                info
            );
            linop_nodelap->setSigma(lev, sigma);
            linop = std::move(linop_nodelap);
        }

        // Set domain boundary conditions
        if constexpr (std::is_same_v<T_BoundaryHandler, std::nullopt_t>) {
            amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM> const lobc = {AMREX_D_DECL(
                amrex::LinOpBCType::Dirichlet,
                amrex::LinOpBCType::Dirichlet,
                amrex::LinOpBCType::Dirichlet
            )};
            amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM> const hibc = lobc;
            linop->setDomainBC(lobc, hibc);
        } else {
            linop->setDomainBC(boundary_handler.lobc, boundary_handler.hibc);
        }

        // Solve the Poisson equation
        amrex::MLMG mlmg(*linop); // actual solver defined here
        mlmg.setVerbose(verbosity);
        mlmg.setMaxIter(max_iters);
        if (along_z_only) {
            // The strong coupling along z makes point smoothing slow to converge: smooth more in each cycle.
            // AMReX does two sweeps per smoother call on CPUs and one on GPUs.
#ifdef AMREX_USE_GPU
            constexpr int num_smooth = 8;
#else
            constexpr int num_smooth = 4;
#endif
            mlmg.setPreSmooth(num_smooth);
            mlmg.setPostSmooth(num_smooth);
        }
        mlmg.setConvergenceNormType(amrex::MLMGNormType::greater);
        mlmg.setNoGpuSync(true);

        const int ng = int(grid_type == utils::enums::GridType::Collocated); // ghost cells
        if (ng) {
            // In this case, computeE needs to use ghost nodes data. So we
            // ask MLMG to fill BC for us after it solves the problem.
            mlmg.setFinalFillBC(true);
        }

        // Solve Poisson equation at lev
        mlmg.solve( {phi[lev]}, {rhs},
                    relative_tolerance, absolute_tolerance );

        // needed for solving the levels by levels:
        // - coarser level is initial guess for finer level
        // - coarser level provides boundary values for finer level patch
        // Interpolation from phi[lev] to phi[lev+1]
        // (This provides both the boundary conditions and initial guess for phi[lev+1])
        if (lev < finest_level) {
            const amrex::IntVect& refratio = rel_ref_ratio.value()[lev];
            const int ncomp = linop->getNComp();
            interpolatePhiBetweenLevels(phi[lev],
                                        phi[lev+1],
                                        geom[lev],
                                        do_single_precision_comms,
                                        refratio,
                                        ncomp,
                                        ng);
        }

        // Run additional operations, such as calculation of the E field for embedded boundaries
        if constexpr (!std::is_same_v<T_PostPhiCalculationFunctor, std::nullopt_t>) {
            if (post_phi_calculation.has_value()) {
                post_phi_calculation.value()(mlmg, lev);
            }
        }
        rho[lev]->mult(-epsilon_0);  // Multiply rho by epsilon again
    } // loop over lev(els)
}

} // namespace ablastr::fields

#endif // ABLASTR_EFFECTIVE_POTENTIAL_POISSON_SOLVER_H
