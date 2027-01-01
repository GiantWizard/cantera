/**
 *  @file vcs_MultiPhaseEquil.cpp
 *    Driver routine for the VCSnonideal equilibrium solver package
 */

// This file is part of Cantera. See License.txt in the top-level directory or
// at https://cantera.org/license.txt for license and copyright information.

#include "cantera/equil/vcs_MultiPhaseEquil.h"
#include "cantera/equil/TemperatureSearch.h"
#include "cantera/equil/vcs_VolPhase.h"
#include "cantera/base/stringUtils.h"
#include "cantera/thermo/speciesThermoTypes.h"
#include "cantera/thermo/IdealSolidSolnPhase.h"
#include "cantera/thermo/IdealMolalSoln.h"

namespace Cantera
{

namespace {

//! Largest value of VCS_SOLVE::excessGibbs() for a state that is accepted as a solution
const double MaxExcessGibbs = 1e-3;

//! Amounts and compositions of all phases. In contrast to MultiPhase::setMoles(), this
//! includes the compositions of phases with zero moles. The solver can leave these in
//! a state where the properties of the phase cannot be evaluated.
struct MixtureComposition
{
    explicit MixtureComposition(const MultiPhase& mix)
        : moleFractions(mix.nSpecies())
    {
        mix.getMoleFractions(moleFractions);
        for (size_t n = 0; n < mix.nPhases(); n++) {
            phaseMoles.push_back(mix.phaseMoles(n));
        }
    }

    void restore(MultiPhase& mix) const
    {
        span<const double> X(moleFractions);
        for (size_t n = 0; n < mix.nPhases(); n++) {
            mix.setPhaseMoleFractions(n, X.subspan(mix.speciesIndex(0, n)));
            mix.setPhaseMoles(n, phaseMoles[n]);
        }
    }

    vector<double> moleFractions;
    vector<double> phaseMoles;
};

} // namespace

vcs_MultiPhaseEquil::vcs_MultiPhaseEquil(MultiPhase* mix, int printLvl) :
    m_mix(mix),
    m_printLvl(printLvl),
    m_vsolve(make_unique<VCS_SOLVE>(mix, 0)) // Replaced in equilibrate_TP()
{
}

int vcs_MultiPhaseEquil::equilibrate_TV(int XY, double xtarget, int estimateEquil,
                                        int printLvl, double err,
                                        int maxsteps, int loglevel)
{
    double Vtarget = m_mix->volume();
    if ((XY != TV) && (XY != HV) && (XY != UV) && (XY != SV)) {
        throw CanteraError("vcs_MultiPhaseEquil::equilibrate_TV",
                           "Wrong XY flag: {}", XY);
    }
    int maxiter = 100;
    int iSuccess = 0;
    if (XY == TV) {
        m_mix->setTemperature(xtarget);
    }
    int strt = estimateEquil;
    double P1 = 0.0;
    double V1 = 0.0;
    double V2 = 0.0;
    double P2 = 0.0;
    double Tlow = 0.5 * m_mix->minTemp();
    double Thigh = 2.0 * m_mix->maxTemp();
    int printLvlSub = std::max(0, printLvl - 1);
    bool failed = false; // Solution at the previous pressure failed
    double bestErr = BigNumber;
    int bestIter = 0;
    for (int n = 0; n < maxiter; n++) {
        double Pnow = m_mix->pressure();

        try {
            // Use a smaller tolerance to solve for the temperature, so that errors in
            // the volume do not prevent convergence of the pressure
            switch (XY) {
            case TV:
                iSuccess = equilibrate_TP(strt, printLvlSub, err, maxsteps, loglevel);
                break;
            case HV:
                iSuccess = equilibrate_HP(xtarget, HP, Tlow, Thigh, strt,
                                          printLvlSub, 0.1 * err, maxsteps, loglevel);
                break;
            case UV:
                iSuccess = equilibrate_HP(xtarget, UP, Tlow, Thigh, strt,
                                          printLvlSub, 0.1 * err, maxsteps, loglevel);
                break;
            case SV:
                iSuccess = equilibrate_SP(xtarget, Tlow, Thigh, strt,
                                          printLvlSub, 0.1 * err, maxsteps, loglevel);
                break;
            default:
                break;
            }
            failed = false;
        } catch (const CanteraError&) {
            // The mixture can be within a discontinuity of the thermo data that does
            // not affect the solution. Continue once from the closest state.
            if (failed) {
                throw;
            }
            failed = true;
        }
        strt = false;
        double Vnow = m_mix->volume();
        if (n == 0) {
            V2 = Vnow;
            P2 = Pnow;
        } else if (n == 1) {
            V1 = Vnow;
            P1 = Pnow;
        } else {
            P2 = P1;
            V2 = V1;
            P1 = Pnow;
            V1 = Vnow;
        }

        double Verr = fabs((Vtarget - Vnow)/Vtarget);
        if (Verr < err && !failed) {
            return iSuccess;
        }
        if (Verr < bestErr) {
            bestErr = Verr;
            bestIter = n;
        } else if (n - bestIter > 20) {
            break; // No progress
        }
        double Pnew;
        // find dV/dP
        if (n > 1) {
            double dVdP = (V2 - V1) / (P2 - P1);
            if (dVdP == 0.0) {
                throw CanteraError("vcs_MultiPhase::equilibrate_TV",
                                   "dVdP == 0.0");
            } else {
                Pnew = Pnow + (Vtarget - Vnow) / dVdP;
                if (Pnew < 0.2 * Pnow) {
                    Pnew = 0.2 * Pnow;
                }
                if (Pnew > 3.0 * Pnow) {
                    Pnew = 3.0 * Pnow;
                }
            }
        } else {
            m_mix->setPressure(Pnow*1.01);
            double dVdP = (m_mix->volume() - Vnow)/(0.01*Pnow);
            Pnew = Pnow + 0.5*(Vtarget - Vnow)/dVdP;
            if (Pnew < 0.5* Pnow) {
                Pnew = 0.5 * Pnow;
            }
            if (Pnew > 1.7 * Pnow) {
                Pnew = 1.7 * Pnow;
            }
        }
        m_mix->setPressure(Pnew);
    }
    throw CanteraError("vcs_MultiPhase::equilibrate_TV",
                       "No convergence for V");
}

int vcs_MultiPhaseEquil::equilibrate_HP(double Htarget, int XY, double Tlow,
    double Thigh, int estimateEquil, int printLvl, double err, int maxsteps,
    int loglevel)
{
    if (XY != HP && XY != UP) {
        throw CanteraError("vcs_MultiPhaseEquil::equilibrate_HP",
                           "Wrong XP", XY);
    }
    return searchTemperature(XY, Htarget, Tlow, Thigh, estimateEquil, printLvl, err,
                             maxsteps, loglevel);
}

int vcs_MultiPhaseEquil::equilibrate_SP(double Starget, double Tlow, double Thigh,
    int estimateEquil, int printLvl, double err, int maxsteps, int loglevel)
{
    return searchTemperature(SP, Starget, Tlow, Thigh, estimateEquil, printLvl, err,
                             maxsteps, loglevel);
}

int vcs_MultiPhaseEquil::searchTemperature(int XY, double target, double Tlow,
    double Thigh, int estimateEquil, int printLvl, double err, int maxsteps,
    int loglevel)
{
    int strt = estimateEquil;
    int printLvlSub = std::max(printLvl - 1, 0);

    if (Tlow <= 0.0) {
        Tlow = 0.5 * m_mix->minTemp();
    }
    if (Thigh <= 0.0 || Thigh > 1.0E6) {
        Thigh = 2.0 * m_mix->maxTemp();
    }
    TemperatureSearch search(*m_mix, XY, target, err);
    search.setBounds(Tlow, Thigh);
    int maxiter = search.maxIterations(100);

    bool failed = false;
    for (int n = 0; n < maxiter && !search.finished(); n++) {
        // Changing the temperature can also fail, if a phase does not have a solution
        // for its equation of state
        try {
            if (failed) {
                search.skip();
                if (search.finished() || search.stalled()) {
                    break;
                }
            }
            failed = true;
            int steps = search.solverSteps(maxsteps);
            if (equilibrate_TP(strt, printLvlSub, err, steps, loglevel) != 0) {
                continue;
            }
            strt = 0;
            if (printLvl > 0) {
                plogf("   searchTemperature: It = %d, T = %g, relative error = %g\n",
                      n, m_mix->temperature(), search.error());
            }
            search.update();
            failed = false;
        } catch (const CanteraError&) {
            // Continue with a different temperature
        }
    }
    if (!search.finished()) {
        throw CanteraError("vcs_MultiPhaseEquil::searchTemperature",
                           "No convergence for T");
    }
    if (search.atTransition()) {
        search.setTransitionState();
    }
    if (printLvl > 0) {
        plogf("   searchTemperature: CONVERGENCE: T = %g, relative error = %g\n",
              m_mix->temperature(), search.error());
    }
    return 0;
}

int vcs_MultiPhaseEquil::equilibrate(int XY, int estimateEquil, int printLvl,
                                     double err, int maxsteps, int loglevel)
{
    double xtarget;
    if (XY == TP) {
        return equilibrate_TP(estimateEquil, printLvl, err, maxsteps, loglevel);
    } else if (XY == HP || XY == UP) {
        if (XY == HP) {
            xtarget = m_mix->enthalpy();
        } else {
            xtarget = m_mix->IntEnergy();
        }
        double Tlow = 0.5 * m_mix->minTemp();
        double Thigh = 2.0 * m_mix->maxTemp();
        return equilibrate_HP(xtarget, XY, Tlow, Thigh,
                              estimateEquil, printLvl, err, maxsteps, loglevel);
    } else if (XY == SP) {
        xtarget = m_mix->entropy();
        double Tlow = 0.5 * m_mix->minTemp();
        double Thigh = 2.0 * m_mix->maxTemp();
        return equilibrate_SP(xtarget, Tlow, Thigh,
                              estimateEquil, printLvl, err, maxsteps, loglevel);
    } else if (XY == TV) {
        xtarget = m_mix->temperature();
        return equilibrate_TV(XY, xtarget,
                              estimateEquil, printLvl, err, maxsteps, loglevel);
    } else if (XY == HV) {
        xtarget = m_mix->enthalpy();
        return equilibrate_TV(XY, xtarget,
                              estimateEquil, printLvl, err, maxsteps, loglevel);
    } else if (XY == UV) {
        xtarget = m_mix->IntEnergy();
        return equilibrate_TV(XY, xtarget,
                              estimateEquil, printLvl, err, maxsteps, loglevel);
    } else if (XY == SV) {
        xtarget = m_mix->entropy();
        return equilibrate_TV(XY, xtarget, estimateEquil,
                                  printLvl, err, maxsteps, loglevel);
    } else {
        throw CanteraError("vcs_MultiPhaseEquil::equilibrate",
                           "Unsupported Option");
    }
}

int vcs_MultiPhaseEquil::equilibrate_TP(int estimateEquil, int printLvl, double err,
                                        int maxsteps, int loglevel)
{
    m_printLvl = printLvl;

    // Check obvious bounds on the temperature and pressure NOTE, we may want to
    // do more here with the real bounds given by the ThermoPhase objects.
    if (m_mix->temperature() <= 0.0) {
        throw CanteraError("vcs_MultiPhaseEquil::equilibrate_TP",
                           "Temperature less than zero on input");
    }
    if (m_mix->pressure() <= 0.0) {
        throw CanteraError("vcs_MultiPhaseEquil::equilibrate_TP",
                           "Pressure less than zero on input");
    }

    //! Call the thermo Program
    int ip1 = m_printLvl;
    int ipr = std::max(0, m_printLvl-1);
    if (m_printLvl >= 3) {
        ip1 = m_printLvl - 2;
    } else {
        ip1 = 0;
    }

    // An initial state that contains excluded phases is far from equilibrium, so always
    // calculate an estimate in this case.
    for (size_t iph = 0; iph < m_mix->nPhases(); iph++) {
        if (m_mix->phaseMoles(iph) > 0.0 && m_vsolve->excludedByTemperature(iph)) {
            estimateEquil = -1;
        }
    }

    // The solver typically takes fewer than 100 steps, but it can also converge slowly,
    // or repeat the same steps because of an unsuitable initial estimate. Use a limited
    // number of steps first, and the specified number only if all attempts fail.
    vector<pair<int, int>> attempts;
    int otherEstimate = (estimateEquil == -1) ? 0 : -1;
    for (int steps : {std::min(maxsteps, 1000), maxsteps}) {
        attempts.emplace_back(estimateEquil, steps);
        attempts.emplace_back(otherEstimate, steps);
    }

    const MixtureComposition initial(*m_mix);
    unique_ptr<MixtureComposition> best;
    double Gbest = BigNumber;
    double excess = 0.0;
    std::exception_ptr error;
    for (size_t n = 0; n < attempts.size(); n++) {
        auto [estimate, steps] = attempts[n];
        if (n == 2 && (best || maxsteps <= 1000)) {
            break;
        }
        initial.restore(*m_mix);
        // Use a new solver for each attempt, since it retains its previous state
        m_vsolve = make_unique<VCS_SOLVE>(m_mix, printLvl);
        m_vsolve->m_doEstimateEquil = estimate;
        error = nullptr;
        try {
            if (m_vsolve->solve_TP(ipr, ip1, steps) != 0) {
                continue;
            }
        } catch (const CanteraError&) {
            error = std::current_exception();
            continue;
        }
        if (!best || m_vsolve->totalGibbs() < Gbest) {
            best = make_unique<MixtureComposition>(*m_mix);
            Gbest = m_vsolve->totalGibbs();
            excess = m_vsolve->excessGibbs();
        }
        if (m_vsolve->atEquilibrium()) {
            break;
        }
    }
    if (best && excess > MaxExcessGibbs) {
        initial.restore(*m_mix);
        throw CanteraError("vcs_MultiPhaseEquil::equilibrate_TP",
            "The solver stopped at a state that is not at equilibrium\n"
            "(T = {} K, P = {} Pa).", m_mix->temperature(), m_mix->pressure());
    }

    // The solver does not necessarily conserve elements when it fails
    int iSuccess = best ? 0 : -1;
    (best ? *best : initial).restore(*m_mix);
    if (!best && error) {
        std::rethrow_exception(error);
    }

    if (printLvl > 0) {
        vector<double> mu(m_mix->nSpecies());
        m_mix->getChemPotentials(mu);
        plogf("\n Results from vcs:\n");
        if (iSuccess != 0) {
            plogf("\nVCS FAILED TO CONVERGE!\n");
        }
        plogf("\n");
        plogf("Temperature = %g Kelvin\n", m_vsolve->m_temperature);
        plogf("Pressure    = %g Pa\n", m_vsolve->m_pressurePA);
        plogf("\n");
        plogf("----------------------------------------"
              "---------------------\n");
        plogf(" Name             Mole_Number(kmol)");
        plogf("  Mole_Fraction     Chem_Potential (J/kmol)\n");
        plogf("--------------------------------------------------"
              "-----------\n");
        for (size_t i = 0; i < m_mix->nSpecies(); i++) {
            plogf("%-12s", m_mix->speciesName(i));
            if (m_vsolve->m_speciesUnknownType[i] == VCS_SPECIES_TYPE_INTERFACIALVOLTAGE) {
                plogf("  %15.3e %15.3e  ", 0.0, m_mix->moleFraction(i));
                plogf("%15.3e\n", mu[i]);
            } else {
                plogf("  %15.3e   %15.3e  ", m_mix->speciesMoles(i), m_mix->moleFraction(i));
                if (m_mix->speciesMoles(i) <= 0.0) {
                    size_t iph = m_vsolve->m_phaseID[i];
                    vcs_VolPhase* VPhase = m_vsolve->m_VolPhaseList[iph].get();
                    if (VPhase->nSpecies() > 1) {
                        plogf("     -1.000e+300\n");
                    } else {
                        plogf("%15.3e\n", mu[i]);
                    }
                } else {
                    plogf("%15.3e\n", mu[i]);
                }
            }
        }
        plogf("------------------------------------------"
              "-------------------\n");
    }
    return iSuccess;
}

}
