//! @file TemperatureSearch.cpp

// This file is part of Cantera. See License.txt in the top-level directory or
// at https://cantera.org/license.txt for license and copyright information.

#include "cantera/equil/TemperatureSearch.h"
#include "cantera/thermo/ThermoPhase.h"
#include "cantera/base/global.h"

namespace Cantera
{

namespace {

//! Relative size of the temperature interval where the change in the specified property
//! is considered to be a discontinuity
const double TransitionWidth = 1e-9;

//! Number of steps to take using the secant method before switching to bisection
const int MaxSecantSteps = 20;

//! Size of the interval next to a range where the solver fails that is not searched,
//! relative to the temperature
const double SkippedWidth = 0.01;

//! Number of consecutive temperatures where the solver can fail before giving up
const int MaxFailures = 10;

//! Relative tolerance for the temperature of a phase transition. Allows for the
//! tolerances used by the solvers to decide whether a phase is stable.
const double TransitionTempTol = 1e-4;

//! Relative tolerance for the temperature of a phase transition that occurs at the
//! temperature limit of the thermo data for a phase. Allows for differences between
//! this limit and the temperature where the phases are in equilibrium.
const double DataLimitTempTol = 5e-3;

}

TemperatureSearch::TemperatureSearch(MultiPhase& mix, int XY, double target,
                                     double rtol)
    : m_mix(mix)
    , m_XY(XY)
    , m_target(target)
    , m_rtol(rtol)
{
    if (XY != HP && XY != UP && XY != SP) {
        throw CanteraError("TemperatureSearch::TemperatureSearch",
                           "Unsupported property pair: {}", XY);
    }
    setBounds(0.5 * mix.minTemp(), 2.0 * mix.maxTemp());
    for (size_t p = 0; p < mix.nPhases(); p++) {
        if (mix.phase(p).nSpecies() > 1) {
            continue;
        }
        // Phases with elements that are not part of the mixture can not be formed
        size_t k = mix.speciesIndex(0, p);
        bool possible = true;
        for (size_t m = 0; m < mix.nElements(); m++) {
            if (mix.elementName(m) != "E" && mix.nAtoms(k, m) > 0
                && mix.elementMoles(m) <= 0.0) {
                possible = false;
            }
        }
        if (possible) {
            // Stop just inside the limits, as two phases can have the same Gibbs energy
            // there
            m_lowerLimits.push_back(mix.phase(p).minTemp() * (1 + 1e-6));
            m_upperLimits.push_back(mix.phase(p).maxTemp() * (1 - 1e-6));
        }
    }
}

void TemperatureSearch::setBounds(double Tlow, double Thigh)
{
    m_low.T = std::min(Tlow, m_mix.temperature());
    m_high.T = std::max(Thigh, m_mix.temperature());
    m_Tmin = m_low.T;
    m_Tmax = m_high.T;
}

double TemperatureSearch::value() const
{
    switch (m_XY) {
    case HP:
        return m_mix.enthalpy();
    case UP:
        return m_mix.IntEnergy();
    default:
        return m_mix.entropy();
    }
}

double TemperatureSearch::slope() const
{
    return (m_XY == SP) ? m_mix.cp() / m_mix.temperature() : m_mix.cp();
}

double TemperatureSearch::error() const
{
    // The lower limit applies to phases where the property and its slope are both zero
    double scale = std::max({fabs(m_target), fabs(slope()), 1e-6});
    return fabs(m_target - value()) / scale;
}

double TemperatureSearch::update()
{
    m_failures = 0;
    if (error() < m_rtol) {
        m_converged = true;
        return 0.0;
    }

    double T = m_mix.temperature();
    double diff = value() - m_target;
    Bound& bound = (diff < 0) ? m_low : m_high;
    Bound& other = (diff < 0) ? m_high : m_low;
    if (bound.found && other.found) {
        m_steps++;
        if (m_lastBound == &bound) {
            // Illinois method: reduce the weight of a bound that is not changing
            other.diff *= 0.5;
        }
    }
    m_lastBound = &bound;
    bound.found = true;
    bound.T = T;
    bound.diff = diff;
    bound.moles.resize(m_mix.nSpecies());
    m_mix.getMoles(bound.moles);

    double width = m_high.T - m_low.T;
    double Tnew;
    if (!other.found) {
        double dT = -diff / slope();
        if (slope() <= 0) {
            // Possible when extrapolating thermo data. Take the largest allowed step
            dT = (diff < 0) ? m_high.T - T : m_low.T - T;
        }
        if (diff < 0 ? T > m_Tnear : T < m_Tnear) {
            m_hasFailedRange = false; // This state is on the other side of the range
        }
        Tnew = avoidFailedRange(limitedStep(dT));
    } else if (width < TransitionWidth * T) {
        processDiscontinuity();
        return 0.0;
    } else if (m_steps > MaxSecantSteps) {
        // Bisection converges faster if the property is discontinuous and the target is
        // close to the value on one side
        Tnew = 0.5 * (m_low.T + m_high.T);
    } else {
        Tnew = m_low.T - m_low.diff * width / (m_high.diff - m_low.diff);
    }
    if (m_discarded && other.found) {
        // Use the more stable state as the initial estimate, since the solver was
        // previously unable to find it starting from the other one
        double Gother = gibbs(Tnew, other.moles);
        double Gbound = gibbs(Tnew, bound.moles);
        m_mix.setMoles(Gother < Gbound ? other.moles : bound.moles);
    }
    m_mix.setTemperature(Tnew);
    return Tnew - T;
}

void TemperatureSearch::processDiscontinuity()
{
    if (m_discarded || boundsInEquilibrium()) {
        m_atTransition = true;
        return;
    }
    double T = m_mix.temperature();
    double Glow = gibbs(T, m_low.moles);
    bool useLow = Glow < gibbs(T, m_high.moles);
    Bound& discard = useLow ? m_high : m_low;
    discard.found = false;
    discard.T = useLow ? m_Tmax : m_Tmin;
    m_mix.setMoles(useLow ? m_low.moles : m_high.moles);
    m_discarded = true;
    m_hasFailedRange = false;
    m_steps = 0;
}

double TemperatureSearch::gibbs(double T, span<const double> moles)
{
    m_mix.setTemperature(T);
    m_mix.setMoles(moles);
    return m_mix.gibbs();
}

bool TemperatureSearch::boundsInEquilibrium()
{
    double T = 0.5 * (m_low.T + m_high.T);
    double rtol = TransitionTempTol;
    for (size_t p = 0; p < m_mix.nPhases(); p++) {
        const ThermoPhase& phase = m_mix.phase(p);
        double dT = std::min(fabs(T - phase.minTemp()), fabs(T - phase.maxTemp()));
        if (phase.nSpecies() == 1 && dT < DataLimitTempTol * T) {
            rtol = DataLimitTempTol;
        }
    }
    double Glow = gibbs(T, m_low.moles);
    double Hlow = m_mix.enthalpy();
    double Ghigh = gibbs(T, m_high.moles);
    double Hhigh = m_mix.enthalpy();
    // Near the temperature Tt of a phase transition, the difference in Gibbs energy is
    // (Hhigh - Hlow) * (1 - T/Tt). The second term accounts for roundoff.
    return fabs(Ghigh - Glow) <= rtol * fabs(Hhigh - Hlow) + 1e-10 * fabs(Glow);
}

double TemperatureSearch::limitedStep(double dT) const
{
    double T = m_mix.temperature();
    double Tnew = T + clip(dT, std::max(-0.2 * T, 0.5 * (m_low.T - T)),
                           std::min(200.0, 0.5 * (m_high.T - T)));
    for (double Tmin : m_lowerLimits) {
        if (T > Tmin && Tnew < Tmin) {
            Tnew = Tmin;
        }
    }
    for (double Tmax : m_upperLimits) {
        if (T < Tmax && Tnew > Tmax) {
            Tnew = Tmax;
        }
    }
    return Tnew;
}

int TemperatureSearch::maxIterations(int maxiter) const
{
    return maxiter + static_cast<int>(m_lowerLimits.size() + m_upperLimits.size());
}

bool TemperatureSearch::stalled() const
{
    return m_failures >= MaxFailures;
}

int TemperatureSearch::solverSteps(int maxsteps) const
{
    return (m_failures > 1) ? std::min(maxsteps, 5000) : maxsteps;
}

void TemperatureSearch::skip()
{
    m_failures++;
    double T = m_mix.temperature();
    if (m_low.found && m_high.found
        && m_high.T - m_low.T < 0.5 * TransitionTempTol * T) {
        // Solvers can fail close to a transition, where both states are nearly stable
        processDiscontinuity();
        return;
    }
    if (m_low.found && m_high.found) {
        // Approach the range where the solver fails from both sides
        double dT = (m_high.T - m_low.T) * std::pow(0.5, 1 + (m_failures + 1) / 2);
        m_mix.setTemperature(m_failures % 2 ? m_high.T - dT : m_low.T + dT);
    } else if (m_low.found || m_high.found) {
        bool up = m_low.found;
        if (!m_hasFailedRange) {
            m_Tnear = m_Tfar = T;
        } else {
            m_Tnear = up ? std::min(m_Tnear, T) : std::max(m_Tnear, T);
            m_Tfar = up ? std::max(m_Tfar, T) : std::min(m_Tfar, T);
        }
        m_hasFailedRange = true;
        m_mix.setTemperature(avoidFailedRange(T));
    } else {
        m_mix.setTemperature(largeStep(T, true));
    }
}

double TemperatureSearch::largeStep(double T, bool up) const
{
    if (up) {
        return std::max(std::min(0.5 * (T + m_high.T), 2 * T), T + 1.0);
    }
    return std::max(0.5 * (T + m_low.T), 0.8 * T);
}

double TemperatureSearch::avoidFailedRange(double Tnew) const
{
    bool up = m_low.found;
    if (!m_hasFailedRange || (up ? Tnew < m_Tnear : Tnew > m_Tnear)) {
        return Tnew;
    }
    double T = up ? m_low.T : m_high.T;
    if (fabs(m_Tnear - T) > SkippedWidth * T) {
        return 0.5 * (T + m_Tnear);
    }
    return largeStep(m_Tfar, up);
}

void TemperatureSearch::setTransitionState()
{
    if (!boundsInEquilibrium()) {
        throw CanteraError("TemperatureSearch::setTransitionState",
            "The equilibrium state is discontinuous at T = {} K, but the states on\n"
            "either side are not in equilibrium with each other. This can occur at\n"
            "the temperature limits of the species thermo data.", m_mix.temperature());
    }

    m_mix.setTemperature(0.5 * (m_low.T + m_high.T));
    m_mix.setMoles(m_low.moles);
    double valueLow = value();
    double Glow = m_mix.gibbs();
    m_mix.setMoles(m_high.moles);
    double valueHigh = value();
    double Ghigh = m_mix.gibbs();
    double fraction = 0.0;
    if (valueHigh != valueLow) {
        fraction = clip((m_target - valueLow) / (valueHigh - valueLow), 0.0, 1.0);
    }
    vector<double> moles(m_mix.nSpecies());
    for (size_t k = 0; k < moles.size(); k++) {
        moles[k] = (1 - fraction) * m_low.moles[k] + fraction * m_high.moles[k];
    }
    m_mix.setMoles(moles);
    double Gmax = (1 - fraction) * Glow + fraction * Ghigh;
    if (m_mix.gibbs() > Gmax + 1e-9 * fabs(Gmax)) {
        // Possible if there are nonideal solutions with different compositions
        throw CanteraError("TemperatureSearch::setTransitionState",
            "The equilibrium state is discontinuous at T = {} K, and a combination of\n"
            "the states on either side is not in equilibrium.", m_mix.temperature());
    }
    // Account for the small change in temperature between the two states
    for (int i = 0; i < 5 && error() > m_rtol && slope() > 0.0; i++) {
        double Tnew = m_mix.temperature() + (m_target - value()) / slope();
        m_mix.setTemperature(clip(Tnew, m_low.T, m_high.T));
    }
    if (error() > std::max(m_rtol, 1e-10)) {
        throw CanteraError("TemperatureSearch::setTransitionState",
            "The properties of a phase are discontinuous at T = {} K, so there is no\n"
            "state that satisfies the constraint.", m_mix.temperature());
    }
}

}
