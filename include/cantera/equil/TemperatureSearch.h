//! @file TemperatureSearch.h

// This file is part of Cantera. See License.txt in the top-level directory or
// at https://cantera.org/license.txt for license and copyright information.

#ifndef CT_TEMPERATURESEARCH_H
#define CT_TEMPERATURESEARCH_H

#include "MultiPhase.h"

namespace Cantera
{

//! Iteration for the temperature where the equilibrium state of a mixture at constant
//! pressure has a specified enthalpy, internal energy, or entropy.
/**
 * Used by the multiphase equilibrium solvers, which calculate the equilibrium state at
 * each temperature chosen by this class. Usage:
 *
 * @code
 * TemperatureSearch search(mix, HP, mix.enthalpy(), rtol);
 * while (!search.finished()) {
 *     // equilibrate `mix` at constant T and P
 *     search.update();
 * }
 * @endcode
 *
 * The specified property is assumed to increase with temperature, but can be
 * discontinuous at a phase transition such as melting. If the target value lies within
 * the discontinuity, there is a range of equilibrium states at the transition
 * temperature, which differ in the amount of each phase. In this case, the states
 * found on either side of the transition are combined to match the target value. This
 * combination is also an equilibrium state, since both states have the same Gibbs
 * energy and the Gibbs energy is usually a convex function of the species moles. An
 * exception is thrown if the combination has a higher Gibbs energy, which is possible
 * for nonideal solutions whose compositions change discontinuously. If the
 * thermo data for one of the phases end at a slightly different temperature, this limit
 * is used as the transition temperature, and the equality is approximate. If the Gibbs
 * energies differ otherwise, the state with the higher value is not an equilibrium
 * state, and the search is continued from the other one.
 *
 * @internal
 * @since New in %Cantera 4.0.
 * @ingroup equilGroup
 */
class TemperatureSearch
{
public:
    /**
     * @param mix  Mixture to be equilibrated. The current temperature is the initial
     *     guess.
     * @param XY  Property pair held constant; one of HP, UP, or SP
     * @param target  Value for the enthalpy [J], internal energy [J], or entropy [J/K]
     * @param rtol  Relative tolerance for the specified property
     */
    TemperatureSearch(MultiPhase& mix, int XY, double target, double rtol);

    //! Set the limits of the search range [K]
    void setBounds(double Tlow, double Thigh);

    //! Process the equilibrium state at the current temperature. Unless the search is
    //! finished, set the temperature of the mixture to the next value to be evaluated.
    //! @returns the change in temperature [K]
    double update();

    //! Set a new temperature after the equilibrium calculation at the current
    //! temperature failed.
    void skip();

    //! Number of temperatures that can be evaluated, given the number specified by the
    //! user. Adds the stops at the temperature limits of the thermo data, since there
    //! can be many of them without the calculation being far from convergence.
    int maxIterations(int maxiter) const;

    //! `true` if the equilibrium solver failed at too many consecutive temperatures
    bool stalled() const;

    //! Number of solver steps to use at the current temperature, given the number
    //! specified by the user. Limits the time spent in regions where the solver fails.
    int solverSteps(int maxsteps) const;

    //! `true` if the state of the mixture matches the target value, or if the target
    //! value is within a discontinuity. In the latter case, setTransitionState() needs
    //! to be called.
    bool finished() const {
        return m_converged || m_atTransition;
    }

    //! `true` if the target value is within a discontinuity
    bool atTransition() const {
        return m_atTransition;
    }

    //! Set the mixture to the state within a phase transition that matches the target
    //! value.
    /**
     * An exception is thrown if no such state exists. This occurs if the discontinuity
     * is not a phase transition but a result of the temperature limits of the species
     * thermo data, if it occurs within a phase instead of being due to a change in the
     * species moles, or if the combined state is not at equilibrium.
     */
    void setTransitionState();

    //! Current difference from the target value, relative to the larger of the target
    //! value and the change in the property for a temperature change of 1 K.
    double error() const;

private:
    //! Equilibrium state at one end of the interval that contains the solution
    struct Bound
    {
        double T; //!< Temperature [K]
        bool found = false; //!< `true` if the state at this temperature is known
        double diff = 0.0; //!< Difference between the property and its target value
        vector<double> moles; //!< Species moles [kmol]
    };

    //! Current value of the specified property
    double value() const;

    //! Derivative of the specified property with respect to temperature at fixed
    //! composition
    double slope() const;

    //! Get the next temperature when only one bound has been found.
    /**
     * Limits the size of the step, and does not leave the valid temperature range of
     * any single-species phase that can be formed without first evaluating the state at
     * the end of that range. Otherwise, a solution where this phase is only stable
     * close to the limit could be missed, since the phase is excluded from the
     * calculation outside this range.
     *
     * @param dT  Estimated distance to the solution [K]
     */
    double limitedStep(double dT) const;

    //! Modify the next temperature if only one bound is known and the solver failed at
    //! temperatures beyond it. The solution can be located between the bound and the
    //! range where the solver fails, so only continue on the other side of this range
    //! after the remaining interval is small.
    double avoidFailedRange(double Tnew) const;

    //! Temperature used to continue after the solver failed at temperature `T`, in the
    //! direction of higher (`up = true`) or lower temperatures
    double largeStep(double T, bool up) const;

    //! Decide how to continue after finding a discontinuity within the search range.
    /**
     * If the states at both bounds are in equilibrium with each other, this is a phase
     * transition, and the search is finished. Otherwise, the state with the higher
     * Gibbs energy is not an equilibrium state, for example because the solver did not
     * form a gas phase that is stable. In this case, discard this bound once, and
     * continue the search from the other one.
     */
    void processDiscontinuity();

    //! Gibbs energy [J] for the given temperature and species moles. Sets the state of
    //! the mixture.
    double gibbs(double T, span<const double> moles);

    //! Check whether the states at both bounds have the same Gibbs energy, as required
    //! at a phase transition. Modifies the state of the mixture.
    bool boundsInEquilibrium();

    MultiPhase& m_mix;
    int m_XY;
    double m_target;
    double m_rtol;
    Bound m_low; //!< State with a value below the target
    Bound m_high; //!< State with a value above the target
    double m_Tmin; //!< Lower limit of the search range [K]
    double m_Tmax; //!< Upper limit of the search range [K]

    //! Temperatures just above the lower limits of the thermo data for all
    //! single-species phases that can be formed [K]
    vector<double> m_lowerLimits;
    vector<double> m_upperLimits; //!< Same as #m_lowerLimits for the upper limits [K]
    Bound* m_lastBound = nullptr; //!< Bound replaced in the previous step
    int m_steps = 0; //!< Number of steps taken since the solution was bracketed
    int m_failures = 0; //!< Number of consecutive calls to skip()
    bool m_hasFailedRange = false; //!< `true` if #m_Tnear and #m_Tfar are defined
    double m_Tnear = 0.0; //!< Failed temperature closest to the only known bound [K]
    double m_Tfar = 0.0; //!< Failed temperature farthest from the only known bound [K]
    bool m_discarded = false; //!< `true` if a bound was found to be invalid
    bool m_converged = false;
    bool m_atTransition = false;
};

}

#endif
