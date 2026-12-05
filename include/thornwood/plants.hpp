#pragma once
// Planted bugs for the test suite's self-check. Compiled in only with -DTHORNWOOD_PLANTS; the
// bug number comes from the THORNWOOD_PLANT environment variable. Without the define every
// check is a constant false and the optimiser removes it.

namespace tw {

enum Plant {
  kPlantLogisticHessianSign = 1,  // logistic Hessian -p(1-p)
  kPlantHistSubtractWrongChild,   // parent-minus-small lands on the small child
  kPlantMissingIgnoredAtPredict,  // prediction sends NaN right regardless of default
  kPlantShapPathWeight,           // TreeSHAP EXTEND uses (i+2) instead of (i+1)
  kPlantNoShrinkFirstTree,        // eta not applied to the first round
  kPlantBinLowerBound,            // binning uses lower_bound: x == cut lands one bin low
};

#ifdef THORNWOOD_PLANTS
bool planted(Plant p);
#else
constexpr bool planted(Plant) { return false; }
#endif

}  // namespace tw
