//===- XeGPUInsertPrefetch.cpp - Insert prefetch_nd for loop loads -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Prefetches the tiles read by xegpu.load_nd ops inside an scf.for loop a
// user-chosen number of iterations ahead. The discardable attribute
// `xegpu.prefetch` specifies the policy on the loop or load_nd.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/Transforms/Passes.h"
#include "mlir/Dialect/XeGPU/Transforms/Transforms.h"
#include "mlir/Dialect/XeGPU/Transforms/XeGPULayoutImpl.h"
#include "mlir/Dialect/XeGPU/Utils/XeGPUUtils.h"
#include "mlir/Dialect/XeGPU/uArch/uArchCommon.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

namespace mlir {
namespace xegpu {
#define GEN_PASS_DEF_XEGPUINSERTPREFETCH
#include "mlir/Dialect/XeGPU/Transforms/Passes.h.inc"
} // namespace xegpu
} // namespace mlir

#define DEBUG_TYPE "xegpu-insert-prefetch"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")

using namespace mlir;

static constexpr llvm::StringLiteral kPrefetchPolicyAttr = "xegpu.prefetch";

/// Secondary induction variables of `forOp`: iter_args whose yielded value is
/// `iter_arg + inc` with `inc` defined outside the loop. Maps each such
/// iter_arg to its increment.
static DenseMap<Value, Value> findSecondaryIVs(scf::ForOp forOp,
                                               DominanceInfo &dom) {
  DenseMap<Value, Value> ivs;
  auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  for (auto [arg, yielded] :
       llvm::zip_equal(forOp.getRegionIterArgs(), yield.getOperands())) {
    if (!arg.getType().isIntOrIndex())
      continue;
    auto add = yielded.getDefiningOp<arith::AddIOp>();
    if (!add)
      continue;
    Value other;
    if (add.getLhs() == arg)
      other = add.getRhs();
    else if (add.getRhs() == arg)
      other = add.getLhs();
    if (other && dom.properlyDominates(other, forOp))
      ivs[arg] = other;
  }
  return ivs;
}

namespace {
struct PrefetchPolicy {
  int64_t distance = 0;
  bool loopStart = false;
  int64_t issueOrder = 0;
  xegpu::LayoutAttr layout;
};

/// Offset computation of one load_nd, in a form that can be replayed for any
/// iteration.
struct PrefetchCandidate {
  xegpu::LoadNdOp load;
  xegpu::CreateNdDescOp desc;
  Value prefetchDesc;
  PrefetchPolicy policy;
  /// Loop-body ops computing the dynamic offsets, in topological order.
  SetVector<Operation *> slice;
  /// Induction variables (primary or secondary) the offsets depend on.
  SmallVector<Value> ivs;
};
} // namespace

/// Removes the policy of `op` and applies its fields on top of `policy`.
static FailureOr<PrefetchPolicy>
consumePrefetchPolicy(Operation *op, PrefetchPolicy policy = {}) {
  Attribute attr = op->removeAttr(kPrefetchPolicyAttr);
  if (!attr)
    return policy;
  auto explicitPolicy = dyn_cast<xegpu::PrefetchPolicyAttr>(attr);
  if (!explicitPolicy)
    return op->emitOpError()
           << "expected " << kPrefetchPolicyAttr << " to be a prefetch policy";
  if (isa<scf::ForOp>(op) &&
      (explicitPolicy.getIssueOrder() || explicitPolicy.getLayout()))
    return op->emitOpError(
        "prefetch layout and issue_order are load-only fields");

  policy.distance = explicitPolicy.getDistance().value_or(policy.distance);
  if (std::optional<xegpu::PrefetchPlacement> placement =
          explicitPolicy.getPlacement())
    policy.loopStart = *placement == xegpu::PrefetchPlacement::LoopStart;
  if (std::optional<int64_t> order = explicitPolicy.getIssueOrder()) {
    if (!policy.loopStart)
      return op->emitOpError(
          "prefetch issue_order requires loop_start placement");
    policy.issueOrder = *order;
  }
  policy.layout = explicitPolicy.getLayout();
  return policy;
}

/// Checks whether the target can infer a workgroup prefetch layout or lower
/// the requested `layout` to supported prefetch tiles.
static bool isPrefetchable(xegpu::LoadNdOp load, xegpu::LayoutAttr layout) {
  std::optional<std::string> chip = xegpu::getChipStr(load);
  const xegpu::uArch::uArch *uArch =
      chip ? xegpu::uArch::getUArch(*chip) : nullptr;
  xegpu::TensorDescType tdescTy = load.getTensorDescType();
  if (!uArch || tdescTy.getRank() < 2)
    return false;
  FailureOr<int64_t> numSg =
      xegpu::getNumSubgroupsFromBlockSize(load, uArch->getSubgroupSize());
  if (failed(numSg))
    return false;
  if (!layout)
    return bool(xegpu::setupPrefetchNdAnchorLayout(
        xegpu::LayoutKind::Subgroup, tdescTy.dropLayouts(), *numSg, uArch));
  // Workgroup-to-subgroup distribution requires an exact sg_id_range match.
  bool fits = layout.getNumSubgroups() <= *numSg;
  if (xegpu::RangeAttr range = xegpu::getRangeSpecAttr(load))
    fits = layout.getNumSubgroups() ==
           range.getEnd().getInt() - range.getStart().getInt();
  auto distributeLayout = cast<xegpu::DistributeLayoutAttr>(layout);
  if (!fits || layout.getRank() != tdescTy.getRank() ||
      failed(distributeLayout.computeDistributedShape(
          llvm::to_vector(tdescTy.getShape()))))
    return false;
  if (auto sgLayout = distributeLayout.dropSgLayoutAndData();
      sgLayout && !sgLayout.isDistributable(layout.getEffectiveSgDataAsInt()))
    return false;

  const auto *prefetch =
      cast<xegpu::uArch::Subgroup2DBlockPrefetchInstruction>(uArch->getInstruction(
          xegpu::uArch::InstructionKind::Subgroup2DBlockPrefetch));
  auto blockShapes = prefetch->getBlockWidthHeightCount(tdescTy.getElementType());
  if (!blockShapes)
    return false;
  auto [widths, heights, counts] = *blockShapes;
  auto instData = layout.getInstData();
  auto tile = (instData ? instData : layout.getSgData()).asArrayRef();
  auto supportsDim = [&](int extent, ArrayRef<int> sizes) {
    return instData ? llvm::is_contained(sizes, extent)
                    : xegpu::getLargestDivisor(extent, sizes) > 0;
  };
  return supportsDim(tile.back(), widths) &&
         supportsDim(tile[tile.size() - 2], heights);
}

/// Checks whether the offsets of `load` can be recomputed for an arbitrary
/// iteration and fills `cand` if so. If `required`, reports why not.
static bool analyzeLoad(scf::ForOp forOp, xegpu::LoadNdOp load,
                        const DenseMap<Value, Value> &secondaryIVs,
                        DominanceInfo &dom, PrefetchCandidate &cand,
                        bool required = false) {
  auto skip = [&](const Twine &reason) {
    if (required)
      load.emitOpError("cannot prefetch: ") << reason;
    LLVM_DEBUG(DBGS() << "skip, " << reason << ": " << load << "\n");
    return false;
  };
  if (load.getMixedOffsets().empty())
    return skip("load has no offsets");
  auto desc = load.getTensorDesc().getDefiningOp<xegpu::CreateNdDescOp>();
  if (!desc || !dom.properlyDominates(desc.getResult(), forOp))
    return skip("descriptor is not a loop-invariant create_nd_tdesc");

  if (!isPrefetchable(load, cand.policy.layout))
    return skip("no valid prefetch layout for the target and subgroups");

  // Collect the loop-body ops the dynamic offsets are computed from, in
  // topological order. The slice stops at block arguments (the induction
  // variable and iter_args) and at values defined outside the loop body.
  Block *body = forOp.getBody();
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *op) { return op->getBlock() == body; };
  SetVector<Operation *> slice;
  for (Value offset : load.getOffsets())
    if (failed(getBackwardSlice(offset, &slice, options)))
      return skip("offset slice cannot be computed");

  // Every leaf of the offset computation must be the induction variable, a
  // secondary induction variable, a value from the slice, or loop invariant.
  auto isReplayable = [&](Value v) {
    if (v == forOp.getInductionVar() || secondaryIVs.contains(v))
      return true;
    if (Operation *def = v.getDefiningOp(); def && slice.contains(def))
      return true;
    return dom.properlyDominates(v, forOp);
  };
  for (Operation *op : slice)
    if (!isPure(op) || op->getNumRegions() != 0 ||
        !llvm::all_of(op->getOperands(), isReplayable))
      return skip("offset computation is not replayable");
  if (!llvm::all_of(load.getOffsets(), isReplayable))
    return skip("offset computation is not replayable");

  SetVector<Value> ivs;
  auto collectIVs = [&](ValueRange values) {
    for (Value v : values)
      if (v == forOp.getInductionVar() || secondaryIVs.contains(v))
        ivs.insert(v);
  };
  collectIVs(load.getOffsets());
  for (Operation *op : slice)
    collectIVs(op->getOperands());

  cand.load = load;
  cand.desc = desc;
  cand.ivs = ivs.takeVector();
  cand.slice = std::move(slice);
  return true;
}

bool xegpu::canPrefetchAhead(scf::ForOp forOp, xegpu::LoadNdOp load) {
  if (load->getBlock() != forOp.getBody())
    return false;
  DominanceInfo dom;
  PrefetchCandidate cand;
  return analyzeLoad(forOp, load, findSecondaryIVs(forOp, dom), dom, cand);
}

/// Returns `base + k * inc`. Folds to a single constant when `base` and `inc`
/// are constants.
static Value advance(OpBuilder &b, Location loc, Value base, Value inc,
                     int64_t k) {
  if (k == 0)
    return base;
  if (k != 1) {
    Value factor = arith::ConstantOp::create(
        b, loc, b.getIntegerAttr(inc.getType(), k));
    inc = b.createOrFold<arith::MulIOp>(loc, inc, factor);
  }
  return b.createOrFold<arith::AddIOp>(loc, base, inc);
}

namespace {
/// Values of the (primary and secondary) induction variables at one
/// iteration, materialized on first use so loads that do not depend on an
/// induction variable do not get dead address arithmetic.
class IterationValues {
public:
  /// `bases` maps every induction variable to the value it is advanced from,
  /// `incs` to its per-iteration increment.
  IterationValues(OpBuilder &b, Location loc, DenseMap<Value, Value> bases,
                  DenseMap<Value, Value> incs, int64_t k)
      : b(b), loc(loc), bases(std::move(bases)), incs(std::move(incs)), k(k) {}

  void mapInto(IRMapping &mapping, ArrayRef<Value> ivs) {
    for (Value iv : ivs) {
      Value &v = cache[iv];
      if (!v)
        v = advance(b, loc, bases.lookup(iv), incs.lookup(iv), k);
      mapping.map(iv, v);
    }
  }

private:
  OpBuilder &b;
  Location loc;
  DenseMap<Value, Value> bases, incs, cache;
  int64_t k;
};
} // namespace

/// Emits a prefetch_nd for `cand` with its induction variables taken from
/// `iteration`.
static void emitPrefetch(OpBuilder &b, PrefetchCandidate &cand,
                         IterationValues &iteration) {
  IRMapping mapping;
  iteration.mapInto(mapping, cand.ivs);
  for (Operation *op : cand.slice)
    b.clone(*op, mapping);

  SmallVector<Value> dynOffsets =
      llvm::map_to_vector(cand.load.getOffsets(),
                          [&](Value v) { return mapping.lookupOrDefault(v); });
  SmallVector<OpFoldResult> offsets =
      getMixedValues(cand.load.getConstOffsets(), dynOffsets, b.getContext());
  auto cached =
      xegpu::CachePolicyAttr::get(b.getContext(), xegpu::CachePolicy::CACHED);
  xegpu::PrefetchNdOp::create(b, cand.load.getLoc(), cand.prefetchDesc, offsets,
                              cached, cached, cached, cand.policy.layout);
}

static LogicalResult insertPrefetches(scf::ForOp forOp, DominanceInfo &dom) {
  FailureOr<PrefetchPolicy> loopPolicy = consumePrefetchPolicy(forOp);
  if (failed(loopPolicy))
    return failure();

  DenseMap<Value, Value> secondaryIVs = findSecondaryIVs(forOp, dom);

  SmallVector<PrefetchCandidate> candidates;
  for (auto load : forOp.getBody()->getOps<xegpu::LoadNdOp>()) {
    auto loadPolicy =
        load->getAttrOfType<xegpu::PrefetchPolicyAttr>(kPrefetchPolicyAttr);
    bool required =
        loadPolicy && (loadPolicy.getDistance() || loadPolicy.getLayout());
    FailureOr<PrefetchPolicy> policy = consumePrefetchPolicy(load, *loopPolicy);
    if (failed(policy))
      return failure();
    if (policy->distance <= 0)
      continue;
    PrefetchCandidate cand;
    cand.policy = *policy;
    if (!analyzeLoad(forOp, load, secondaryIVs, dom, cand, required)) {
      if (required)
        return failure();
      continue;
    }
    candidates.push_back(std::move(cand));
  }
  std::optional<APInt> tripCount = forOp.getStaticTripCount();
  if (candidates.empty() || (tripCount && tripCount->isZero()))
    return success();

  Location loc = forOp.getLoc();
  OpBuilder b(forOp);

  // Every induction variable with its increment, its value on loop entry, and
  // its value in the current iteration.
  DenseMap<Value, Value> incs = secondaryIVs;
  incs[forOp.getInductionVar()] = forOp.getStep();
  DenseMap<Value, Value> entryValues, bodyValues;
  entryValues[forOp.getInductionVar()] = forOp.getLowerBound();
  bodyValues[forOp.getInductionVar()] = forOp.getInductionVar();
  for (auto [arg, init] :
       llvm::zip_equal(forOp.getRegionIterArgs(), forOp.getInitArgs())) {
    if (!secondaryIVs.contains(arg))
      continue;
    entryValues[arg] = init;
    bodyValues[arg] = arg;
  }

  // A separate descriptor without layout per prefetched load, so layout
  // propagation can give the prefetch its own layout instead of the load's.
  for (PrefetchCandidate &cand : candidates) {
    auto desc = cast<xegpu::CreateNdDescOp>(b.clone(*cand.desc.getOperation()));
    desc.getResult().setType(cand.desc.getType().dropLayouts());
    cand.prefetchDesc = desc.getResult();
  }

  // Prologue: iterations 0 .. distance-1, iteration by iteration. With a
  // static trip count, iterations the loop does not execute are not
  // prefetched.
  int64_t maxDistance = 0;
  for (PrefetchCandidate &cand : candidates)
    maxDistance = std::max(maxDistance, cand.policy.distance);
  if (tripCount)
    maxDistance = tripCount->getLimitedValue(maxDistance);
  for (int64_t j = 0; j < maxDistance; ++j) {
    IterationValues iteration(b, loc, entryValues, incs, j);
    for (PrefetchCandidate &cand : candidates)
      if (j < cand.policy.distance)
        emitPrefetch(b, cand, iteration);
  }

  // Emit loop-start sites first, then near-load sites in program order, so
  // cached arithmetic always dominates subsequent uses.
  DenseMap<int64_t, std::unique_ptr<IterationValues>> ahead;
  auto emitAhead = [&](PrefetchCandidate &cand) {
    int64_t distance = cand.policy.distance;
    auto &iteration = ahead[distance];
    if (!iteration)
      iteration =
          std::make_unique<IterationValues>(b, loc, bodyValues, incs, distance);
    emitPrefetch(b, cand, *iteration);
  };
  SmallVector<PrefetchCandidate *> loopStart;
  SmallVector<PrefetchCandidate *> nearLoad;
  for (PrefetchCandidate &cand : candidates) {
    if (!tripCount || !tripCount->ule(cand.policy.distance))
      (cand.policy.loopStart ? loopStart : nearLoad).push_back(&cand);
  }
  llvm::stable_sort(loopStart, [](const auto *lhs, const auto *rhs) {
    return lhs->policy.issueOrder < rhs->policy.issueOrder;
  });
  b.setInsertionPointToStart(forOp.getBody());
  for (PrefetchCandidate *cand : loopStart)
    emitAhead(*cand);
  for (PrefetchCandidate *cand : nearLoad) {
    b.setInsertionPoint(cand->load);
    emitAhead(*cand);
  }
  return success();
}

namespace {
struct XeGPUInsertPrefetchPass final
    : public xegpu::impl::XeGPUInsertPrefetchBase<XeGPUInsertPrefetchPass> {
  void runOnOperation() override {
    SmallVector<scf::ForOp> loops;
    WalkResult result = getOperation()->walk([&](Operation *op) {
      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (forOp->hasAttr(kPrefetchPolicyAttr) ||
            llvm::any_of(
                forOp.getBody()->getOps<xegpu::LoadNdOp>(),
                [](auto load) { return load->hasAttr(kPrefetchPolicyAttr); }))
          loops.push_back(forOp);
      } else if (op->hasAttr(kPrefetchPolicyAttr) &&
                 (!isa<xegpu::LoadNdOp>(op) ||
                  !isa_and_nonnull<scf::ForOp>(op->getParentOp()))) {
        op->emitOpError() << kPrefetchPolicyAttr
                          << " requires an scf.for or a load_nd in its body";
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return signalPassFailure();
    DominanceInfo dom(getOperation());
    for (scf::ForOp forOp : loops)
      if (failed(insertPrefetches(forOp, dom)))
        return signalPassFailure();
  }
};
} // namespace
