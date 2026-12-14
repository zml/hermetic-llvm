#include "tools/module_split/partitioner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Comdat.h"
#include "llvm/IR/Constant.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalIFunc.h"
#include "llvm/IR/GlobalObject.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MD5.h"

namespace llvm_module_split {

namespace {

bool isSpecialCompilerGlobal(const llvm::GlobalValue *GV) {
  llvm::StringRef Name = GV->getName();
  return Name == "llvm.used" || Name == "llvm.compiler.used" ||
         Name == "llvm.global_ctors" || Name == "llvm.global_dtors";
}

void collectConstantGVs(
    const llvm::Constant *Root,
    llvm::SmallPtrSetImpl<const llvm::Constant *> &VisitedConsts,
    llvm::SmallPtrSetImpl<const llvm::GlobalValue *> &OutRefs) {
  llvm::SmallVector<const llvm::Constant *, 16> Stack;
  Stack.push_back(Root);
  while (!Stack.empty()) {
    const llvm::Constant *C = Stack.pop_back_val();
    if (!C || !VisitedConsts.insert(C).second) continue;

    if (const auto *GV = llvm::dyn_cast<llvm::GlobalValue>(C)) {
      OutRefs.insert(GV);
      continue;
    }
    if (const auto *BA = llvm::dyn_cast<llvm::BlockAddress>(C)) {
      if (const llvm::Function *F = BA->getFunction()) OutRefs.insert(F);
      continue;
    }
    for (const llvm::Use &U : C->operands()) {
      if (const auto *SubC = llvm::dyn_cast<llvm::Constant>(U.get())) {
        if (!VisitedConsts.count(SubC)) Stack.push_back(SubC);
      }
    }
  }
}

struct DisjointSet {
  std::vector<unsigned> parent;
  explicit DisjointSet(size_t n) : parent(n) {
    std::iota(parent.begin(), parent.end(), 0u);
  }
  unsigned find(unsigned x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  bool unite(unsigned a, unsigned b) {
    a = find(a);
    b = find(b);
    if (a == b) return false;
    if (a > b) std::swap(a, b);
    parent[b] = a;
    return true;
  }
};

double computeFunctionWeight(uint64_t insts, unsigned bbs, unsigned calls,
                             WeightMode mode) {
  if (insts == 0) return 1.0;
  double d = static_cast<double>(insts);
  switch (mode) {
    case WeightMode::Inst:
      return d;
    case WeightMode::Superlinear:
      return d + 0.05 * std::pow(d, 1.25);
    case WeightMode::Balanced:
      return d + 20.0 * static_cast<double>(bbs) +
             25.0 * static_cast<double>(calls) + 30.0;
  }
  return d;
}

llvm::StringRef extractTopNamespace(llvm::StringRef name) {
  if (name.starts_with("\"") && name.ends_with("\"") && name.size() >= 2) {
    name = name.drop_front().drop_back();
  }
  size_t dot = name.find('.');
  if (dot == llvm::StringRef::npos) return name;
  return name.slice(0, dot);
}

llvm::StringRef stripGenericInstanceSuffix(llvm::StringRef name) {
  size_t pos = name.rfind("__func_");
  if (pos != llvm::StringRef::npos) return name.slice(0, pos);
  pos = name.rfind("__anon_");
  if (pos != llvm::StringRef::npos) return name.slice(0, pos);
  return name;
}

unsigned hashPartition(llvm::StringRef name, unsigned N) {
  llvm::MD5 H;
  llvm::MD5::MD5Result R;
  H.update(name);
  H.final(R);
  return (static_cast<unsigned>(R[0]) | (static_cast<unsigned>(R[1]) << 8)) % N;
}

struct BundleInfo {
  std::vector<const llvm::GlobalValue *> members;
  double weight = 0.0;
  uint64_t insts = 0;
  unsigned fn_count = 0;
  unsigned gv_count = 0;
  bool pinned_zero = false;
  bool has_external_root = false;
  bool has_cold_only = false;
  bool address_taken = false;
  std::string primary_name;
  std::string top_ns;
};

struct UndirectedEdge {
  unsigned u;
  unsigned v;
  double w;
};

void refinePartitioning(
    unsigned N, double balance_slack, const std::vector<double> &weights,
    const std::vector<bool> &pinned_zero,
    const std::vector<std::vector<std::pair<unsigned, double>>> &adj,
    std::vector<unsigned> &part_of, std::vector<double> &part_weight,
    unsigned max_passes) {
  if (N <= 1) return;
  const size_t num_nodes = weights.size();
  double total_weight = 0.0;
  double max_node_weight = 0.0;
  for (double w : weights) {
    total_weight += w;
    max_node_weight = std::max(max_node_weight, w);
  }
  const double avg_weight = total_weight / static_cast<double>(N);
  const double max_allowed =
      std::max(avg_weight * balance_slack, max_node_weight * 1.01);

  std::vector<double> part_aff(N, 0.0);
  std::vector<unsigned> order(num_nodes);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return weights[a] > weights[b];
  });

  for (unsigned pass = 0; pass < max_passes; ++pass) {
    unsigned moved = 0;
    for (unsigned u : order) {
      if (pinned_zero[u] || adj[u].empty()) continue;
      unsigned cur_p = part_of[u];
      std::fill(part_aff.begin(), part_aff.end(), 0.0);
      bool has_ext = false;
      for (const auto &[v, w] : adj[u]) {
        unsigned vp = part_of[v];
        part_aff[vp] += w;
        if (vp != cur_p) has_ext = true;
      }
      if (!has_ext) continue;

      double cur_aff = part_aff[cur_p];
      unsigned best_p = cur_p;
      double best_gain = 1e-9;

      for (unsigned p = 0; p < N; ++p) {
        if (p == cur_p) continue;
        double gain = part_aff[p] - cur_aff;
        if (gain <= best_gain) continue;
        double new_dst_w = part_weight[p] + weights[u];
        if (new_dst_w <= max_allowed || new_dst_w < part_weight[cur_p]) {
          best_gain = gain;
          best_p = p;
        }
      }

      if (best_p != cur_p) {
        part_weight[cur_p] -= weights[u];
        part_weight[best_p] += weights[u];
        part_of[u] = best_p;
        ++moved;
      }
    }
    if (moved == 0) break;
  }
}

void greedyAffinityPlacement(
    unsigned N, double balance_slack, const std::vector<double> &weights,
    const std::vector<bool> &pinned_zero,
    const std::vector<std::vector<std::pair<unsigned, double>>> &adj,
    std::vector<unsigned> &part_of, std::vector<double> &part_weight) {
  const size_t num_nodes = weights.size();
  part_of.assign(num_nodes, N);
  part_weight.assign(N, 0.0);

  double total_weight = 0.0;
  for (double w : weights) total_weight += w;
  const double avg_weight = std::max(1.0, total_weight / static_cast<double>(N));
  const double soft_limit = avg_weight * balance_slack;

  for (size_t u = 0; u < num_nodes; ++u) {
    if (pinned_zero[u]) {
      part_of[u] = 0;
      part_weight[0] += weights[u];
    }
  }

  std::vector<unsigned> order;
  order.reserve(num_nodes);
  for (size_t u = 0; u < num_nodes; ++u) {
    if (!pinned_zero[u]) order.push_back(static_cast<unsigned>(u));
  }
  std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return weights[a] > weights[b];
  });

  size_t next_idx = 0;
  for (unsigned p = 0; p < N && next_idx < order.size(); ++p) {
    if (part_weight[p] > 0.0) continue;
    unsigned u = order[next_idx++];
    part_of[u] = p;
    part_weight[p] += weights[u];
  }

  std::vector<double> aff(N, 0.0);
  for (; next_idx < order.size(); ++next_idx) {
    unsigned u = order[next_idx];
    std::fill(aff.begin(), aff.end(), 0.0);
    double max_aff = 0.0;
    for (const auto &[v, w] : adj[u]) {
      unsigned vp = part_of[v];
      if (vp < N) {
        aff[vp] += w;
        max_aff = std::max(max_aff, aff[vp]);
      }
    }

    unsigned best_p = N;
    double best_score = -std::numeric_limits<double>::infinity();
    for (unsigned p = 0; p < N; ++p) {
      bool fits =
          (part_weight[p] + weights[u] <= soft_limit) || (part_weight[p] == 0.0);
      if (!fits) continue;
      double norm_aff = max_aff > 0.0 ? (aff[p] / max_aff) : 0.0;
      double fill_ratio = part_weight[p] / avg_weight;
      double score = norm_aff - 0.35 * fill_ratio;
      if (score > best_score) {
        best_score = score;
        best_p = p;
      }
    }

    if (best_p == N) {
      best_p = static_cast<unsigned>(
          std::min_element(part_weight.begin(), part_weight.end()) -
          part_weight.begin());
    }

    part_of[u] = best_p;
    part_weight[best_p] += weights[u];
  }
}

void smoothPartitionBalance(
    unsigned N, double spread_tol, const std::vector<double> &weights,
    const std::vector<bool> &pinned_zero,
    const std::vector<std::vector<std::pair<unsigned, double>>> &adj,
    std::vector<unsigned> &part_of, std::vector<double> &part_weight) {
  if (N <= 1) return;
  double total_weight = 0.0;
  for (double w : weights) total_weight += w;
  const double avg_weight = std::max(1.0, total_weight / static_cast<double>(N));

  std::vector<std::vector<unsigned>> members(N);
  for (size_t u = 0; u < weights.size(); ++u) {
    if (!pinned_zero[u]) members[part_of[u]].push_back(static_cast<unsigned>(u));
  }

  for (unsigned iter = 0; iter < 500; ++iter) {
    unsigned p_max = static_cast<unsigned>(
        std::max_element(part_weight.begin(), part_weight.end()) -
        part_weight.begin());
    unsigned p_min = static_cast<unsigned>(
        std::min_element(part_weight.begin(), part_weight.end()) -
        part_weight.begin());
    double gap = part_weight[p_max] - part_weight[p_min];
    if (gap <= avg_weight * spread_tol) break;

    unsigned best_u = static_cast<unsigned>(weights.size());
    double best_cost_per_w = std::numeric_limits<double>::infinity();

    for (unsigned u : members[p_max]) {
      if (part_of[u] != p_max) continue;
      double wu = weights[u];
      if (wu <= 0.0 || wu >= gap * 0.95) continue;
      double cur_aff = 0.0;
      double dst_aff = 0.0;
      for (const auto &[v, w] : adj[u]) {
        if (part_of[v] == p_max)
          cur_aff += w;
        else if (part_of[v] == p_min)
          dst_aff += w;
      }
      double cut_increase = cur_aff - dst_aff;
      double cost_per_w = cut_increase / wu;
      if (cost_per_w < best_cost_per_w) {
        best_cost_per_w = cost_per_w;
        best_u = u;
      }
    }

    if (best_u == weights.size()) break;
    part_weight[p_max] -= weights[best_u];
    part_weight[p_min] += weights[best_u];
    part_of[best_u] = p_min;
    members[p_min].push_back(best_u);
  }
}

std::vector<std::vector<std::pair<unsigned, double>>> buildClusterAdj(
    size_t num_clusters, const std::vector<unsigned> &node_to_cluster,
    const std::vector<UndirectedEdge> &edges) {
  std::vector<std::unordered_map<unsigned, double>> maps(num_clusters);
  for (const auto &e : edges) {
    unsigned cu = node_to_cluster[e.u];
    unsigned cv = node_to_cluster[e.v];
    if (cu == cv) continue;
    maps[cu][cv] += e.w;
    maps[cv][cu] += e.w;
  }
  std::vector<std::vector<std::pair<unsigned, double>>> adj(num_clusters);
  for (size_t c = 0; c < num_clusters; ++c) {
    adj[c].reserve(maps[c].size());
    for (const auto &kv : maps[c]) adj[c].push_back(kv);
    std::sort(adj[c].begin(), adj[c].end());
  }
  return adj;
}

}  // namespace

PartitionStrategy parsePartitionStrategy(const std::string &name) {
  if (name == "hash") return PartitionStrategy::Hash;
  if (name == "lpt") return PartitionStrategy::LPT;
  if (name == "callgraph") return PartitionStrategy::CallGraph;
  if (name == "namespace") return PartitionStrategy::Namespace;
  llvm::report_fatal_error(llvm::Twine("Unknown partition strategy: ") + name);
}

WeightMode parseWeightMode(const std::string &name) {
  if (name == "inst") return WeightMode::Inst;
  if (name == "superlinear") return WeightMode::Superlinear;
  if (name == "balanced") return WeightMode::Balanced;
  llvm::report_fatal_error(llvm::Twine("Unknown weight mode: ") + name);
}

uint64_t countFunctionInstructions(const llvm::Function &F) {
  uint64_t count = 0;
  for (const llvm::BasicBlock &BB : F) count += BB.size();
  return count;
}

void collectReferencedGVs(
    const llvm::GlobalValue *GV,
    llvm::SmallPtrSetImpl<const llvm::GlobalValue *> &OutRefs) {
  llvm::SmallPtrSet<const llvm::Constant *, 32> VisitedConsts;

  if (const auto *F = llvm::dyn_cast<llvm::Function>(GV)) {
    if (F->hasPersonalityFn()) {
      collectConstantGVs(F->getPersonalityFn(), VisitedConsts, OutRefs);
    }
    if (F->hasPrefixData()) {
      collectConstantGVs(F->getPrefixData(), VisitedConsts, OutRefs);
    }
    if (F->hasPrologueData()) {
      collectConstantGVs(F->getPrologueData(), VisitedConsts, OutRefs);
    }
    for (const llvm::BasicBlock &BB : *F) {
      for (const llvm::Instruction &I : BB) {
        for (const llvm::Use &U : I.operands()) {
          if (const auto *C = llvm::dyn_cast<llvm::Constant>(U.get())) {
            collectConstantGVs(C, VisitedConsts, OutRefs);
          }
        }
      }
    }
  } else if (const auto *GVar = llvm::dyn_cast<llvm::GlobalVariable>(GV)) {
    if (GVar->hasInitializer()) {
      collectConstantGVs(GVar->getInitializer(), VisitedConsts, OutRefs);
    }
  } else if (const auto *GA = llvm::dyn_cast<llvm::GlobalAlias>(GV)) {
    if (const llvm::Constant *Aliasee = GA->getAliasee()) {
      collectConstantGVs(Aliasee, VisitedConsts, OutRefs);
    }
  } else if (const auto *GI = llvm::dyn_cast<llvm::GlobalIFunc>(GV)) {
    if (const llvm::Constant *Resolver = GI->getResolver()) {
      collectConstantGVs(Resolver, VisitedConsts, OutRefs);
    }
  }
  OutRefs.erase(GV);
}

PartitionResult partitionModule(const llvm::Module &M,
                                const PartitionOptions &opts) {
  auto t0 = std::chrono::steady_clock::now();
  const unsigned N = std::max(1u, opts.num_partitions);

  PartitionResult res;
  res.part_weights.assign(N, 0.0);
  res.part_insts.assign(N, 0);
  res.part_fns.assign(N, 0);
  res.part_gvs.assign(N, 0);

  std::vector<const llvm::GlobalValue *> defined_gvs;
  llvm::DenseMap<const llvm::GlobalValue *, unsigned> gv_idx;
  auto registerGV = [&](const llvm::GlobalValue &GV) {
    if (GV.isDeclaration()) return;
    unsigned idx = static_cast<unsigned>(defined_gvs.size());
    defined_gvs.push_back(&GV);
    gv_idx[&GV] = idx;
  };
  for (const llvm::Function &F : M) registerGV(F);
  for (const llvm::GlobalVariable &GV : M.globals()) registerGV(GV);
  for (const llvm::GlobalAlias &GA : M.aliases()) registerGV(GA);
  for (const llvm::GlobalIFunc &GI : M.ifuncs()) registerGV(GI);

  const size_t num_gvs = defined_gvs.size();
  if (num_gvs == 0) {
    res.elapsed_ms = 0.0;
    return res;
  }

  if (N == 1) {
    for (const llvm::GlobalValue *GV : defined_gvs) {
      res.gv_to_part[GV] = 0;
      if (const auto *F = llvm::dyn_cast<llvm::Function>(GV)) {
        uint64_t insts = countFunctionInstructions(*F);
        res.part_insts[0] += insts;
        res.part_weights[0] += computeFunctionWeight(
            insts, static_cast<unsigned>(F->size()), 0, opts.weight_mode);
        res.part_fns[0]++;
      } else {
        res.part_weights[0] += 1.0;
        res.part_gvs[0]++;
      }
    }
    res.num_atomic_bundles = 1;
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
  }

  DisjointSet atomic_ds(num_gvs);
  llvm::DenseMap<const llvm::Comdat *, unsigned> comdat_rep;
  std::vector<bool> gv_pinned_zero(num_gvs, false);

  for (size_t i = 0; i < num_gvs; ++i) {
    const llvm::GlobalValue *GV = defined_gvs[i];

    if (isSpecialCompilerGlobal(GV)) {
      gv_pinned_zero[i] = true;
    }

    if (const llvm::Comdat *C = GV->getComdat()) {
      auto [it, inserted] = comdat_rep.try_emplace(C, static_cast<unsigned>(i));
      if (!inserted) atomic_ds.unite(it->second, static_cast<unsigned>(i));
    }

    if (const auto *GA = llvm::dyn_cast<llvm::GlobalAlias>(GV)) {
      if (const llvm::GlobalObject *Root = GA->getAliaseeObject()) {
        if (auto it = gv_idx.find(Root); it != gv_idx.end()) {
          atomic_ds.unite(static_cast<unsigned>(i), it->second);
        }
      }
    }

    if (const auto *GI = llvm::dyn_cast<llvm::GlobalIFunc>(GV)) {
      if (const llvm::Function *Resolver = GI->getResolverFunction()) {
        if (auto it = gv_idx.find(Resolver); it != gv_idx.end()) {
          atomic_ds.unite(static_cast<unsigned>(i), it->second);
        }
      }
    }

    if (const auto *F = llvm::dyn_cast<llvm::Function>(GV)) {
      for (const llvm::BasicBlock &BB : *F) {
        const llvm::BlockAddress *BA = llvm::BlockAddress::lookup(&BB);
        if (!BA || !BA->isConstantUsed()) continue;
        llvm::SmallVector<const llvm::User *, 8> Worklist;
        llvm::SmallPtrSet<const llvm::User *, 16> Seen;
        for (const llvm::User *U : BA->users()) Worklist.push_back(U);
        while (!Worklist.empty()) {
          const llvm::User *U = Worklist.pop_back_val();
          if (!Seen.insert(U).second) continue;
          if (llvm::isa<llvm::Constant>(U) && !llvm::isa<llvm::GlobalValue>(U)) {
            for (const llvm::User *UU : U->users()) Worklist.push_back(UU);
          } else if (const auto *I = llvm::dyn_cast<llvm::Instruction>(U)) {
            const llvm::Function *UF = I->getFunction();
            if (auto it = gv_idx.find(UF); it != gv_idx.end()) {
              atomic_ds.unite(static_cast<unsigned>(i), it->second);
            }
          } else if (const auto *UGV = llvm::dyn_cast<llvm::GlobalValue>(U)) {
            if (auto it = gv_idx.find(UGV); it != gv_idx.end()) {
              atomic_ds.unite(static_cast<unsigned>(i), it->second);
            }
          }
        }
      }
    }
  }

  std::vector<llvm::SmallVector<unsigned, 8>> gv_refs(num_gvs);
  std::vector<llvm::SmallVector<std::pair<unsigned, unsigned>, 8>> direct_calls(
      num_gvs);
  std::vector<uint64_t> fn_insts(num_gvs, 0);
  std::vector<unsigned> fn_bbs(num_gvs, 0);
  std::vector<unsigned> fn_calls(num_gvs, 0);
  std::vector<bool> gv_addr_taken(num_gvs, false);

  for (size_t i = 0; i < num_gvs; ++i) {
    const llvm::GlobalValue *GV = defined_gvs[i];
    llvm::SmallPtrSet<const llvm::GlobalValue *, 16> refs;
    collectReferencedGVs(GV, refs);
    for (const llvm::GlobalValue *R : refs) {
      if (auto it = gv_idx.find(R); it != gv_idx.end()) {
        gv_refs[i].push_back(it->second);
        if (llvm::isa<llvm::GlobalVariable>(GV) &&
            llvm::isa<llvm::Function>(R)) {
          gv_addr_taken[it->second] = true;
        }
      }
    }
    if (const auto *F = llvm::dyn_cast<llvm::Function>(GV)) {
      llvm::DenseMap<unsigned, unsigned> call_counts;
      uint64_t ic = 0;
      unsigned total_calls = 0;
      for (const llvm::BasicBlock &BB : *F) {
        ic += BB.size();
        for (const llvm::Instruction &I : BB) {
          if (const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
            ++total_calls;
            if (const llvm::Function *Callee = CB->getCalledFunction()) {
              if (auto it = gv_idx.find(Callee);
                  it != gv_idx.end() && it->second != i) {
                call_counts[it->second]++;
              }
            }
          }
        }
      }
      fn_insts[i] = ic;
      fn_bbs[i] = static_cast<unsigned>(F->size());
      fn_calls[i] = total_calls;
      for (const auto &[callee_idx, cnt] : call_counts) {
        direct_calls[i].push_back({callee_idx, cnt});
      }
    }
  }

  if (opts.strategy != PartitionStrategy::Hash) {
    for (int round = 0; round < 4; ++round) {
      std::vector<llvm::SmallVector<unsigned, 2>> users_of(num_gvs);
      for (size_t u = 0; u < num_gvs; ++u) {
        unsigned ru = atomic_ds.find(static_cast<unsigned>(u));
        for (unsigned v : gv_refs[u]) {
          unsigned rv = atomic_ds.find(v);
          if (ru == rv) continue;
          auto &vec = users_of[v];
          if (vec.size() < 2 &&
              std::find(vec.begin(), vec.end(), ru) == vec.end()) {
            vec.push_back(ru);
          }
        }
      }
      bool changed = false;
      for (size_t v = 0; v < num_gvs; ++v) {
        const llvm::GlobalValue *GV = defined_gvs[v];
        if (!llvm::isa<llvm::GlobalVariable>(GV)) continue;
        if (!GV->hasLocalLinkage() || isSpecialCompilerGlobal(GV)) continue;
        if (users_of[v].size() == 1) {
          if (atomic_ds.unite(static_cast<unsigned>(v), users_of[v][0])) {
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
  }

  llvm::DenseMap<unsigned, unsigned> root_to_bundle;
  std::vector<BundleInfo> bundles;
  std::vector<unsigned> gv_to_bundle(num_gvs, 0);

  for (size_t i = 0; i < num_gvs; ++i) {
    unsigned r = atomic_ds.find(static_cast<unsigned>(i));
    auto [it, inserted] =
        root_to_bundle.try_emplace(r, static_cast<unsigned>(bundles.size()));
    if (inserted) bundles.emplace_back();
    unsigned b = it->second;
    gv_to_bundle[i] = b;

    const llvm::GlobalValue *GV = defined_gvs[i];
    BundleInfo &B = bundles[b];
    B.members.push_back(GV);
    if (gv_pinned_zero[i]) B.pinned_zero = true;
    if (!GV->hasLocalLinkage()) B.has_external_root = true;
    if (gv_addr_taken[i]) B.address_taken = true;

    if (const auto *F = llvm::dyn_cast<llvm::Function>(GV)) {
      B.insts += fn_insts[i];
      B.weight += computeFunctionWeight(fn_insts[i], fn_bbs[i], fn_calls[i],
                                        opts.weight_mode);
      B.fn_count++;
      if (B.primary_name.empty()) {
        B.primary_name = F->getName().str();
        B.top_ns = extractTopNamespace(F->getName()).str();
        B.has_cold_only = F->hasFnAttribute(llvm::Attribute::Cold);
      } else {
        B.has_cold_only =
            B.has_cold_only && F->hasFnAttribute(llvm::Attribute::Cold);
      }
    } else {
      B.weight += 1.0;
      B.gv_count++;
      if (B.primary_name.empty() && !GV->getName().empty()) {
        B.primary_name = GV->getName().str();
        B.top_ns = extractTopNamespace(GV->getName()).str();
      }
    }
  }

  const size_t num_bundles = bundles.size();
  res.num_atomic_bundles = static_cast<unsigned>(num_bundles);

  std::vector<std::unordered_map<unsigned, unsigned>> bundle_call_out(
      num_bundles);
  std::vector<std::unordered_map<unsigned, unsigned>> bundle_ref_out(
      num_bundles);
  std::vector<unsigned> bundle_in_deg(num_bundles, 0);

  for (size_t i = 0; i < num_gvs; ++i) {
    unsigned bu = gv_to_bundle[i];
    for (const auto &[callee_i, cnt] : direct_calls[i]) {
      unsigned bv = gv_to_bundle[callee_i];
      if (bu != bv) bundle_call_out[bu][bv] += cnt;
    }
    for (unsigned ref_i : gv_refs[i]) {
      unsigned bv = gv_to_bundle[ref_i];
      if (bu != bv) bundle_ref_out[bu][bv]++;
    }
  }
  for (size_t bu = 0; bu < num_bundles; ++bu) {
    for (const auto &[bv, cnt] : bundle_call_out[bu]) {
      bundle_in_deg[bv]++;
    }
  }

  std::vector<std::unordered_map<unsigned, double>> bundle_edge_map(
      num_bundles);
  auto addUndirected = [&](unsigned a, unsigned b, double w) {
    if (a == b || w <= 0.0) return;
    if (a > b) std::swap(a, b);
    bundle_edge_map[a][b] += w;
  };

  for (size_t bu = 0; bu < num_bundles; ++bu) {
    for (const auto &[bv, cnt] : bundle_call_out[bu]) {
      bool is_hub =
          bundles[bv].has_cold_only || bundle_in_deg[bv] > opts.hub_degree_threshold;
      double w = 0.0;
      if (is_hub) {
        w = 0.05 * static_cast<double>(cnt);
      } else {
        double mult = 1.0;
        if (bundle_in_deg[bv] == 1) {
          mult = 10.0;
        } else if (bundles[bv].insts <= 50) {
          mult = 6.0;
        } else if (bundles[bv].insts <= 200) {
          mult = 3.0;
        }
        w = static_cast<double>(cnt) * mult;
      }
      addUndirected(static_cast<unsigned>(bu), bv, w);
    }
    for (const auto &[bv, cnt] : bundle_ref_out[bu]) {
      bool is_hub = bundle_in_deg[bv] > opts.hub_degree_threshold;
      double w = (is_hub ? 0.02 : 0.5) * static_cast<double>(cnt);
      addUndirected(static_cast<unsigned>(bu), bv, w);
    }
  }

  if (opts.merge_affinity &&
      (opts.strategy == PartitionStrategy::CallGraph ||
       opts.strategy == PartitionStrategy::Namespace)) {
    struct TwinKey {
      std::string base;
      unsigned num_args;
      unsigned num_bbs;
      uint64_t insts;
      bool operator==(const TwinKey &o) const {
        return num_args == o.num_args && num_bbs == o.num_bbs &&
               insts == o.insts && base == o.base;
      }
    };
    struct TwinKeyHash {
      size_t operator()(const TwinKey &k) const {
        size_t h = std::hash<std::string>{}(k.base);
        h ^= std::hash<unsigned>{}(k.num_args) + 0x9e3779b9 + (h << 6) +
             (h >> 2);
        h ^= std::hash<unsigned>{}(k.num_bbs) + 0x9e3779b9 + (h << 6) +
             (h >> 2);
        h ^= std::hash<uint64_t>{}(k.insts) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
      }
    };
    std::unordered_map<TwinKey, std::vector<unsigned>, TwinKeyHash> twin_groups;
    for (size_t i = 0; i < num_gvs; ++i) {
      const auto *F = llvm::dyn_cast<llvm::Function>(defined_gvs[i]);
      if (!F || fn_insts[i] < 100) continue;
      TwinKey key{stripGenericInstanceSuffix(F->getName()).str(),
                  static_cast<unsigned>(F->arg_size()), fn_bbs[i], fn_insts[i]};
      twin_groups[std::move(key)].push_back(gv_to_bundle[i]);
    }
    for (auto &[key, group] : twin_groups) {
      if (group.size() < 2 || group.size() > 32) continue;
      std::sort(group.begin(), group.end());
      group.erase(std::unique(group.begin(), group.end()), group.end());
      for (size_t k = 1; k < group.size(); ++k) {
        addUndirected(group[k - 1], group[k], 15.0);
      }
    }
  }

  std::vector<UndirectedEdge> bundle_edges;
  for (size_t bu = 0; bu < num_bundles; ++bu) {
    for (const auto &[bv, w] : bundle_edge_map[bu]) {
      bundle_edges.push_back({static_cast<unsigned>(bu), bv, w});
    }
  }

  std::vector<unsigned> bundle_part(num_bundles, 0);
  std::vector<double> bundle_weights(num_bundles, 0.0);
  std::vector<bool> bundle_pinned(num_bundles, false);
  double total_weight = 0.0;
  for (size_t b = 0; b < num_bundles; ++b) {
    bundle_weights[b] = bundles[b].weight;
    bundle_pinned[b] = bundles[b].pinned_zero;
    total_weight += bundles[b].weight;
  }

  if (opts.strategy == PartitionStrategy::Hash) {
    for (size_t b = 0; b < num_bundles; ++b) {
      if (bundle_pinned[b]) {
        bundle_part[b] = 0;
      } else {
        bundle_part[b] = hashPartition(bundles[b].primary_name, N);
      }
    }
  } else if (opts.strategy == PartitionStrategy::LPT) {
    std::vector<double> part_weight(N, 0.0);
    std::vector<unsigned> order;
    order.reserve(num_bundles);
    for (size_t b = 0; b < num_bundles; ++b) {
      if (bundle_pinned[b]) {
        bundle_part[b] = 0;
        part_weight[0] += bundle_weights[b];
      } else {
        order.push_back(static_cast<unsigned>(b));
      }
    }
    std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
      return bundle_weights[a] > bundle_weights[b];
    });
    for (unsigned b : order) {
      unsigned best_p = static_cast<unsigned>(
          std::min_element(part_weight.begin(), part_weight.end()) -
          part_weight.begin());
      bundle_part[b] = best_p;
      part_weight[best_p] += bundle_weights[b];
    }
  } else if (opts.strategy == PartitionStrategy::CallGraph ||
             opts.strategy == PartitionStrategy::Namespace) {
    const double avg_weight =
        std::max(1.0, total_weight / static_cast<double>(N));
    const double single_caller_cap = std::max(500.0, avg_weight / 10.0);
    const double coarsen_cap = std::max(1000.0, avg_weight / 8.0);

    DisjointSet cluster_ds(num_bundles);
    std::vector<double> c_weight = bundle_weights;
    std::vector<bool> c_pinned = bundle_pinned;
    std::vector<bool> c_has_ext(num_bundles);
    std::vector<bool> c_addr_taken(num_bundles);
    for (size_t b = 0; b < num_bundles; ++b) {
      c_has_ext[b] = bundles[b].has_external_root;
      c_addr_taken[b] = bundles[b].address_taken;
    }

    auto mergeClusters = [&](unsigned a, unsigned b) -> bool {
      a = cluster_ds.find(a);
      b = cluster_ds.find(b);
      if (a == b) return false;
      double nw = c_weight[a] + c_weight[b];
      unsigned rep = std::min(a, b);
      unsigned other = std::max(a, b);
      cluster_ds.unite(rep, other);
      c_weight[rep] = nw;
      c_pinned[rep] = c_pinned[rep] || c_pinned[other];
      c_has_ext[rep] = c_has_ext[rep] || c_has_ext[other];
      c_addr_taken[rep] = c_addr_taken[rep] || c_addr_taken[other];
      return true;
    };

    for (int round = 0; round < 12; ++round) {
      std::vector<llvm::SmallVector<unsigned, 2>> c_callers(num_bundles);
      for (size_t bu = 0; bu < num_bundles; ++bu) {
        unsigned cu = cluster_ds.find(static_cast<unsigned>(bu));
        for (const auto &[bv, cnt] : bundle_call_out[bu]) {
          unsigned cv = cluster_ds.find(bv);
          if (cu == cv) continue;
          auto &vec = c_callers[cv];
          if (vec.size() < 2 &&
              std::find(vec.begin(), vec.end(), cu) == vec.end()) {
            vec.push_back(cu);
          }
        }
      }
      bool changed = false;
      for (size_t b = 0; b < num_bundles; ++b) {
        unsigned cv = cluster_ds.find(static_cast<unsigned>(b));
        if (cv != b) continue;
        if (c_has_ext[cv] || c_addr_taken[cv] || c_pinned[cv]) continue;
        if (c_callers[cv].size() != 1) continue;
        unsigned cu = cluster_ds.find(c_callers[cv][0]);
        if (cu == cv) continue;
        if (opts.strategy == PartitionStrategy::Namespace &&
            bundles[b].top_ns != bundles[cu].top_ns) {
          continue;
        }
        if (c_weight[cu] + c_weight[cv] <= single_caller_cap) {
          if (mergeClusters(cu, cv)) changed = true;
        }
      }
      if (!changed) break;
    }

    if (opts.strategy == PartitionStrategy::Namespace) {
      std::unordered_map<std::string, std::vector<unsigned>> ns_clusters;
      for (size_t b = 0; b < num_bundles; ++b) {
        unsigned c = cluster_ds.find(static_cast<unsigned>(b));
        if (c != b || c_pinned[c]) continue;
        ns_clusters[bundles[b].top_ns].push_back(c);
      }
      for (auto &[ns, members] : ns_clusters) {
        if (members.size() <= 1) continue;
        double ns_w = 0.0;
        for (unsigned c : members) ns_w += c_weight[c];
        if (ns_w <= avg_weight * 0.5) {
          unsigned head = members[0];
          for (size_t k = 1; k < members.size(); ++k) {
            mergeClusters(head, members[k]);
          }
        } else {
          std::sort(members.begin(), members.end(),
                    [&](unsigned a, unsigned b) {
                      return c_weight[a] < c_weight[b];
                    });
          unsigned acc = members[0];
          for (size_t k = 1; k < members.size(); ++k) {
            unsigned cur = cluster_ds.find(members[k]);
            acc = cluster_ds.find(acc);
            if (cur == acc) continue;
            if (c_weight[acc] + c_weight[cur] <= coarsen_cap) {
              mergeClusters(acc, cur);
            } else {
              acc = cur;
            }
          }
        }
      }
    }

    for (int round = 0; round < 6; ++round) {
      struct ScoredEdge {
        unsigned cu;
        unsigned cv;
        double score;
      };
      std::vector<ScoredEdge> scored;
      scored.reserve(bundle_edges.size());
      for (const auto &e : bundle_edges) {
        if (e.w < 0.5) continue;
        unsigned cu = cluster_ds.find(e.u);
        unsigned cv = cluster_ds.find(e.v);
        if (cu == cv) continue;
        if (c_pinned[cu] != c_pinned[cv]) continue;
        if (c_weight[cu] + c_weight[cv] > coarsen_cap) continue;
        double s = e.w / std::sqrt(std::max(1.0, c_weight[cu] * c_weight[cv]));
        scored.push_back({cu, cv, s});
      }
      if (scored.empty()) break;
      std::sort(scored.begin(), scored.end(),
                [](const ScoredEdge &a, const ScoredEdge &b) {
                  if (a.score != b.score) return a.score > b.score;
                  if (a.cu != b.cu) return a.cu < b.cu;
                  return a.cv < b.cv;
                });

      std::vector<bool> matched(num_bundles, false);
      bool changed = false;
      for (const auto &se : scored) {
        unsigned cu = cluster_ds.find(se.cu);
        unsigned cv = cluster_ds.find(se.cv);
        if (cu == cv || matched[cu] || matched[cv]) continue;
        if (c_weight[cu] + c_weight[cv] > coarsen_cap) continue;
        if (mergeClusters(cu, cv)) {
          matched[cu] = true;
          matched[cv] = true;
          changed = true;
        }
      }
      if (!changed) break;
    }

    llvm::DenseMap<unsigned, unsigned> root_to_cid;
    std::vector<unsigned> bundle_to_cid(num_bundles, 0);
    std::vector<double> cluster_weights;
    std::vector<bool> cluster_pinned;

    for (size_t b = 0; b < num_bundles; ++b) {
      unsigned r = cluster_ds.find(static_cast<unsigned>(b));
      auto [it, inserted] = root_to_cid.try_emplace(
          r, static_cast<unsigned>(cluster_weights.size()));
      if (inserted) {
        cluster_weights.push_back(c_weight[r]);
        cluster_pinned.push_back(c_pinned[r]);
      }
      bundle_to_cid[b] = it->second;
    }

    const size_t num_clusters = cluster_weights.size();
    auto cluster_adj = buildClusterAdj(num_clusters, bundle_to_cid, bundle_edges);

    std::vector<unsigned> cluster_part;
    std::vector<double> part_weight;
    greedyAffinityPlacement(N, opts.balance_slack, cluster_weights,
                            cluster_pinned, cluster_adj, cluster_part,
                            part_weight);

    refinePartitioning(N, opts.balance_slack, cluster_weights, cluster_pinned,
                       cluster_adj, cluster_part, part_weight,
                       /*max_passes=*/8);

    for (size_t b = 0; b < num_bundles; ++b) {
      bundle_part[b] = cluster_part[bundle_to_cid[b]];
    }

    std::vector<unsigned> identity_map(num_bundles);
    std::iota(identity_map.begin(), identity_map.end(), 0u);
    auto bundle_adj = buildClusterAdj(num_bundles, identity_map, bundle_edges);
    part_weight.assign(N, 0.0);
    for (size_t b = 0; b < num_bundles; ++b) {
      part_weight[bundle_part[b]] += bundle_weights[b];
    }
    refinePartitioning(N, opts.balance_slack, bundle_weights, bundle_pinned,
                       bundle_adj, bundle_part, part_weight, /*max_passes=*/6);
    smoothPartitionBalance(N, /*spread_tol=*/0.03, bundle_weights,
                           bundle_pinned, bundle_adj, bundle_part, part_weight);
  }

  for (size_t b = 0; b < num_bundles; ++b) {
    unsigned p = bundle_part[b];
    res.part_weights[p] += bundles[b].weight;
    res.part_insts[p] += bundles[b].insts;
    res.part_fns[p] += bundles[b].fn_count;
    res.part_gvs[p] += bundles[b].gv_count;
    for (const llvm::GlobalValue *GV : bundles[b].members) {
      res.gv_to_part[GV] = p;
    }
  }

  for (size_t i = 0; i < num_gvs; ++i) {
    unsigned pu = bundle_part[gv_to_bundle[i]];
    for (const auto &[callee_i, cnt] : direct_calls[i]) {
      res.total_call_edges++;
      if (bundle_part[gv_to_bundle[callee_i]] != pu) res.cut_call_edges++;
    }
    for (unsigned ref_i : gv_refs[i]) {
      res.total_ref_edges++;
      if (bundle_part[gv_to_bundle[ref_i]] != pu) res.cut_ref_edges++;
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

}  // namespace llvm_module_split
