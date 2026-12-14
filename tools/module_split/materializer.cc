#include "tools/module_split/materializer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/ModuleSummaryAnalysis.h"
#include "llvm/Analysis/ProfileSummaryInfo.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Comdat.h"
#include "llvm/IR/Constant.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DebugProgramInstruction.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalIFunc.h"
#include "llvm/IR/GlobalObject.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ModuleSummaryIndex.h"
#include "llvm/IR/Verifier.h"
#include "llvm/LTO/Config.h"
#include "llvm/LTO/LTO.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MD5.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/IPO/FunctionAttrs.h"
#include "llvm/Transforms/IPO/FunctionImport.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#if LLVM_VERSION_MAJOR >= 23
#include "llvm/Transforms/Utils/AssignGUID.h"
#endif

namespace llvm_module_split {

namespace {

bool constantContainsBlockAddress(const llvm::Constant *Root) {
  if (!Root) return false;
  llvm::SmallPtrSet<const llvm::Constant *, 32> Visited;
  llvm::SmallVector<const llvm::Constant *, 16> Stack;
  Stack.push_back(Root);
  while (!Stack.empty()) {
    const llvm::Constant *C = Stack.pop_back_val();
    if (!C || !Visited.insert(C).second) continue;
    if (llvm::isa<llvm::BlockAddress>(C)) return true;
    if (llvm::isa<llvm::GlobalValue>(C)) continue;
    for (const llvm::Use &U : C->operands()) {
      if (const auto *SubC = llvm::dyn_cast<llvm::Constant>(U.get())) {
        if (!Visited.count(SubC)) Stack.push_back(SubC);
      }
    }
  }
  return false;
}

bool functionHasBlockAddressTaken(const llvm::Function &F) {
  for (const llvm::BasicBlock &BB : F) {
    if (const llvm::BlockAddress *BA = llvm::BlockAddress::lookup(&BB)) {
      if (BA->isConstantUsed()) return true;
    }
  }
  return false;
}

bool canImportFunction(const llvm::Function &F, uint64_t insts, unsigned limit,
                       bool skip_cold) {
  if (F.isDeclaration()) return false;
  if (limit == 0 || insts > limit) return false;
  if (F.hasFnAttribute(llvm::Attribute::NoInline)) return false;
  if (skip_cold && F.hasFnAttribute(llvm::Attribute::Cold)) return false;
  if (F.isInterposable()) return false;
  if (functionHasBlockAddressTaken(F)) return false;
  for (const llvm::BasicBlock &BB : F) {
    for (const llvm::Instruction &I : BB) {
      for (const llvm::Use &U : I.operands()) {
        if (const auto *C = llvm::dyn_cast<llvm::Constant>(U.get())) {
          if (constantContainsBlockAddress(C)) return false;
        }
      }
    }
  }
  return true;
}

void ensureAllNamed(llvm::Module &M) {
  unsigned counter = 0;
  auto nameIfNeeded = [&](llvm::GlobalValue &GV) {
    if (GV.hasName()) return;
    GV.setName("__split_unnamed_" + llvm::Twine(counter++));
  };
  for (llvm::Function &F : M) nameIfNeeded(F);
  for (llvm::GlobalVariable &GV : M.globals()) nameIfNeeded(GV);
  for (llvm::GlobalAlias &GA : M.aliases()) nameIfNeeded(GA);
  for (llvm::GlobalIFunc &GI : M.ifuncs()) nameIfNeeded(GI);
}

// Computes a deterministic, path-independent module hash suffix so promoted
// local symbols never collide when linking multiple split modules together.
std::string computePromotedSuffix(const llvm::Module &M) {
  std::vector<std::string> entries;
  for (const llvm::Function &F : M) {
    if (F.isDeclaration()) continue;
    entries.push_back("F:" + F.getName().str() + ":" +
                      std::to_string(countFunctionInstructions(F)));
  }
  for (const llvm::GlobalVariable &G : M.globals()) {
    if (G.isDeclaration()) continue;
    entries.push_back("G:" + G.getName().str());
  }
  for (const llvm::GlobalAlias &GA : M.aliases()) {
    entries.push_back("A:" + GA.getName().str());
  }
  std::sort(entries.begin(), entries.end());

  llvm::MD5 H;
  H.update(M.getSourceFileName());
  H.update("\0");
  for (const std::string &e : entries) {
    H.update(e);
    H.update("\n");
  }
  llvm::MD5::MD5Result R;
  H.final(R);

  char hex[13];
  static const char kHex[] = "0123456789abcdef";
  for (int i = 0; i < 6; ++i) {
    hex[2 * i] = kHex[(R[i] >> 4) & 0xf];
    hex[2 * i + 1] = kHex[R[i] & 0xf];
  }
  hex[12] = '\0';
  return std::string(".__split.") + hex;
}

void copyComdat(llvm::GlobalObject *Dst, const llvm::GlobalObject *Src) {
  const llvm::Comdat *SC = Src->getComdat();
  if (!SC) return;
  llvm::Comdat *DC = Dst->getParent()->getOrInsertComdat(SC->getName());
  DC->setSelectionKind(SC->getSelectionKind());
  Dst->setComdat(DC);
}

struct MaterializePlan {
  unsigned N = 1;
  bool mangle_promoted = true;
  std::string promoted_suffix;
  llvm::DenseMap<const llvm::GlobalValue *,
                 llvm::SmallPtrSet<const llvm::GlobalValue *, 16>>
      gv_refs;
  std::vector<llvm::SmallVector<const llvm::GlobalValue *, 64>> owned_gvs;
  std::vector<llvm::DenseSet<const llvm::Function *>> imported_fns;
  std::vector<llvm::DenseSet<const llvm::GlobalVariable *>>
      imported_avail_consts;
  std::vector<llvm::DenseSet<const llvm::GlobalVariable *>> cloned_priv_consts;
  std::vector<llvm::DenseSet<const llvm::GlobalValue *>> required_decls;
  llvm::DenseSet<const llvm::GlobalValue *> needs_externalization;
  llvm::DenseSet<const llvm::GlobalValue *> originally_non_local;
};

std::string getEmittedName(const llvm::GlobalValue *GV,
                           const MaterializePlan &plan) {
  if (plan.mangle_promoted && GV->hasLocalLinkage() &&
      plan.needs_externalization.count(GV)) {
    return (GV->getName() + plan.promoted_suffix).str();
  }
  return GV->getName().str();
}

MaterializePlan buildMaterializePlan(const llvm::Module &Src,
                                     const PartitionResult &PartRes,
                                     const MaterializeOptions &Opts) {
  MaterializePlan plan;
  plan.N = std::max(1u, static_cast<unsigned>(PartRes.part_weights.size()));
  plan.mangle_promoted = Opts.mangle_promoted;
  if (plan.mangle_promoted) {
    plan.promoted_suffix = computePromotedSuffix(Src);
  }
  plan.owned_gvs.resize(plan.N);
  plan.imported_fns.resize(plan.N);
  plan.imported_avail_consts.resize(plan.N);
  plan.cloned_priv_consts.resize(plan.N);
  plan.required_decls.resize(plan.N);

  const llvm::DataLayout &DL = Src.getDataLayout();

  llvm::DenseMap<const llvm::Function *, uint64_t> fn_insts;
  llvm::DenseMap<const llvm::Function *, bool> fn_importable;
  llvm::DenseMap<const llvm::GlobalVariable *, bool> gv_has_blockaddr;

  auto recordOwned = [&](const llvm::GlobalValue &GV) {
    if (GV.isDeclaration()) return;
    if (!GV.hasLocalLinkage()) plan.originally_non_local.insert(&GV);
    unsigned p = PartRes.gv_to_part.lookup(&GV);
    plan.owned_gvs[p].push_back(&GV);
    collectReferencedGVs(&GV, plan.gv_refs[&GV]);
  };

  for (const llvm::Function &F : Src) {
    recordOwned(F);
    if (!F.isDeclaration()) {
      uint64_t ic = countFunctionInstructions(F);
      fn_insts[&F] = ic;
      fn_importable[&F] =
          !Opts.emit_thinlto &&
          canImportFunction(F, ic, Opts.import_instr_limit,
                            Opts.skip_cold_imports);
    }
  }
  for (const llvm::GlobalVariable &GV : Src.globals()) {
    recordOwned(GV);
    if (!GV.isDeclaration() && GV.hasInitializer()) {
      gv_has_blockaddr[&GV] = constantContainsBlockAddress(GV.getInitializer());
    }
  }
  for (const llvm::GlobalAlias &GA : Src.aliases()) recordOwned(GA);
  for (const llvm::GlobalIFunc &GI : Src.ifuncs()) recordOwned(GI);

  if (!Opts.emit_thinlto && Opts.import_instr_limit > 0 && plan.N > 1) {
    for (unsigned p = 0; p < plan.N; ++p) {
      uint64_t budget = static_cast<uint64_t>(
          static_cast<double>(std::max<uint64_t>(1, PartRes.part_insts[p])) *
          Opts.max_import_ratio);
      budget = std::max<uint64_t>(budget, Opts.import_instr_limit * 4ull);

      llvm::DenseMap<const llvm::Function *, unsigned> callsite_cnt;
      for (const llvm::GlobalValue *GV : plan.owned_gvs[p]) {
        const auto *F = llvm::dyn_cast<llvm::Function>(GV);
        if (!F) continue;
        for (const llvm::BasicBlock &BB : *F) {
          for (const llvm::Instruction &I : BB) {
            const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I);
            if (!CB) continue;
            const llvm::Function *Callee = CB->getCalledFunction();
            if (!Callee || Callee->isDeclaration()) continue;
            if (PartRes.gv_to_part.lookup(Callee) == p) continue;
            if (!fn_importable.lookup(Callee)) continue;
            callsite_cnt[Callee]++;
          }
        }
      }

      struct Cand {
        const llvm::Function *F;
        unsigned callsites;
        uint64_t insts;
        double score;
      };
      std::vector<Cand> cands;
      cands.reserve(callsite_cnt.size());
      for (const auto &[Callee, cnt] : callsite_cnt) {
        uint64_t ic = std::max<uint64_t>(1, fn_insts.lookup(Callee));
        cands.push_back(
            {Callee, cnt, ic, static_cast<double>(cnt) / static_cast<double>(ic)});
      }
      std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.insts != b.insts) return a.insts < b.insts;
        return a.F->getName() < b.F->getName();
      });

      uint64_t used_budget = 0;
      std::vector<const llvm::Function *> depth1_imported;
      for (const auto &c : cands) {
        if (used_budget + c.insts > budget) continue;
        plan.imported_fns[p].insert(c.F);
        depth1_imported.push_back(c.F);
        used_budget += c.insts;
      }

      if (Opts.import_depth2 && used_budget < budget) {
        const unsigned depth2_limit =
            std::max(1u, Opts.import_instr_limit / 2);
        llvm::DenseMap<const llvm::Function *, unsigned> d2_cnt;
        for (const llvm::Function *F : depth1_imported) {
          for (const llvm::BasicBlock &BB : *F) {
            for (const llvm::Instruction &I : BB) {
              const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I);
              if (!CB) continue;
              const llvm::Function *Callee = CB->getCalledFunction();
              if (!Callee || Callee->isDeclaration()) continue;
              if (PartRes.gv_to_part.lookup(Callee) == p) continue;
              if (plan.imported_fns[p].count(Callee)) continue;
              if (!fn_importable.lookup(Callee)) continue;
              if (fn_insts.lookup(Callee) > depth2_limit) continue;
              d2_cnt[Callee]++;
            }
          }
        }
        std::vector<Cand> d2_cands;
        for (const auto &[Callee, cnt] : d2_cnt) {
          uint64_t ic = std::max<uint64_t>(1, fn_insts.lookup(Callee));
          d2_cands.push_back(
              {Callee, cnt, ic,
               static_cast<double>(cnt) / static_cast<double>(ic)});
        }
        std::sort(d2_cands.begin(), d2_cands.end(),
                  [](const Cand &a, const Cand &b) {
                    if (a.score != b.score) return a.score > b.score;
                    return a.F->getName() < b.F->getName();
                  });
        for (const auto &c : d2_cands) {
          if (used_budget + c.insts > budget) continue;
          plan.imported_fns[p].insert(c.F);
          used_budget += c.insts;
        }
      }
    }
  }

  const CloneConstantsMode const_mode =
      Opts.emit_thinlto ? CloneConstantsMode::None : Opts.clone_constants;

  if (const_mode != CloneConstantsMode::None && plan.N > 1) {
    for (unsigned p = 0; p < plan.N; ++p) {
      llvm::SmallVector<const llvm::GlobalValue *, 64> Worklist;
      llvm::DenseSet<const llvm::GlobalValue *> Visited;

      for (const llvm::GlobalValue *GV : plan.owned_gvs[p]) {
        Worklist.push_back(GV);
        Visited.insert(GV);
      }
      for (const llvm::Function *F : plan.imported_fns[p]) {
        Worklist.push_back(F);
        Visited.insert(F);
      }

      while (!Worklist.empty()) {
        const llvm::GlobalValue *Cur = Worklist.pop_back_val();
        auto ref_it = plan.gv_refs.find(Cur);
        if (ref_it == plan.gv_refs.end()) continue;
        for (const llvm::GlobalValue *R : ref_it->second) {
          if (R->isDeclaration()) continue;
          const auto *GVar = llvm::dyn_cast<llvm::GlobalVariable>(R);
          if (!GVar || !GVar->isConstant() || !GVar->hasInitializer()) continue;
          if (PartRes.gv_to_part.lookup(GVar) == p) continue;
          if (gv_has_blockaddr.lookup(GVar)) continue;
          if (GVar->isInterposable()) continue;

          bool cloned = false;
          if (const_mode == CloneConstantsMode::AvailableExternally) {
            cloned = plan.imported_avail_consts[p].insert(GVar).second;
          } else if (const_mode == CloneConstantsMode::PrivateUnnamed) {
            if (GVar->hasGlobalUnnamedAddr() && GVar->hasLocalLinkage() &&
                GVar->getValueType()->isSized() &&
                DL.getTypeAllocSize(GVar->getValueType()) <=
                    Opts.const_clone_bytes) {
              cloned = plan.cloned_priv_consts[p].insert(GVar).second;
            }
          }
          if (cloned && Visited.insert(GVar).second) {
            Worklist.push_back(GVar);
          }
        }
      }
    }
  }

  for (unsigned p = 0; p < plan.N; ++p) {
    auto isLocallyProvidedInP = [&](const llvm::GlobalValue *GV) -> bool {
      if (GV->isDeclaration()) return false;
      if (PartRes.gv_to_part.lookup(GV) == p) return true;
      if (const auto *F = llvm::dyn_cast<llvm::Function>(GV)) {
        if (plan.imported_fns[p].count(F)) return true;
      }
      if (const auto *GVar = llvm::dyn_cast<llvm::GlobalVariable>(GV)) {
        if (plan.imported_avail_consts[p].count(GVar)) return true;
        if (plan.cloned_priv_consts[p].count(GVar)) return true;
      }
      return false;
    };

    auto scanRefsOf = [&](const llvm::GlobalValue *Def) {
      auto it = plan.gv_refs.find(Def);
      if (it == plan.gv_refs.end()) return;
      for (const llvm::GlobalValue *R : it->second) {
        if (isLocallyProvidedInP(R)) {
          if (!R->isDeclaration() && PartRes.gv_to_part.lookup(R) != p) {
            const auto *GVar = llvm::dyn_cast<llvm::GlobalVariable>(R);
            bool is_priv_clone = GVar && plan.cloned_priv_consts[p].count(GVar);
            if (!is_priv_clone) {
              plan.needs_externalization.insert(R);
            }
          }
          continue;
        }
        plan.required_decls[p].insert(R);
        if (!R->isDeclaration() && PartRes.gv_to_part.lookup(R) != p) {
          plan.needs_externalization.insert(R);
        }
      }
    };

    for (const llvm::GlobalValue *GV : plan.owned_gvs[p]) scanRefsOf(GV);
    for (const llvm::Function *F : plan.imported_fns[p]) {
      plan.needs_externalization.insert(F);
      scanRefsOf(F);
    }
    for (const llvm::GlobalVariable *GVar : plan.imported_avail_consts[p]) {
      plan.needs_externalization.insert(GVar);
      scanRefsOf(GVar);
    }
    for (const llvm::GlobalVariable *GVar : plan.cloned_priv_consts[p]) {
      scanRefsOf(GVar);
    }
  }

  return plan;
}

struct GVSliceItem {
  std::string name;
  std::string emitted_name;
  uint32_t order = 0;
  bool is_owned = false;
  bool is_imported_fn = false;
  bool is_avail_const = false;
  bool is_priv_const = false;
  bool src_is_decl = false;
  bool needs_externalization = false;
};

struct PartSlice {
  std::vector<GVSliceItem> globals;
  std::vector<GVSliceItem> functions;
  std::vector<GVSliceItem> aliases;
  std::vector<GVSliceItem> ifuncs;
};

std::vector<PartSlice> buildPartSlices(const llvm::Module &Src,
                                       const MaterializePlan &plan) {
  llvm::DenseMap<const llvm::GlobalValue *, uint32_t> order_map;
  order_map.reserve(Src.size() + Src.global_size() + Src.alias_size() +
                    Src.ifunc_size());
  uint32_t next_ord = 0;
  for (const llvm::GlobalVariable &G : Src.globals()) order_map[&G] = next_ord++;
  for (const llvm::Function &F : Src) order_map[&F] = next_ord++;
  for (const llvm::GlobalAlias &GA : Src.aliases()) order_map[&GA] = next_ord++;
  for (const llvm::GlobalIFunc &GI : Src.ifuncs()) order_map[&GI] = next_ord++;

  std::vector<PartSlice> slices(plan.N);
  for (unsigned p = 0; p < plan.N; ++p) {
    PartSlice &slice = slices[p];
    llvm::DenseSet<const llvm::GlobalValue *> owned_set;
    owned_set.reserve(plan.owned_gvs[p].size() * 2 + 1);
    for (const llvm::GlobalValue *GV : plan.owned_gvs[p]) {
      owned_set.insert(GV);
    }

    llvm::DenseSet<const llvm::GlobalValue *> seen;
    seen.reserve((plan.owned_gvs[p].size() + plan.imported_fns[p].size() +
                  plan.imported_avail_consts[p].size() +
                  plan.cloned_priv_consts[p].size() +
                  plan.required_decls[p].size()) *
                     2 +
                 1);

    auto addGV = [&](const llvm::GlobalValue *GV) {
      if (!seen.insert(GV).second) return;
      GVSliceItem item;
      item.name = GV->getName().str();
      item.emitted_name = getEmittedName(GV, plan);
      item.order = order_map.lookup(GV);
      item.is_owned = owned_set.count(GV) != 0;
      item.src_is_decl = GV->isDeclaration();
      item.needs_externalization = plan.needs_externalization.count(GV) != 0;
      if (const auto *F = llvm::dyn_cast<llvm::Function>(GV)) {
        item.is_imported_fn =
            !item.is_owned && plan.imported_fns[p].count(F) != 0;
        slice.functions.push_back(std::move(item));
      } else if (const auto *GVar = llvm::dyn_cast<llvm::GlobalVariable>(GV)) {
        item.is_avail_const =
            !item.is_owned && plan.imported_avail_consts[p].count(GVar) != 0;
        item.is_priv_const =
            !item.is_owned && plan.cloned_priv_consts[p].count(GVar) != 0;
        slice.globals.push_back(std::move(item));
      } else if (llvm::isa<llvm::GlobalAlias>(GV)) {
        slice.aliases.push_back(std::move(item));
      } else if (llvm::isa<llvm::GlobalIFunc>(GV)) {
        slice.ifuncs.push_back(std::move(item));
      }
    };

    for (const llvm::GlobalValue *GV : plan.owned_gvs[p]) addGV(GV);
    for (const llvm::Function *F : plan.imported_fns[p]) addGV(F);
    for (const llvm::GlobalVariable *GVar : plan.imported_avail_consts[p]) {
      addGV(GVar);
    }
    for (const llvm::GlobalVariable *GVar : plan.cloned_priv_consts[p]) {
      addGV(GVar);
    }
    for (const llvm::GlobalValue *GV : plan.required_decls[p]) addGV(GV);

    auto byOrder = [](const GVSliceItem &a, const GVSliceItem &b) {
      return a.order < b.order;
    };
    std::sort(slice.globals.begin(), slice.globals.end(), byOrder);
    std::sort(slice.functions.begin(), slice.functions.end(), byOrder);
    std::sort(slice.aliases.begin(), slice.aliases.end(), byOrder);
    std::sort(slice.ifuncs.begin(), slice.ifuncs.end(), byOrder);
  }
  return slices;
}

std::unique_ptr<llvm::Module> buildSinglePartitionModuleFromSlice(
    llvm::Module &Src, unsigned part_id, const PartSlice &slice,
    PartitionMaterializeStats *out_pstats, std::string *out_error = nullptr) {
  std::unique_ptr<llvm::Module> MPart = std::make_unique<llvm::Module>(
      Src.getModuleIdentifier() + ".part" + std::to_string(part_id),
      Src.getContext());
  MPart->setSourceFileName(Src.getSourceFileName());
  MPart->setDataLayout(Src.getDataLayout());
  MPart->setTargetTriple(Src.getTargetTriple());
  if (part_id == 0) {
    MPart->setModuleInlineAsm(Src.getModuleInlineAsm());
  }

  llvm::ValueToValueMapTy VMap;
  PartitionMaterializeStats pstats;
  pstats.part_id = part_id;

  std::vector<const llvm::GlobalVariable *> resolved_globals;
  resolved_globals.reserve(slice.globals.size());
  for (const GVSliceItem &item : slice.globals) {
    auto *G = llvm::cast<llvm::GlobalVariable>(Src.getNamedValue(item.name));
    resolved_globals.push_back(G);
    auto *NewGV = new llvm::GlobalVariable(
        *MPart, G->getValueType(), G->isConstant(), G->getLinkage(),
        /*Initializer=*/nullptr, item.emitted_name,
        /*InsertBefore=*/nullptr, G->getThreadLocalMode(),
        G->getType()->getAddressSpace(), G->isExternallyInitialized());
    NewGV->copyAttributesFrom(G);
    VMap[G] = NewGV;
  }

  std::vector<llvm::Function *> resolved_functions;
  resolved_functions.reserve(slice.functions.size());
  for (const GVSliceItem &item : slice.functions) {
    auto *F = llvm::cast<llvm::Function>(Src.getNamedValue(item.name));
    resolved_functions.push_back(F);
    auto *NF = llvm::Function::Create(
        F->getFunctionType(), F->getLinkage(), F->getAddressSpace(),
        item.emitted_name, MPart.get());
    NF->copyAttributesFrom(F);
    VMap[F] = NF;
  }

  std::vector<const llvm::GlobalAlias *> resolved_aliases;
  resolved_aliases.reserve(slice.aliases.size());
  for (const GVSliceItem &item : slice.aliases) {
    auto *GA = llvm::cast<llvm::GlobalAlias>(Src.getNamedValue(item.name));
    resolved_aliases.push_back(GA);
    if (item.is_owned) {
      auto *NGA = llvm::GlobalAlias::create(
          GA->getValueType(), GA->getType()->getPointerAddressSpace(),
          GA->getLinkage(), item.emitted_name, MPart.get());
      NGA->copyAttributesFrom(GA);
      VMap[GA] = NGA;
    } else {
      llvm::GlobalValue *DeclGV = nullptr;
      if (GA->getValueType()->isFunctionTy()) {
        DeclGV = llvm::Function::Create(
            llvm::cast<llvm::FunctionType>(GA->getValueType()),
            llvm::GlobalValue::ExternalLinkage, GA->getAddressSpace(),
            item.emitted_name, MPart.get());
      } else {
        DeclGV = new llvm::GlobalVariable(
            *MPart, GA->getValueType(), /*isConstant=*/false,
            llvm::GlobalValue::ExternalLinkage, /*Initializer=*/nullptr,
            item.emitted_name, /*InsertBefore=*/nullptr,
            GA->getThreadLocalMode(), GA->getType()->getAddressSpace());
      }
      if (GA->hasLocalLinkage()) {
        DeclGV->setVisibility(llvm::GlobalValue::HiddenVisibility);
      } else {
        DeclGV->setVisibility(GA->getVisibility());
      }
      VMap[GA] = DeclGV;
    }
  }

  std::vector<const llvm::GlobalIFunc *> resolved_ifuncs;
  resolved_ifuncs.reserve(slice.ifuncs.size());
  for (const GVSliceItem &item : slice.ifuncs) {
    auto *GI = llvm::cast<llvm::GlobalIFunc>(Src.getNamedValue(item.name));
    resolved_ifuncs.push_back(GI);
    if (item.is_owned) {
      auto *NGI = llvm::GlobalIFunc::create(
          GI->getValueType(), GI->getAddressSpace(), GI->getLinkage(),
          item.emitted_name, /*Resolver=*/nullptr, MPart.get());
      NGI->copyAttributesFrom(GI);
      VMap[GI] = NGI;
    } else {
      auto *DeclF = llvm::Function::Create(
          llvm::cast<llvm::FunctionType>(GI->getValueType()),
          llvm::GlobalValue::ExternalLinkage, GI->getAddressSpace(),
          item.emitted_name, MPart.get());
      if (GI->hasLocalLinkage()) {
        DeclF->setVisibility(llvm::GlobalValue::HiddenVisibility);
      } else {
        DeclF->setVisibility(GI->getVisibility());
      }
      VMap[GI] = DeclF;
    }
  }

  for (size_t i = 0; i < slice.functions.size(); ++i) {
    const GVSliceItem &item = slice.functions[i];
    llvm::Function *F = resolved_functions[i];
    auto *NF = llvm::cast<llvm::Function>(VMap[F]);

    if (item.src_is_decl) {
      pstats.decl_fns++;
      llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 2> MDs;
      F->getAllMetadata(MDs);
      for (auto [Kind, Node] : MDs) {
        if (Kind == llvm::LLVMContext::MD_dbg) continue;
        NF->addMetadata(Kind, *llvm::MapMetadata(Node, VMap));
      }
      continue;
    }

    if (!item.is_owned && !item.is_imported_fn) {
      pstats.decl_fns++;
      NF->setLinkage(llvm::GlobalValue::ExternalLinkage);
      if (F->hasLocalLinkage()) {
        NF->setVisibility(llvm::GlobalValue::HiddenVisibility);
      }
      NF->setPersonalityFn(nullptr);
      NF->setPrefixData(nullptr);
      NF->setPrologueData(nullptr);
      NF->setComdat(nullptr);
      continue;
    }

    if (F->isMaterializable()) {
      if (llvm::Error E = F->materialize()) {
        std::string msg =
            "Failed to materialize function " + item.name + ": " +
            llvm::toString(std::move(E));
        if (out_error) {
          *out_error = std::move(msg);
          return nullptr;
        }
        llvm::report_fatal_error(llvm::Twine(msg));
      }
    }

    llvm::Function::arg_iterator DestI = NF->arg_begin();
    for (const llvm::Argument &Arg : F->args()) {
      DestI->setName(Arg.getName());
      VMap[&Arg] = &*DestI++;
    }

    llvm::SmallVector<llvm::ReturnInst *, 8> Returns;
    llvm::CloneFunctionInto(NF, F, VMap,
                            llvm::CloneFunctionChangeType::ClonedModule,
                            Returns);
    if (F->hasPersonalityFn()) {
      NF->setPersonalityFn(llvm::cast<llvm::Constant>(
          llvm::MapValue(F->getPersonalityFn(), VMap)));
    }
    if (F->hasPrefixData()) {
      NF->setPrefixData(
          llvm::cast<llvm::Constant>(llvm::MapValue(F->getPrefixData(), VMap)));
    }
    if (F->hasPrologueData()) {
      NF->setPrologueData(llvm::cast<llvm::Constant>(
          llvm::MapValue(F->getPrologueData(), VMap)));
    }

    // Apply final linkage, visibility, and comdat AFTER CloneFunctionInto so
    // cloned source attributes cannot overwrite promoted HiddenVisibility.
    if (item.is_owned) {
      pstats.owned_fns++;
      if (F->hasLocalLinkage()) {
        if (item.needs_externalization) {
          NF->setLinkage(llvm::GlobalValue::ExternalLinkage);
          NF->setVisibility(llvm::GlobalValue::HiddenVisibility);
          pstats.externalized_fns++;
        } else {
          pstats.private_fns_kept++;
        }
      }
      copyComdat(NF, F);
    } else {
      pstats.imported_fns++;
      pstats.imported_fn_insts += countFunctionInstructions(*F);
      NF->setLinkage(llvm::GlobalValue::AvailableExternallyLinkage);
      if (F->hasLocalLinkage()) {
        NF->setVisibility(llvm::GlobalValue::HiddenVisibility);
      }
      NF->setComdat(nullptr);
    }
  }

  for (size_t i = 0; i < slice.aliases.size(); ++i) {
    const GVSliceItem &item = slice.aliases[i];
    if (!item.is_owned) continue;
    const llvm::GlobalAlias *GA = resolved_aliases[i];
    pstats.owned_aliases++;
    auto *NGA = llvm::cast<llvm::GlobalAlias>(VMap[GA]);
    if (GA->hasLocalLinkage() && item.needs_externalization) {
      NGA->setLinkage(llvm::GlobalValue::ExternalLinkage);
      NGA->setVisibility(llvm::GlobalValue::HiddenVisibility);
    }
    if (const llvm::Constant *Aliasee = GA->getAliasee()) {
      NGA->setAliasee(
          llvm::cast<llvm::Constant>(llvm::MapValue(Aliasee, VMap)));
    }
  }

  for (size_t i = 0; i < slice.ifuncs.size(); ++i) {
    const GVSliceItem &item = slice.ifuncs[i];
    if (!item.is_owned) continue;
    const llvm::GlobalIFunc *GI = resolved_ifuncs[i];
    auto *NGI = llvm::cast<llvm::GlobalIFunc>(VMap[GI]);
    if (GI->hasLocalLinkage() && item.needs_externalization) {
      NGI->setLinkage(llvm::GlobalValue::ExternalLinkage);
      NGI->setVisibility(llvm::GlobalValue::HiddenVisibility);
    }
    if (const llvm::Constant *Resolver = GI->getResolver()) {
      NGI->setResolver(
          llvm::cast<llvm::Constant>(llvm::MapValue(Resolver, VMap)));
    }
  }

  for (size_t i = 0; i < slice.globals.size(); ++i) {
    const GVSliceItem &item = slice.globals[i];
    const llvm::GlobalVariable *G = resolved_globals[i];
    auto *NGV = llvm::cast<llvm::GlobalVariable>(VMap[G]);

    if (item.src_is_decl) {
      pstats.decl_gvs++;
      continue;
    }

    if (!item.is_owned && !item.is_avail_const && !item.is_priv_const) {
      pstats.decl_gvs++;
      NGV->setLinkage(llvm::GlobalValue::ExternalLinkage);
      if (G->hasLocalLinkage()) {
        NGV->setVisibility(llvm::GlobalValue::HiddenVisibility);
      }
      NGV->setComdat(nullptr);
      continue;
    }

    if (item.is_owned) {
      pstats.owned_gvs++;
      if (G->hasLocalLinkage()) {
        if (item.needs_externalization) {
          NGV->setLinkage(llvm::GlobalValue::ExternalLinkage);
          NGV->setVisibility(llvm::GlobalValue::HiddenVisibility);
          pstats.externalized_gvs++;
        } else {
          pstats.private_gvs_kept++;
        }
      }
      if (G->hasInitializer()) {
        NGV->setInitializer(llvm::cast<llvm::Constant>(
            llvm::MapValue(G->getInitializer(), VMap)));
      }
      copyComdat(NGV, G);
    } else if (item.is_avail_const) {
      pstats.imported_consts++;
      NGV->setLinkage(llvm::GlobalValue::AvailableExternallyLinkage);
      if (G->hasLocalLinkage()) {
        NGV->setVisibility(llvm::GlobalValue::HiddenVisibility);
      }
      NGV->setComdat(nullptr);
      if (G->hasInitializer()) {
        NGV->setInitializer(llvm::cast<llvm::Constant>(
            llvm::MapValue(G->getInitializer(), VMap)));
      }
    } else {
      pstats.cloned_private_consts++;
      NGV->setLinkage(llvm::GlobalValue::PrivateLinkage);
      NGV->setVisibility(llvm::GlobalValue::DefaultVisibility);
      NGV->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
      NGV->setComdat(nullptr);
      if (G->hasInitializer()) {
        NGV->setInitializer(llvm::cast<llvm::Constant>(
            llvm::MapValue(G->getInitializer(), VMap)));
      }
    }

    llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 2> MDs;
    G->getAllMetadata(MDs);
    for (auto [Kind, Node] : MDs) {
      if (Kind == llvm::LLVMContext::MD_dbg && !item.is_owned) continue;
      NGV->addMetadata(Kind, *llvm::MapMetadata(Node, VMap));
    }
  }

  for (const llvm::NamedMDNode &NMD : Src.named_metadata()) {
    llvm::NamedMDNode *NewNMD = MPart->getOrInsertNamedMetadata(NMD.getName());
    for (const llvm::MDNode *N : NMD.operands()) {
      NewNMD->addOperand(llvm::MapMetadata(N, VMap, llvm::RF_IgnoreMissingLocals));
    }
  }

  if (out_pstats) *out_pstats = pstats;
  return MPart;
}

unsigned resolveWorkerThreads(const llvm::Module &Src, unsigned num_parts,
                              unsigned requested_threads) {
  if (num_parts <= 1) return 1;
  if (requested_threads > 0) {
    return std::max(1u, std::min(requested_threads, num_parts));
  }
  unsigned defined_fns = 0;
  for (const llvm::Function &F : Src) {
    if (!F.isDeclaration()) {
      if (++defined_fns >= 128) break;
    }
  }
  if (defined_fns < 128) return 1;
  unsigned hw = llvm::hardware_concurrency().compute_thread_count();
  return std::max(1u, std::min<unsigned>({hw, num_parts, 8u}));
}

bool writePartitionModule(llvm::Module &MPart, unsigned part_id,
                          const std::string &out_path,
                          const MaterializeOptions &Opts,
                          PartitionMaterializeStats &pstats,
                          double *out_verify_ms, double *out_write_ms,
                          std::string *out_error) {
  if (Opts.verify) {
    auto tv0 = std::chrono::steady_clock::now();
    std::string verify_buf;
    llvm::raw_string_ostream verify_os(verify_buf);
    if (llvm::verifyModule(MPart, &verify_os)) {
      verify_os.flush();
      std::string msg = "Broken module in partition " +
                        std::to_string(part_id) + ":\n" + verify_buf;
      if (out_error) {
        *out_error = std::move(msg);
        return false;
      }
      llvm::report_fatal_error(llvm::Twine(msg));
    }
    auto tv1 = std::chrono::steady_clock::now();
    if (out_verify_ms) {
      *out_verify_ms +=
          std::chrono::duration<double, std::milli>(tv1 - tv0).count();
    }
  }

  auto tw0 = std::chrono::steady_clock::now();
  std::error_code EC;
  llvm::ToolOutputFile Out(out_path, EC, llvm::sys::fs::OF_None);
  if (EC) {
    std::string msg =
        "Failed to open output " + out_path + ": " + EC.message();
    if (out_error) {
      *out_error = std::move(msg);
      return false;
    }
    llvm::report_fatal_error(llvm::Twine(msg));
  }

  if (Opts.emit_thinlto) {
#if LLVM_VERSION_MAJOR >= 23
    llvm::AssignGUIDPass::runOnModule(MPart);
#endif
    llvm::ProfileSummaryInfo PSI(MPart);
    llvm::ModuleSummaryIndex Index = llvm::buildModuleSummaryIndex(
        MPart,
        [](const llvm::Function &) -> llvm::BlockFrequencyInfo * {
          return nullptr;
        },
        &PSI);
    llvm::WriteBitcodeToFile(MPart, Out.os(),
                             /*ShouldPreserveUseListOrder=*/false, &Index,
                             /*GenerateHash=*/true);
  } else {
    llvm::WriteBitcodeToFile(MPart, Out.os());
  }
  Out.os().flush();
  pstats.bc_bytes = Out.os().tell();
  Out.keep();

  auto tw1 = std::chrono::steady_clock::now();
  if (out_write_ms) {
    *out_write_ms +=
        std::chrono::duration<double, std::milli>(tw1 - tw0).count();
  }
  return true;
}

void materializeAndWriteInPlaceSplice(
    llvm::Module &Src, const std::vector<PartSlice> &slices,
    const MaterializeOptions &Opts, const std::vector<std::string> &OutputPaths,
    unsigned worker_threads, MaterializeStats &stats) {
  const unsigned N = static_cast<unsigned>(slices.size());
  auto tm0 = std::chrono::steady_clock::now();

  struct ComdatInfo {
    std::string name;
    llvm::Comdat::SelectionKind kind;
  };

  llvm::DenseMap<const llvm::GlobalVariable *, llvm::Constant *> orig_init;
  llvm::DenseMap<const llvm::GlobalAlias *, llvm::Constant *> orig_aliasee;
  llvm::DenseMap<const llvm::GlobalIFunc *, llvm::Constant *> orig_resolver;
  llvm::DenseMap<const llvm::GlobalObject *, ComdatInfo> orig_comdat;
  llvm::DenseMap<const llvm::GlobalValue *, bool> orig_is_local;
  llvm::DenseMap<const llvm::GlobalValue *, llvm::GlobalValue::LinkageTypes>
      orig_linkage;
  llvm::DenseMap<const llvm::GlobalValue *, llvm::GlobalValue::VisibilityTypes>
      orig_vis;

  auto recordComdat = [&](const llvm::GlobalObject &GO) {
    if (const llvm::Comdat *C = GO.getComdat()) {
      orig_comdat[&GO] = {C->getName().str(), C->getSelectionKind()};
    }
  };

  for (llvm::GlobalVariable &G : Src.globals()) {
    orig_is_local[&G] = G.hasLocalLinkage();
    orig_linkage[&G] = G.getLinkage();
    orig_vis[&G] = G.getVisibility();
    if (G.hasInitializer()) orig_init[&G] = G.getInitializer();
    recordComdat(G);
  }
  for (llvm::Function &F : Src) {
    orig_is_local[&F] = F.hasLocalLinkage();
    orig_linkage[&F] = F.getLinkage();
    orig_vis[&F] = F.getVisibility();
    recordComdat(F);
  }
  for (llvm::GlobalAlias &GA : Src.aliases()) {
    orig_is_local[&GA] = GA.hasLocalLinkage();
    orig_linkage[&GA] = GA.getLinkage();
    orig_vis[&GA] = GA.getVisibility();
    orig_aliasee[&GA] = GA.getAliasee();
  }
  for (llvm::GlobalIFunc &GI : Src.ifuncs()) {
    orig_is_local[&GI] = GI.hasLocalLinkage();
    orig_linkage[&GI] = GI.getLinkage();
    orig_vis[&GI] = GI.getVisibility();
    orig_resolver[&GI] = GI.getResolver();
  }

  struct NamedMDSnapshot {
    std::string name;
    llvm::SmallVector<llvm::MDNode *, 8> ops;
  };
  std::vector<NamedMDSnapshot> named_mds;
  for (llvm::NamedMDNode &NMD : Src.named_metadata()) {
    NamedMDSnapshot snap;
    snap.name = NMD.getName().str();
    for (llvm::MDNode *Op : NMD.operands()) snap.ops.push_back(Op);
    named_mds.push_back(std::move(snap));
  }

  // Resolve all GV pointers from Src BEFORE any splice mutates Src's symtab.
  struct ResolvedPart {
    std::vector<llvm::GlobalVariable *> globals;
    std::vector<llvm::Function *> functions;
    std::vector<llvm::GlobalAlias *> aliases;
    std::vector<llvm::GlobalIFunc *> ifuncs;
  };
  std::vector<ResolvedPart> resolved(N);
  for (unsigned p = 0; p < N; ++p) {
    resolved[p].globals.reserve(slices[p].globals.size());
    for (const GVSliceItem &item : slices[p].globals) {
      resolved[p].globals.push_back(
          llvm::cast<llvm::GlobalVariable>(Src.getNamedValue(item.name)));
    }
    resolved[p].functions.reserve(slices[p].functions.size());
    for (const GVSliceItem &item : slices[p].functions) {
      resolved[p].functions.push_back(
          llvm::cast<llvm::Function>(Src.getNamedValue(item.name)));
    }
    resolved[p].aliases.reserve(slices[p].aliases.size());
    for (const GVSliceItem &item : slices[p].aliases) {
      resolved[p].aliases.push_back(
          llvm::cast<llvm::GlobalAlias>(Src.getNamedValue(item.name)));
    }
    resolved[p].ifuncs.reserve(slices[p].ifuncs.size());
    for (const GVSliceItem &item : slices[p].ifuncs) {
      resolved[p].ifuncs.push_back(
          llvm::cast<llvm::GlobalIFunc>(Src.getNamedValue(item.name)));
    }
  }

  const std::string src_id = Src.getModuleIdentifier();
  const std::string src_filename = Src.getSourceFileName();
  const llvm::DataLayout src_dl = Src.getDataLayout();
  const auto src_triple = Src.getTargetTriple();
  llvm::LLVMContext &Ctx = Src.getContext();

  std::vector<std::unique_ptr<llvm::Module>> MParts(N);
  std::vector<llvm::ValueToValueMapTy> VMaps(N);
  std::vector<llvm::DenseMap<const llvm::GlobalValue *, llvm::GlobalValue *>>
      NonOwnedMaps(N);

  // Pass 1: Create MParts, splice owned GVs in exact module order, and create
  // non-owned declarations / constant clones using unmodified original metadata.
  for (unsigned p = 0; p < N; ++p) {
    auto MPart = std::make_unique<llvm::Module>(
        src_id + ".part" + std::to_string(p), Ctx);
    MPart->setSourceFileName(src_filename);
    MPart->setDataLayout(src_dl);
    MPart->setTargetTriple(src_triple);
    if (p == 0) {
      MPart->setModuleInlineAsm(Src.getModuleInlineAsm());
    }

    auto &VMap = VMaps[p];
    auto &NonOwned = NonOwnedMaps[p];
    auto &pstats = stats.parts[p];
    pstats.part_id = p;

    for (size_t i = 0; i < slices[p].globals.size(); ++i) {
      const GVSliceItem &item = slices[p].globals[i];
      llvm::GlobalVariable *G = resolved[p].globals[i];
      if (item.is_owned) {
        G->removeFromParent();
        MPart->insertGlobalVariable(G);
        VMap[G] = G;
      } else {
        auto *NewGV = new llvm::GlobalVariable(
            *MPart, G->getValueType(), G->isConstant(), orig_linkage[G],
            /*Initializer=*/nullptr, item.emitted_name,
            /*InsertBefore=*/nullptr, G->getThreadLocalMode(),
            G->getType()->getAddressSpace(), G->isExternallyInitialized());
        NewGV->copyAttributesFrom(G);
        NewGV->setVisibility(orig_vis[G]);
        VMap[G] = NewGV;
        NonOwned[G] = NewGV;
      }
    }

    for (size_t i = 0; i < slices[p].functions.size(); ++i) {
      const GVSliceItem &item = slices[p].functions[i];
      llvm::Function *F = resolved[p].functions[i];
      if (item.is_owned) {
        F->removeFromParent();
        MPart->getFunctionList().push_back(F);
        VMap[F] = F;
      } else {
        auto *NF = llvm::Function::Create(
            F->getFunctionType(), orig_linkage[F], F->getAddressSpace(),
            item.emitted_name, MPart.get());
        NF->copyAttributesFrom(F);
        NF->setVisibility(orig_vis[F]);
        VMap[F] = NF;
        NonOwned[F] = NF;
      }
    }

    for (size_t i = 0; i < slices[p].aliases.size(); ++i) {
      const GVSliceItem &item = slices[p].aliases[i];
      llvm::GlobalAlias *GA = resolved[p].aliases[i];
      if (item.is_owned) {
        GA->removeFromParent();
        MPart->insertAlias(GA);
        VMap[GA] = GA;
      } else {
        llvm::GlobalValue *DeclGV = nullptr;
        if (GA->getValueType()->isFunctionTy()) {
          DeclGV = llvm::Function::Create(
              llvm::cast<llvm::FunctionType>(GA->getValueType()),
              llvm::GlobalValue::ExternalLinkage, GA->getAddressSpace(),
              item.emitted_name, MPart.get());
        } else {
          DeclGV = new llvm::GlobalVariable(
              *MPart, GA->getValueType(), /*isConstant=*/false,
              llvm::GlobalValue::ExternalLinkage, /*Initializer=*/nullptr,
              item.emitted_name, /*InsertBefore=*/nullptr,
              GA->getThreadLocalMode(), GA->getType()->getAddressSpace());
        }
        if (orig_is_local[GA]) {
          DeclGV->setVisibility(llvm::GlobalValue::HiddenVisibility);
        } else {
          DeclGV->setVisibility(orig_vis[GA]);
        }
        VMap[GA] = DeclGV;
        NonOwned[GA] = DeclGV;
      }
    }

    for (size_t i = 0; i < slices[p].ifuncs.size(); ++i) {
      const GVSliceItem &item = slices[p].ifuncs[i];
      llvm::GlobalIFunc *GI = resolved[p].ifuncs[i];
      if (item.is_owned) {
        GI->removeFromParent();
        MPart->insertIFunc(GI);
        VMap[GI] = GI;
      } else {
        auto *DeclF = llvm::Function::Create(
            llvm::cast<llvm::FunctionType>(GI->getValueType()),
            llvm::GlobalValue::ExternalLinkage, GI->getAddressSpace(),
            item.emitted_name, MPart.get());
        if (orig_is_local[GI]) {
          DeclF->setVisibility(llvm::GlobalValue::HiddenVisibility);
        } else {
          DeclF->setVisibility(orig_vis[GI]);
        }
        VMap[GI] = DeclF;
        NonOwned[GI] = DeclF;
      }
    }

    MParts[p] = std::move(MPart);
  }

  // Pass 2: Apply final names, linkages, visibilities, comdats, and remap
  // cross-partition GV references in place.
  const llvm::RemapFlags kRemapFlags =
      llvm::RF_NoModuleLevelChanges | llvm::RF_IgnoreMissingLocals;

  auto reseatComdat = [&](llvm::Module &M, llvm::GlobalObject *GO) {
    auto it = orig_comdat.find(GO);
    if (it == orig_comdat.end()) {
      GO->setComdat(nullptr);
      return;
    }
    llvm::Comdat *DC = M.getOrInsertComdat(it->second.name);
    DC->setSelectionKind(it->second.kind);
    GO->setComdat(DC);
  };

  for (unsigned p = 0; p < N; ++p) {
    llvm::Module &MPart = *MParts[p];
    auto &VMap = VMaps[p];
    const auto &NonOwned = NonOwnedMaps[p];
    auto &pstats = stats.parts[p];
    const bool has_non_owned = !NonOwned.empty();

    auto remapValueFast = [&](llvm::Value *V) -> llvm::Value * {
      if (auto *GV = llvm::dyn_cast<llvm::GlobalValue>(V)) {
        auto it = NonOwned.find(GV);
        return it != NonOwned.end() ? it->second : V;
      }
      if (auto *C = llvm::dyn_cast<llvm::Constant>(V)) {
        if (llvm::isa<llvm::ConstantData>(C)) return V;
        return llvm::MapValue(C, VMap, kRemapFlags);
      }
      if (auto *MAV = llvm::dyn_cast<llvm::MetadataAsValue>(V)) {
        if (auto *VAM =
                llvm::dyn_cast<llvm::ValueAsMetadata>(MAV->getMetadata())) {
          llvm::Value *Inner = VAM->getValue();
          if (auto *GV = llvm::dyn_cast<llvm::GlobalValue>(Inner)) {
            auto it = NonOwned.find(GV);
            if (it != NonOwned.end()) {
              return llvm::MetadataAsValue::get(
                  Ctx, llvm::ValueAsMetadata::get(it->second));
            }
          } else if (auto *C = llvm::dyn_cast<llvm::Constant>(Inner)) {
            if (!llvm::isa<llvm::ConstantData>(C)) {
              llvm::Value *Mapped = llvm::MapValue(C, VMap, kRemapFlags);
              if (Mapped != C) {
                return llvm::MetadataAsValue::get(
                    Ctx, llvm::ValueAsMetadata::get(Mapped));
              }
            }
          }
        }
      }
      return V;
    };

    for (size_t i = 0; i < slices[p].functions.size(); ++i) {
      const GVSliceItem &item = slices[p].functions[i];
      llvm::Function *F = resolved[p].functions[i];
      if (item.src_is_decl) {
        pstats.decl_fns++;
        auto *NF = llvm::cast<llvm::Function>(VMap[F]);
        llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 2> MDs;
        F->getAllMetadata(MDs);
        for (auto [Kind, Node] : MDs) {
          if (Kind == llvm::LLVMContext::MD_dbg) continue;
          NF->addMetadata(Kind, *llvm::MapMetadata(Node, VMap, kRemapFlags));
        }
        continue;
      }
      if (!item.is_owned) {
        pstats.decl_fns++;
        auto *NF = llvm::cast<llvm::Function>(VMap[F]);
        NF->setLinkage(llvm::GlobalValue::ExternalLinkage);
        if (orig_is_local[F]) {
          NF->setVisibility(llvm::GlobalValue::HiddenVisibility);
        }
        NF->setPersonalityFn(nullptr);
        NF->setPrefixData(nullptr);
        NF->setPrologueData(nullptr);
        NF->setComdat(nullptr);
        continue;
      }

      pstats.owned_fns++;
      if (F->getName() != item.emitted_name) F->setName(item.emitted_name);
      if (orig_is_local[F]) {
        if (item.needs_externalization) {
          F->setLinkage(llvm::GlobalValue::ExternalLinkage);
          F->setVisibility(llvm::GlobalValue::HiddenVisibility);
          pstats.externalized_fns++;
        } else {
          pstats.private_fns_kept++;
        }
      }
      reseatComdat(MPart, F);

      if (has_non_owned) {
        for (llvm::BasicBlock &BB : *F) {
          for (llvm::Instruction &I : BB) {
            for (llvm::Use &U : I.operands()) {
              llvm::Value *OldV = U.get();
              llvm::Value *NewV = remapValueFast(OldV);
              if (NewV != OldV) U.set(NewV);
            }
            if (I.hasDbgRecords()) {
              llvm::RemapDbgRecordRange(&MPart, I.getDbgRecordRange(), VMap,
                                        kRemapFlags);
            }
          }
        }
        if (F->hasPersonalityFn()) {
          F->setPersonalityFn(llvm::cast<llvm::Constant>(
              llvm::MapValue(F->getPersonalityFn(), VMap, kRemapFlags)));
        }
        if (F->hasPrefixData()) {
          F->setPrefixData(llvm::cast<llvm::Constant>(
              llvm::MapValue(F->getPrefixData(), VMap, kRemapFlags)));
        }
        if (F->hasPrologueData()) {
          F->setPrologueData(llvm::cast<llvm::Constant>(
              llvm::MapValue(F->getPrologueData(), VMap, kRemapFlags)));
        }
      }
    }

    for (size_t i = 0; i < slices[p].aliases.size(); ++i) {
      const GVSliceItem &item = slices[p].aliases[i];
      if (!item.is_owned) continue;
      llvm::GlobalAlias *GA = resolved[p].aliases[i];
      pstats.owned_aliases++;
      if (GA->getName() != item.emitted_name) GA->setName(item.emitted_name);
      if (orig_is_local[GA] && item.needs_externalization) {
        GA->setLinkage(llvm::GlobalValue::ExternalLinkage);
        GA->setVisibility(llvm::GlobalValue::HiddenVisibility);
      }
      if (llvm::Constant *Aliasee = orig_aliasee.lookup(GA)) {
        if (has_non_owned) {
          GA->setAliasee(llvm::cast<llvm::Constant>(
              llvm::MapValue(Aliasee, VMap, kRemapFlags)));
        }
      }
    }

    for (size_t i = 0; i < slices[p].ifuncs.size(); ++i) {
      const GVSliceItem &item = slices[p].ifuncs[i];
      if (!item.is_owned) continue;
      llvm::GlobalIFunc *GI = resolved[p].ifuncs[i];
      if (GI->getName() != item.emitted_name) GI->setName(item.emitted_name);
      if (orig_is_local[GI] && item.needs_externalization) {
        GI->setLinkage(llvm::GlobalValue::ExternalLinkage);
        GI->setVisibility(llvm::GlobalValue::HiddenVisibility);
      }
      if (llvm::Constant *Resolver = orig_resolver.lookup(GI)) {
        if (has_non_owned) {
          GI->setResolver(llvm::cast<llvm::Constant>(
              llvm::MapValue(Resolver, VMap, kRemapFlags)));
        }
      }
    }

    for (size_t i = 0; i < slices[p].globals.size(); ++i) {
      const GVSliceItem &item = slices[p].globals[i];
      llvm::GlobalVariable *G = resolved[p].globals[i];
      if (item.src_is_decl) {
        pstats.decl_gvs++;
        continue;
      }
      if (item.is_owned) {
        pstats.owned_gvs++;
        if (G->getName() != item.emitted_name) G->setName(item.emitted_name);
        if (orig_is_local[G]) {
          if (item.needs_externalization) {
            G->setLinkage(llvm::GlobalValue::ExternalLinkage);
            G->setVisibility(llvm::GlobalValue::HiddenVisibility);
            pstats.externalized_gvs++;
          } else {
            pstats.private_gvs_kept++;
          }
        }
        reseatComdat(MPart, G);
        if (llvm::Constant *Init = orig_init.lookup(G)) {
          if (has_non_owned) {
            llvm::Constant *Mapped = llvm::cast<llvm::Constant>(
                llvm::MapValue(Init, VMap, kRemapFlags));
            if (Mapped != Init) G->setInitializer(Mapped);
          }
        }
      } else if (item.is_avail_const) {
        auto *NGV = llvm::cast<llvm::GlobalVariable>(VMap[G]);
        pstats.imported_consts++;
        NGV->setLinkage(llvm::GlobalValue::AvailableExternallyLinkage);
        if (orig_is_local[G]) {
          NGV->setVisibility(llvm::GlobalValue::HiddenVisibility);
        }
        NGV->setComdat(nullptr);
        if (llvm::Constant *Init = orig_init.lookup(G)) {
          NGV->setInitializer(llvm::cast<llvm::Constant>(
              llvm::MapValue(Init, VMap, kRemapFlags)));
        }
        llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 2> MDs;
        G->getAllMetadata(MDs);
        for (auto [Kind, Node] : MDs) {
          if (Kind == llvm::LLVMContext::MD_dbg) continue;
          NGV->addMetadata(Kind, *llvm::MapMetadata(Node, VMap, kRemapFlags));
        }
      } else if (item.is_priv_const) {
        auto *NGV = llvm::cast<llvm::GlobalVariable>(VMap[G]);
        pstats.cloned_private_consts++;
        NGV->setLinkage(llvm::GlobalValue::PrivateLinkage);
        NGV->setVisibility(llvm::GlobalValue::DefaultVisibility);
        NGV->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
        NGV->setComdat(nullptr);
        if (llvm::Constant *Init = orig_init.lookup(G)) {
          NGV->setInitializer(llvm::cast<llvm::Constant>(
              llvm::MapValue(Init, VMap, kRemapFlags)));
        }
        llvm::SmallVector<std::pair<unsigned, llvm::MDNode *>, 2> MDs;
        G->getAllMetadata(MDs);
        for (auto [Kind, Node] : MDs) {
          if (Kind == llvm::LLVMContext::MD_dbg) continue;
          NGV->addMetadata(Kind, *llvm::MapMetadata(Node, VMap, kRemapFlags));
        }
      } else {
        auto *NGV = llvm::cast<llvm::GlobalVariable>(VMap[G]);
        pstats.decl_gvs++;
        NGV->setLinkage(llvm::GlobalValue::ExternalLinkage);
        if (orig_is_local[G]) {
          NGV->setVisibility(llvm::GlobalValue::HiddenVisibility);
        }
        NGV->setComdat(nullptr);
      }
    }

    for (const NamedMDSnapshot &snap : named_mds) {
      llvm::NamedMDNode *NewNMD = MPart.getOrInsertNamedMetadata(snap.name);
      for (llvm::MDNode *Op : snap.ops) {
        NewNMD->addOperand(Op);
      }
    }
  }

  auto tm1 = std::chrono::steady_clock::now();
  stats.materialize_ms =
      std::chrono::duration<double, std::milli>(tm1 - tm0).count();

  if (Opts.verify) {
    auto tv0 = std::chrono::steady_clock::now();
    for (unsigned p = 0; p < N; ++p) {
      if (llvm::verifyModule(*MParts[p], &llvm::errs())) {
        llvm::report_fatal_error(llvm::Twine("Broken module in partition ") +
                                 llvm::Twine(p));
      }
    }
    auto tv1 = std::chrono::steady_clock::now();
    stats.verify_ms =
        std::chrono::duration<double, std::milli>(tv1 - tv0).count();
  }

  // Pass 3: Write bitcode files in parallel. WriteBitcodeToFile takes
  // `const Module &` and does not mutate LLVMContext for materialized modules.
  auto tw0 = std::chrono::steady_clock::now();
  if (worker_threads <= 1) {
    for (unsigned p = 0; p < N; ++p) {
      std::error_code EC;
      llvm::ToolOutputFile Out(OutputPaths[p], EC, llvm::sys::fs::OF_None);
      if (EC) {
        llvm::report_fatal_error(llvm::Twine("Failed to open output ") +
                                 OutputPaths[p] + ": " + EC.message());
      }
      llvm::WriteBitcodeToFile(*MParts[p], Out.os());
      Out.os().flush();
      stats.parts[p].bc_bytes = Out.os().tell();
      Out.keep();
    }
  } else {
    std::atomic<unsigned> next_part{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_error;
    auto recordError = [&](std::string msg) {
      std::lock_guard<std::mutex> lock(err_mu);
      if (first_error.empty()) first_error = std::move(msg);
      failed.store(true, std::memory_order_release);
    };

    {
      llvm::DefaultThreadPool Pool(llvm::hardware_concurrency(worker_threads));
      for (unsigned t = 0; t < worker_threads; ++t) {
        Pool.async([&]() {
          while (!failed.load(std::memory_order_acquire)) {
            unsigned p = next_part.fetch_add(1, std::memory_order_relaxed);
            if (p >= N) break;
            std::error_code EC;
            llvm::ToolOutputFile Out(OutputPaths[p], EC,
                                     llvm::sys::fs::OF_None);
            if (EC) {
              recordError("Failed to open output " + OutputPaths[p] + ": " +
                          EC.message());
              return;
            }
            llvm::WriteBitcodeToFile(*MParts[p], Out.os());
            Out.os().flush();
            stats.parts[p].bc_bytes = Out.os().tell();
            Out.keep();
          }
        });
      }
      Pool.wait();
    }
    if (failed.load(std::memory_order_acquire)) {
      llvm::report_fatal_error(llvm::Twine(first_error));
    }
  }
  auto tw1 = std::chrono::steady_clock::now();
  stats.write_ms =
      std::chrono::duration<double, std::milli>(tw1 - tw0).count();
}

void accumulateTotals(MaterializeStats &stats) {
  stats.total_externalized_fns = 0;
  stats.total_externalized_gvs = 0;
  stats.total_private_fns_kept = 0;
  stats.total_private_gvs_kept = 0;
  stats.total_imported_fns = 0;
  stats.total_imported_consts = 0;
  for (const auto &ps : stats.parts) {
    stats.total_externalized_fns += ps.externalized_fns;
    stats.total_externalized_gvs += ps.externalized_gvs;
    stats.total_private_fns_kept += ps.private_fns_kept;
    stats.total_private_gvs_kept += ps.private_gvs_kept;
    stats.total_imported_fns += ps.imported_fns;
    stats.total_imported_consts += ps.imported_consts;
  }
}

void runThinLink(const std::vector<std::string> &bc_paths,
                 const MaterializePlan &plan, unsigned thinlto_import_limit) {
  auto &OptMap = llvm::cl::getRegisteredOptions();
  if (auto It = OptMap.find("import-instr-limit"); It != OptMap.end()) {
    auto *Opt = static_cast<llvm::cl::opt<unsigned> *>(It->second);
    *Opt = thinlto_import_limit;
  }

  llvm::ModuleSummaryIndex CombinedIndex(/*HaveGVs=*/false);
  std::vector<std::string> abs_paths;
  abs_paths.reserve(bc_paths.size());

  for (const std::string &path : bc_paths) {
    llvm::SmallString<256> abs_p(path);
    if (std::error_code EC = llvm::sys::fs::make_absolute(abs_p)) {
      llvm::report_fatal_error(llvm::Twine("Failed to resolve path ") + path +
                               ": " + EC.message());
    }
    std::string abs_str = std::string(abs_p.str());
    abs_paths.push_back(abs_str);

    auto BufOrErr = llvm::MemoryBuffer::getFile(abs_str);
    if (!BufOrErr) {
      llvm::report_fatal_error(llvm::Twine("Failed to open ") + abs_str + ": " +
                               BufOrErr.getError().message());
    }
    if (llvm::Error E = llvm::readModuleSummaryIndex(
            (*BufOrErr)->getMemBufferRef(), CombinedIndex)) {
      llvm::report_fatal_error(llvm::Twine("readModuleSummaryIndex failed: ") +
                               llvm::toString(std::move(E)));
    }
  }

  llvm::DenseMap<llvm::StringRef, llvm::GVSummaryMapTy>
      ModuleToDefinedGVSummaries(abs_paths.size());
  CombinedIndex.collectDefinedGVSummariesPerModule(ModuleToDefinedGVSummaries);
  for (const std::string &p : abs_paths) {
    ModuleToDefinedGVSummaries.try_emplace(p);
  }

  llvm::DenseMap<llvm::GlobalValue::GUID, llvm::StringRef> PrevailingModule;
  for (const auto &[ModPath, DefinedMap] : ModuleToDefinedGVSummaries) {
    for (const auto &[GUID, Sum] : DefinedMap) {
      PrevailingModule.try_emplace(GUID, ModPath);
    }
  }

  llvm::DenseSet<llvm::GlobalValue::GUID> PreservedGUIDs;
  for (const llvm::GlobalValue *GV : plan.originally_non_local) {
    PreservedGUIDs.insert(llvm::GlobalValue::getGUIDAssumingExternalLinkage(
        getEmittedName(GV, plan)));
  }

  auto isPrevailingGUID = [&](llvm::GlobalValue::GUID GUID) {
    return PrevailingModule.count(GUID) ? llvm::PrevailingType::Yes
                                        : llvm::PrevailingType::Unknown;
  };
  auto isPrevailingSummary = [&](llvm::GlobalValue::GUID GUID,
                                 const llvm::GlobalValueSummary *S) {
    auto it = PrevailingModule.find(GUID);
    return it != PrevailingModule.end() && it->second == S->modulePath();
  };

  llvm::computeDeadSymbolsWithConstProp(
      CombinedIndex, PreservedGUIDs, isPrevailingGUID,
      /*ImportEnabled=*/thinlto_import_limit > 0);

  llvm::FunctionImporter::ImportListsTy ImportLists(abs_paths.size());
  llvm::DenseMap<llvm::StringRef, llvm::FunctionImporter::ExportSetTy>
      ExportLists(abs_paths.size());

  if (thinlto_import_limit > 0) {
    llvm::ComputeCrossModuleImport(CombinedIndex, ModuleToDefinedGVSummaries,
                                   isPrevailingSummary, ImportLists,
                                   ExportLists);
  }

  llvm::DenseSet<llvm::GlobalValue::GUID> ExportedGUIDs;
  for (llvm::GlobalValue::GUID G : PreservedGUIDs) {
    if (CombinedIndex.isGUIDLive(G)) ExportedGUIDs.insert(G);
  }
  for (const llvm::GlobalValue *GV : plan.needs_externalization) {
    llvm::GlobalValue::GUID G =
        llvm::GlobalValue::getGUIDAssumingExternalLinkage(
            getEmittedName(GV, plan));
    if (CombinedIndex.isGUIDLive(G)) ExportedGUIDs.insert(G);
  }

  auto isExported = [&](llvm::StringRef ModPath, llvm::ValueInfo VI) {
    auto it = ExportLists.find(ModPath);
    if (it != ExportLists.end() && it->second.count(VI)) return true;
    return ExportedGUIDs.count(VI.getGUID()) != 0;
  };

  llvm::thinLTOInternalizeAndPromoteInIndex(CombinedIndex, isExported,
                                            isPrevailingSummary);

  llvm::lto::Config LtoConf;
  LtoConf.OptLevel = 3;
  auto recordNewLinkage = [&](llvm::StringRef, llvm::GlobalValue::GUID,
                              llvm::GlobalValue::LinkageTypes) {};
  llvm::thinLTOResolvePrevailingInIndex(LtoConf, CombinedIndex,
                                        isPrevailingSummary, recordNewLinkage,
                                        PreservedGUIDs);

  for (const std::string &abs_str : abs_paths) {
    llvm::ModuleToSummariesForIndexTy ModToSummaries;
    llvm::GVSummaryPtrSet DecSummaries;
    llvm::gatherImportedSummariesForModule(
        abs_str, ModuleToDefinedGVSummaries, ImportLists[abs_str],
        ModToSummaries, DecSummaries);

    std::string index_path = abs_str + ".thinlto.bc";
    std::error_code EC;
    llvm::ToolOutputFile Out(index_path, EC, llvm::sys::fs::OF_None);
    if (EC) {
      llvm::report_fatal_error(llvm::Twine("Failed to open ") + index_path +
                               ": " + EC.message());
    }
    llvm::writeIndexToFile(CombinedIndex, Out.os(), &ModToSummaries,
                           &DecSummaries);
    Out.keep();
  }
}

}  // namespace

CloneConstantsMode parseCloneConstantsMode(const std::string &name) {
  if (name == "none" || name.empty()) return CloneConstantsMode::None;
  if (name == "available_externally")
    return CloneConstantsMode::AvailableExternally;
  if (name == "private-unnamed") return CloneConstantsMode::PrivateUnnamed;
  llvm::report_fatal_error(llvm::Twine("Unknown clone-constants mode: ") +
                           name);
}

std::vector<std::unique_ptr<llvm::Module>> materializePartitionsInMemory(
    llvm::Module &Src, const PartitionResult &PartRes,
    const MaterializeOptions &Opts, MaterializeStats *OutStats) {
  ensureAllNamed(Src);

  MaterializeStats stats;
  auto tp0 = std::chrono::steady_clock::now();
  MaterializePlan plan = buildMaterializePlan(Src, PartRes, Opts);
  std::vector<PartSlice> slices = buildPartSlices(Src, plan);
  auto tp1 = std::chrono::steady_clock::now();
  stats.plan_ms =
      std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  stats.parts.resize(plan.N);
  std::vector<std::unique_ptr<llvm::Module>> results;
  results.reserve(plan.N);

  for (unsigned p = 0; p < plan.N; ++p) {
    auto tm0 = std::chrono::steady_clock::now();
    auto MPart =
        buildSinglePartitionModuleFromSlice(Src, p, slices[p], &stats.parts[p]);
    auto tm1 = std::chrono::steady_clock::now();
    stats.materialize_ms +=
        std::chrono::duration<double, std::milli>(tm1 - tm0).count();

    if (Opts.verify) {
      auto tv0 = std::chrono::steady_clock::now();
      if (llvm::verifyModule(*MPart, &llvm::errs())) {
        llvm::report_fatal_error(llvm::Twine("Broken module in partition ") +
                                 llvm::Twine(p));
      }
      auto tv1 = std::chrono::steady_clock::now();
      stats.verify_ms +=
          std::chrono::duration<double, std::milli>(tv1 - tv0).count();
    }

    results.push_back(std::move(MPart));
  }

  accumulateTotals(stats);
  if (OutStats) *OutStats = std::move(stats);
  return results;
}

std::vector<std::string> materializeAndWritePartitionsToPaths(
    llvm::Module &Src, const PartitionResult &PartRes,
    const MaterializeOptions &Opts, const std::vector<std::string> &OutputPaths,
    MaterializeStats *OutStats) {
  ensureAllNamed(Src);

  MaterializeStats stats;
  auto tp0 = std::chrono::steady_clock::now();
  MaterializePlan plan = buildMaterializePlan(Src, PartRes, Opts);
  std::vector<PartSlice> slices = buildPartSlices(Src, plan);
  auto tp1 = std::chrono::steady_clock::now();
  stats.plan_ms =
      std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  if (OutputPaths.size() != plan.N) {
    llvm::report_fatal_error("OutputPaths size must match partition count");
  }

  stats.parts.resize(plan.N);
  const unsigned worker_threads =
      resolveWorkerThreads(Src, plan.N, Opts.num_threads);
  stats.threads_used = worker_threads;

  if (Opts.destructive && !Opts.emit_thinlto && Opts.import_instr_limit == 0) {
    materializeAndWriteInPlaceSplice(Src, slices, Opts, OutputPaths,
                                     worker_threads, stats);
  } else if (worker_threads <= 1) {
    for (unsigned p = 0; p < plan.N; ++p) {
      auto tm0 = std::chrono::steady_clock::now();
      auto MPart = buildSinglePartitionModuleFromSlice(Src, p, slices[p],
                                                       &stats.parts[p]);
      auto tm1 = std::chrono::steady_clock::now();
      stats.materialize_ms +=
          std::chrono::duration<double, std::milli>(tm1 - tm0).count();

      writePartitionModule(*MPart, p, OutputPaths[p], Opts, stats.parts[p],
                           &stats.verify_ms, &stats.write_ms, nullptr);
    }
  } else {
    auto ts0 = std::chrono::steady_clock::now();
    llvm::SmallVector<char, 0> SrcBC;
    {
      llvm::raw_svector_ostream SVOS(SrcBC);
      llvm::WriteBitcodeToFile(Src, SVOS);
    }
    auto ts1 = std::chrono::steady_clock::now();
    stats.serialize_ms =
        std::chrono::duration<double, std::milli>(ts1 - ts0).count();

    const std::string src_id = Src.getModuleIdentifier();
    std::atomic<unsigned> next_part{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_error;
    std::vector<double> worker_mat_ms(worker_threads, 0.0);
    std::vector<double> worker_ver_ms(worker_threads, 0.0);
    std::vector<double> worker_wrt_ms(worker_threads, 0.0);

    auto recordError = [&](std::string msg) {
      std::lock_guard<std::mutex> lock(err_mu);
      if (first_error.empty()) first_error = std::move(msg);
      failed.store(true, std::memory_order_release);
    };

    auto tpar0 = std::chrono::steady_clock::now();
    {
      llvm::DefaultThreadPool Pool(llvm::hardware_concurrency(worker_threads));
      for (unsigned t = 0; t < worker_threads; ++t) {
        Pool.async([&, t]() {
          llvm::LLVMContext WorkerCtx;
          llvm::MemoryBufferRef Buf(
              llvm::StringRef(SrcBC.data(), SrcBC.size()), src_id);
          auto MOrErr = llvm::getLazyBitcodeModule(
              Buf, WorkerCtx, /*ShouldLazyLoadMetadata=*/false);
          if (!MOrErr) {
            recordError("Failed to open lazy bitcode module: " +
                        llvm::toString(MOrErr.takeError()));
            return;
          }
          std::unique_ptr<llvm::Module> WorkerM = std::move(*MOrErr);

          while (!failed.load(std::memory_order_acquire)) {
            unsigned p = next_part.fetch_add(1, std::memory_order_relaxed);
            if (p >= plan.N) break;

            auto tm0 = std::chrono::steady_clock::now();
            std::string err_msg;
            auto MPart = buildSinglePartitionModuleFromSlice(
                *WorkerM, p, slices[p], &stats.parts[p], &err_msg);
            auto tm1 = std::chrono::steady_clock::now();
            worker_mat_ms[t] +=
                std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            if (!MPart) {
              recordError(std::move(err_msg));
              return;
            }

            if (!writePartitionModule(*MPart, p, OutputPaths[p], Opts,
                                      stats.parts[p], &worker_ver_ms[t],
                                      &worker_wrt_ms[t], &err_msg)) {
              recordError(std::move(err_msg));
              return;
            }
          }
        });
      }
      Pool.wait();
    }
    auto tpar1 = std::chrono::steady_clock::now();

    if (failed.load(std::memory_order_acquire)) {
      llvm::report_fatal_error(llvm::Twine(first_error));
    }

    double sum_mat = 0.0, sum_ver = 0.0, sum_wrt = 0.0;
    for (unsigned t = 0; t < worker_threads; ++t) {
      sum_mat += worker_mat_ms[t];
      sum_ver += worker_ver_ms[t];
      sum_wrt += worker_wrt_ms[t];
    }
    const double par_wall_ms =
        std::chrono::duration<double, std::milli>(tpar1 - tpar0).count();
    const double sum_all = sum_mat + sum_ver + sum_wrt;
    if (sum_all > 0.0) {
      stats.materialize_ms = par_wall_ms * (sum_mat / sum_all);
      stats.verify_ms = par_wall_ms * (sum_ver / sum_all);
      stats.write_ms = par_wall_ms * (sum_wrt / sum_all);
    } else {
      stats.materialize_ms = par_wall_ms;
    }
  }

  if (Opts.emit_thinlto) {
    auto tl0 = std::chrono::steady_clock::now();
    runThinLink(OutputPaths, plan, Opts.thinlto_import_limit);
    auto tl1 = std::chrono::steady_clock::now();
    stats.thinlink_ms =
        std::chrono::duration<double, std::milli>(tl1 - tl0).count();
  }

  accumulateTotals(stats);
  if (OutStats) *OutStats = std::move(stats);
  return OutputPaths;
}

std::vector<std::string> materializeAndWritePartitions(
    llvm::Module &Src, const PartitionResult &PartRes,
    const MaterializeOptions &Opts, const std::string &OutputPrefix,
    MaterializeStats *OutStats) {
  unsigned N = std::max(1u, static_cast<unsigned>(PartRes.part_weights.size()));
  std::vector<std::string> paths;
  paths.reserve(N);
  for (unsigned p = 0; p < N; ++p) {
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), "%02u.bc", p);
    paths.push_back(OutputPrefix + suffix);
  }
  return materializeAndWritePartitionsToPaths(Src, PartRes, Opts, paths,
                                              OutStats);
}

ThinLinkStats runStandaloneThinLink(const std::vector<std::string> &bc_paths,
                                    unsigned thinlto_import_limit) {
  auto t0 = std::chrono::steady_clock::now();
  ThinLinkStats stats;
  stats.num_modules = static_cast<unsigned>(bc_paths.size());

  auto &OptMap = llvm::cl::getRegisteredOptions();
  if (auto It = OptMap.find("import-instr-limit"); It != OptMap.end()) {
    auto *Opt = static_cast<llvm::cl::opt<unsigned> *>(It->second);
    *Opt = thinlto_import_limit;
  }

  llvm::ModuleSummaryIndex CombinedIndex(/*HaveGVs=*/false);
  std::vector<std::string> abs_paths;
  abs_paths.reserve(bc_paths.size());

  llvm::DenseSet<llvm::GlobalValue::GUID> PreservedGUIDs;
  llvm::DenseSet<llvm::GlobalValue::GUID> UndefinedInAnyModule;

  for (const std::string &path : bc_paths) {
    llvm::SmallString<256> abs_p(path);
    if (std::error_code EC = llvm::sys::fs::make_absolute(abs_p)) {
      llvm::report_fatal_error(llvm::Twine("Failed to resolve path ") + path +
                               ": " + EC.message());
    }
    std::string abs_str = std::string(abs_p.str());
    abs_paths.push_back(abs_str);

    auto BufOrErr = llvm::MemoryBuffer::getFile(abs_str);
    if (!BufOrErr) {
      llvm::report_fatal_error(llvm::Twine("Failed to open ") + abs_str + ": " +
                               BufOrErr.getError().message());
    }
    llvm::MemoryBufferRef MBRef = (*BufOrErr)->getMemBufferRef();

    if (llvm::Error E = llvm::readModuleSummaryIndex(MBRef, CombinedIndex)) {
      llvm::report_fatal_error(llvm::Twine("readModuleSummaryIndex failed: ") +
                               llvm::toString(std::move(E)));
    }

    auto InputOrErr = llvm::lto::InputFile::create(MBRef);
    if (!InputOrErr) {
      llvm::report_fatal_error(llvm::Twine("lto::InputFile::create failed: ") +
                               llvm::toString(InputOrErr.takeError()));
    }
    for (const auto &Sym : (*InputOrErr)->symbols()) {
      llvm::StringRef IRName = Sym.getIRName();
      if (IRName.empty()) continue;
      llvm::GlobalValue::GUID G =
          llvm::GlobalValue::getGUIDAssumingExternalLinkage(
              llvm::GlobalValue::dropLLVMManglingEscape(IRName));
      if (Sym.isUndefined()) {
        UndefinedInAnyModule.insert(G);
      } else if (Sym.getVisibility() == llvm::GlobalValue::DefaultVisibility ||
                 Sym.isUsed()) {
        PreservedGUIDs.insert(G);
      }
    }
  }
  stats.preserved_roots = static_cast<unsigned>(PreservedGUIDs.size());

  llvm::DenseMap<llvm::StringRef, llvm::GVSummaryMapTy>
      ModuleToDefinedGVSummaries(abs_paths.size());
  CombinedIndex.collectDefinedGVSummariesPerModule(ModuleToDefinedGVSummaries);
  for (const std::string &p : abs_paths) {
    ModuleToDefinedGVSummaries.try_emplace(p);
  }

  llvm::DenseMap<llvm::GlobalValue::GUID, llvm::StringRef> PrevailingModule;
  for (const auto &[ModPath, DefinedMap] : ModuleToDefinedGVSummaries) {
    for (const auto &[GUID, Sum] : DefinedMap) {
      PrevailingModule.try_emplace(GUID, ModPath);
    }
  }

  auto isPrevailingGUID = [&](llvm::GlobalValue::GUID GUID) {
    return PrevailingModule.count(GUID) ? llvm::PrevailingType::Yes
                                        : llvm::PrevailingType::Unknown;
  };
  auto isPrevailingSummary = [&](llvm::GlobalValue::GUID GUID,
                                 const llvm::GlobalValueSummary *S) {
    auto it = PrevailingModule.find(GUID);
    return it != PrevailingModule.end() && it->second == S->modulePath();
  };

  llvm::computeDeadSymbolsWithConstProp(
      CombinedIndex, PreservedGUIDs, isPrevailingGUID,
      /*ImportEnabled=*/thinlto_import_limit > 0);

  for (const auto &[ModPath, DefinedMap] : ModuleToDefinedGVSummaries) {
    for (const auto &[GUID, Sum] : DefinedMap) {
      if (CombinedIndex.isGlobalValueLive(Sum)) {
        stats.live_summaries++;
      } else {
        stats.dead_summaries++;
      }
    }
  }

  llvm::FunctionImporter::ImportListsTy ImportLists(abs_paths.size());
  llvm::DenseMap<llvm::StringRef, llvm::FunctionImporter::ExportSetTy>
      ExportLists(abs_paths.size());

  if (thinlto_import_limit > 0) {
    llvm::ComputeCrossModuleImport(CombinedIndex, ModuleToDefinedGVSummaries,
                                   isPrevailingSummary, ImportLists,
                                   ExportLists);
  }

  llvm::DenseSet<llvm::GlobalValue::GUID> ExportedGUIDs;
  for (llvm::GlobalValue::GUID G : PreservedGUIDs) {
    if (CombinedIndex.isGUIDLive(G)) ExportedGUIDs.insert(G);
  }
  for (llvm::GlobalValue::GUID G : UndefinedInAnyModule) {
    if (PrevailingModule.count(G) && CombinedIndex.isGUIDLive(G)) {
      ExportedGUIDs.insert(G);
    }
  }
  for (const auto &ModEntry : ModuleToDefinedGVSummaries) {
    llvm::StringRef ModPath = ModEntry.first;
    for (const auto &DefEntry : ModEntry.second) {
      llvm::GlobalValueSummary *Sum = DefEntry.second;
      if (!CombinedIndex.isGlobalValueLive(Sum)) continue;
      auto markIfCrossMod = [&](llvm::GlobalValue::GUID TargetG) {
        auto it = PrevailingModule.find(TargetG);
        if (it != PrevailingModule.end() && it->second != ModPath &&
            CombinedIndex.isGUIDLive(TargetG)) {
          ExportedGUIDs.insert(TargetG);
        }
      };
      for (const auto &Ref : Sum->refs()) markIfCrossMod(Ref.getGUID());
      if (const auto *FS = llvm::dyn_cast<llvm::FunctionSummary>(Sum)) {
        for (const auto &Call : FS->calls()) {
          markIfCrossMod(Call.first.getGUID());
        }
      }
    }
  }
  stats.total_exported_syms = static_cast<unsigned>(ExportedGUIDs.size());

  auto isExported = [&](llvm::StringRef ModPath, llvm::ValueInfo VI) {
    auto it = ExportLists.find(ModPath);
    if (it != ExportLists.end() && it->second.count(VI)) return true;
    return ExportedGUIDs.count(VI.getGUID()) != 0;
  };

  llvm::thinLTOInternalizeAndPromoteInIndex(CombinedIndex, isExported,
                                            isPrevailingSummary);

  llvm::lto::Config LtoConf;
  LtoConf.OptLevel = 3;
  auto recordNewLinkage = [&](llvm::StringRef, llvm::GlobalValue::GUID,
                              llvm::GlobalValue::LinkageTypes) {};
  llvm::thinLTOResolvePrevailingInIndex(LtoConf, CombinedIndex,
                                        isPrevailingSummary, recordNewLinkage,
                                        PreservedGUIDs);
  llvm::thinLTOPropagateFunctionAttrs(CombinedIndex, isPrevailingSummary);

  for (const std::string &abs_str : abs_paths) {
    const auto &ModImports = ImportLists[abs_str];
    for (const auto &[SrcMod, GUID, Kind] : ModImports) {
      if (Kind == llvm::GlobalValueSummary::Definition) {
        stats.total_imported_defs++;
      }
    }

    llvm::ModuleToSummariesForIndexTy ModToSummaries;
    llvm::GVSummaryPtrSet DecSummaries;
    llvm::gatherImportedSummariesForModule(
        abs_str, ModuleToDefinedGVSummaries, ModImports, ModToSummaries,
        DecSummaries);

    std::string index_path = abs_str + ".thinlto.bc";
    std::error_code EC;
    llvm::ToolOutputFile Out(index_path, EC, llvm::sys::fs::OF_None);
    if (EC) {
      llvm::report_fatal_error(llvm::Twine("Failed to open ") + index_path +
                               ": " + EC.message());
    }
    llvm::writeIndexToFile(CombinedIndex, Out.os(), &ModToSummaries,
                           &DecSummaries);
    Out.keep();
  }

  auto t1 = std::chrono::steady_clock::now();
  stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return stats;
}

}  // namespace llvm_module_split
