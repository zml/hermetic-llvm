#include "tools/module_split/prepass.h"

#include <chrono>

#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/IPO/GlobalOpt.h"
#include "llvm/Transforms/IPO/MergeFunctions.h"

namespace llvm_module_split {

namespace {

void collectModuleCounts(const llvm::Module &M, unsigned &fns, unsigned &gvs,
                         uint64_t &insts) {
  fns = 0;
  gvs = 0;
  insts = 0;
  for (const llvm::Function &F : M) {
    if (F.isDeclaration()) continue;
    ++fns;
    for (const llvm::BasicBlock &BB : F) insts += BB.size();
  }
  for (const llvm::GlobalVariable &GV : M.globals()) {
    if (!GV.isDeclaration()) ++gvs;
  }
}

}  // namespace

PrepassMode parsePrepassMode(const std::string &name) {
  if (name == "none" || name.empty()) return PrepassMode::None;
  if (name == "dce") return PrepassMode::DCE;
  if (name == "dce-merge") return PrepassMode::DCEMerge;
  if (name == "light") return PrepassMode::Light;
  llvm::report_fatal_error(llvm::Twine("Unknown prepass mode: ") + name);
}

PrepassStats runPrepass(llvm::Module &M, PrepassMode mode) {
  PrepassStats stats;
  collectModuleCounts(M, stats.fns_before, stats.gvs_before,
                      stats.insts_before);
  if (mode == PrepassMode::None) {
    stats.fns_after = stats.fns_before;
    stats.gvs_after = stats.gvs_before;
    stats.insts_after = stats.insts_before;
    return stats;
  }

  auto t0 = std::chrono::steady_clock::now();

  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;

  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  llvm::ModulePassManager MPM;
  switch (mode) {
    case PrepassMode::None:
      break;
    case PrepassMode::DCE:
      MPM.addPass(llvm::GlobalDCEPass());
      break;
    case PrepassMode::DCEMerge:
      MPM.addPass(llvm::GlobalDCEPass());
      MPM.addPass(llvm::MergeFunctionsPass());
      MPM.addPass(llvm::GlobalDCEPass());
      break;
    case PrepassMode::Light:
      MPM.addPass(llvm::GlobalDCEPass());
      MPM.addPass(llvm::GlobalOptPass());
      MPM.addPass(llvm::MergeFunctionsPass());
      MPM.addPass(llvm::GlobalDCEPass());
      break;
  }

  MPM.run(M, MAM);

  auto t1 = std::chrono::steady_clock::now();
  stats.elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  collectModuleCounts(M, stats.fns_after, stats.gvs_after, stats.insts_after);
  return stats;
}

}  // namespace llvm_module_split
