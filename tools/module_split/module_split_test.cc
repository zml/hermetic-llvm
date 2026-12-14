#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "llvm/AsmParser/Parser.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ModuleSummaryIndex.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "tools/module_split/materializer.h"
#include "tools/module_split/partitioner.h"
#include "tools/module_split/prepass.h"

namespace {

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ << ": " \
                << #cond << "\n";                                            \
      std::abort();                                                          \
    }                                                                        \
  } while (0)

std::unique_ptr<llvm::Module> parseIR(llvm::LLVMContext &Ctx,
                                      const char *ir_text) {
  llvm::SMDiagnostic Err;
  auto M = llvm::parseAssemblyString(ir_text, Err, Ctx);
  if (!M) {
    Err.print("module_split_test", llvm::errs());
    std::abort();
  }
  CHECK(!llvm::verifyModule(*M, &llvm::errs()));
  return M;
}

void testBlockAddressAndAliasColocation() {
  llvm::LLVMContext Ctx;
  const char *ir = R"IR(
target datalayout = "e-m:o-i64:64-n32:64-S128"
target triple = "arm64-apple-macosx14.0.0"

@__jmptab_1 = private unnamed_addr global [2 x ptr] [ptr blockaddress(@fn_with_jmptab, %l0), ptr blockaddress(@fn_with_jmptab, %l1)]
@dummy_hdr = private global i64 0
@main = alias i32 (), ptr @start.main
@_mh_hdr = weak_odr alias i64, ptr @dummy_hdr

define private fastcc i32 @fn_with_jmptab(i32 %x) {
entry:
  %idx = zext i32 %x to i64
  %gep = getelementptr inbounds [2 x ptr], ptr @__jmptab_1, i64 0, i64 %idx
  %addr = load ptr, ptr %gep
  indirectbr ptr %addr, [label %l0, label %l1]
l0:
  ret i32 1
l1:
  ret i32 2
}

define private i32 @start.main() {
  %r = call fastcc i32 @fn_with_jmptab(i32 0)
  %p = load i64, ptr @_mh_hdr
  %t = trunc i64 %p to i32
  %s = add i32 %r, %t
  ret i32 %s
}

define private fastcc i32 @other_heavy_fn(i32 %a) {
  %1 = add i32 %a, 1
  %2 = mul i32 %1, 3
  %3 = xor i32 %2, 7
  %4 = call i32 @main()
  %5 = add i32 %3, %4
  ret i32 %5
}
)IR";

  for (const std::string &strat : {"hash", "lpt", "callgraph", "namespace"}) {
    auto M = parseIR(Ctx, ir);
    llvm_module_split::PartitionOptions popts;
    popts.num_partitions = 2;
    popts.strategy = llvm_module_split::parsePartitionStrategy(strat);
    auto pres = llvm_module_split::partitionModule(*M, popts);

    const llvm::GlobalValue *jmptab = M->getNamedGlobal("__jmptab_1");
    const llvm::GlobalValue *fn_jt = M->getFunction("fn_with_jmptab");
    const llvm::GlobalValue *alias_main = M->getNamedAlias("main");
    const llvm::GlobalValue *start_main = M->getFunction("start.main");
    const llvm::GlobalValue *alias_hdr = M->getNamedAlias("_mh_hdr");
    const llvm::GlobalValue *dummy_hdr = M->getNamedGlobal("dummy_hdr");

    CHECK(pres.gv_to_part.at(jmptab) == pres.gv_to_part.at(fn_jt));
    CHECK(pres.gv_to_part.at(alias_main) == pres.gv_to_part.at(start_main));
    CHECK(pres.gv_to_part.at(alias_hdr) == pres.gv_to_part.at(dummy_hdr));

    llvm_module_split::MaterializeOptions mopts;
    mopts.verify = true;
    auto parts =
        llvm_module_split::materializePartitionsInMemory(*M, pres, mopts);
    CHECK(parts.size() == 2);
  }
}

void testDeclPruningAndPrivatePreservation() {
  llvm::LLVMContext Ctx;
  const char *ir = R"IR(
target datalayout = "e-m:o-i64:64-n32:64-S128"
target triple = "arm64-apple-macosx14.0.0"

declare void @ext_only_a()
declare void @ext_only_b()

@priv_const_a = private unnamed_addr constant i32 42
@priv_const_b = private unnamed_addr constant i32 99

define private fastcc i32 @helper_a(i32 %x) {
  %c = load i32, ptr @priv_const_a
  %r = add i32 %x, %c
  ret i32 %r
}

define private fastcc i32 @cluster_a(i32 %x) {
  call void @ext_only_a()
  %r = call fastcc i32 @helper_a(i32 %x)
  %1 = add i32 %r, 1
  %2 = add i32 %1, 2
  %3 = add i32 %2, 3
  ret i32 %3
}

define private fastcc i32 @helper_b(i32 %x) {
  %c = load i32, ptr @priv_const_b
  %r = add i32 %x, %c
  ret i32 %r
}

define private fastcc i32 @cluster_b(i32 %x) {
  call void @ext_only_b()
  %r = call fastcc i32 @helper_b(i32 %x)
  %1 = add i32 %r, 1
  %2 = add i32 %1, 2
  %3 = add i32 %2, 3
  ret i32 %3
}
)IR";

  auto M = parseIR(Ctx, ir);
  llvm_module_split::PartitionResult pres;
  pres.part_weights = {10.0, 10.0};
  pres.part_insts = {10, 10};
  pres.part_fns = {2, 2};
  pres.part_gvs = {1, 1};
  pres.gv_to_part[M->getFunction("cluster_a")] = 0;
  pres.gv_to_part[M->getFunction("helper_a")] = 0;
  pres.gv_to_part[M->getNamedGlobal("priv_const_a")] = 0;
  pres.gv_to_part[M->getFunction("cluster_b")] = 1;
  pres.gv_to_part[M->getFunction("helper_b")] = 1;
  pres.gv_to_part[M->getNamedGlobal("priv_const_b")] = 1;

  llvm_module_split::MaterializeOptions mopts;
  mopts.verify = true;
  llvm_module_split::MaterializeStats mstats;
  auto parts = llvm_module_split::materializePartitionsInMemory(*M, pres, mopts,
                                                                &mstats);
  CHECK(parts.size() == 2);

  CHECK(parts[0]->getFunction("ext_only_a") != nullptr);
  CHECK(parts[0]->getFunction("ext_only_b") == nullptr);
  CHECK(parts[0]->getFunction("cluster_b") == nullptr);
  CHECK(parts[0]->getNamedGlobal("priv_const_b") == nullptr);

  CHECK(parts[1]->getFunction("ext_only_b") != nullptr);
  CHECK(parts[1]->getFunction("ext_only_a") == nullptr);
  CHECK(parts[1]->getFunction("cluster_a") == nullptr);
  CHECK(parts[1]->getNamedGlobal("priv_const_a") == nullptr);

  CHECK(parts[0]->getFunction("helper_a")->hasPrivateLinkage());
  CHECK(parts[0]->getNamedGlobal("priv_const_a")->hasPrivateLinkage());
  CHECK(parts[1]->getFunction("helper_b")->hasPrivateLinkage());
  CHECK(parts[1]->getNamedGlobal("priv_const_b")->hasPrivateLinkage());
  CHECK(mstats.total_externalized_fns == 0);
  CHECK(mstats.total_externalized_gvs == 0);
}

void testPromotedSymbolManglingAvoidsCollisions() {
  llvm::LLVMContext Ctx;
  const char *ir_mod_a = R"IR(
source_filename = "mod_a"
target datalayout = "e-m:o-i64:64-n32:64-S128"
target triple = "arm64-apple-macosx14.0.0"

define private fastcc i32 @shared_helper(i32 %x) {
  %r = add i32 %x, 1
  ret i32 %r
}

define i32 @entry_a(i32 %x) {
  %r = call fastcc i32 @shared_helper(i32 %x)
  ret i32 %r
}
)IR";
  const char *ir_mod_b = R"IR(
source_filename = "mod_b"
target datalayout = "e-m:o-i64:64-n32:64-S128"
target triple = "arm64-apple-macosx14.0.0"

define private fastcc i32 @shared_helper(i32 %x) {
  %r = add i32 %x, 2
  ret i32 %r
}

define i32 @entry_b(i32 %x) {
  %r = call fastcc i32 @shared_helper(i32 %x)
  ret i32 %r
}
)IR";

  auto splitTwoParts = [&](const char *ir, const char *entry_name) {
    auto M = parseIR(Ctx, ir);
    llvm_module_split::PartitionResult pres;
    pres.part_weights = {10.0, 10.0};
    pres.part_insts = {2, 2};
    pres.part_fns = {1, 1};
    pres.part_gvs = {0, 0};
    pres.gv_to_part[M->getFunction("shared_helper")] = 0;
    pres.gv_to_part[M->getFunction(entry_name)] = 1;
    llvm_module_split::MaterializeOptions mopts;
    mopts.verify = true;
    mopts.mangle_promoted = true;
    return llvm_module_split::materializePartitionsInMemory(*M, pres, mopts);
  };

  auto parts_a = splitTwoParts(ir_mod_a, "entry_a");
  auto parts_b = splitTwoParts(ir_mod_b, "entry_b");

  // External entrypoints must NOT be mangled.
  CHECK(parts_a[1]->getFunction("entry_a") != nullptr);
  CHECK(parts_b[1]->getFunction("entry_b") != nullptr);

  // Promoted private helpers must get distinct module-specific mangled names,
  // matching between owner (part 0) and caller decl (part 1).
  std::string name_a, name_b;
  for (const llvm::Function &F : *parts_a[0]) {
    if (!F.isDeclaration()) name_a = F.getName().str();
  }
  for (const llvm::Function &F : *parts_b[0]) {
    if (!F.isDeclaration()) name_b = F.getName().str();
  }
  CHECK(name_a.find("shared_helper.__split.") == 0);
  CHECK(name_b.find("shared_helper.__split.") == 0);
  CHECK(name_a != name_b);
  CHECK(parts_a[1]->getFunction(name_a) != nullptr);
  CHECK(parts_a[1]->getFunction(name_a)->isDeclaration());
  CHECK(parts_b[1]->getFunction(name_b) != nullptr);
  CHECK(parts_b[1]->getFunction(name_b)->isDeclaration());
}

void testAvailableExternallyAndTransitivePromotion() {
  llvm::LLVMContext Ctx;
  const char *ir = R"IR(
target datalayout = "e-m:o-i64:64-n32:64-S128"
target triple = "arm64-apple-macosx14.0.0"

@secret_state = private global i64 7
@shared_const = private unnamed_addr constant i64 1234

define private fastcc void @deep_fn(ptr noalias sret(i64) %out, i64 %v) {
  %s = load i64, ptr @secret_state
  %sum = add i64 %s, %v
  store i64 %sum, ptr %out
  ret void
}

define private fastcc i64 @tiny_helper(i64 %x) {
  %slot = alloca i64
  call fastcc void @deep_fn(ptr noalias sret(i64) %slot, i64 %x)
  %v = load i64, ptr %slot
  %c = load i64, ptr @shared_const
  %r = add i64 %v, %c
  ret i64 %r
}

define private fastcc i64 @caller_in_p1(i64 %x) {
  %r = call fastcc i64 @tiny_helper(i64 %x)
  ret i64 %r
}
)IR";

  auto M = parseIR(Ctx, ir);
  llvm_module_split::PartitionResult pres;
  pres.part_weights = {20.0, 10.0};
  pres.part_insts = {20, 10};
  pres.part_fns = {2, 1};
  pres.part_gvs = {2, 0};
  pres.gv_to_part[M->getFunction("deep_fn")] = 0;
  pres.gv_to_part[M->getFunction("tiny_helper")] = 0;
  pres.gv_to_part[M->getNamedGlobal("secret_state")] = 0;
  pres.gv_to_part[M->getNamedGlobal("shared_const")] = 0;
  pres.gv_to_part[M->getFunction("caller_in_p1")] = 1;

  llvm_module_split::MaterializeOptions mopts;
  mopts.import_instr_limit = 20;
  mopts.import_depth2 = false;
  mopts.max_import_ratio = 1.0;
  mopts.clone_constants =
      llvm_module_split::CloneConstantsMode::AvailableExternally;
  mopts.mangle_promoted = false;
  mopts.verify = true;

  auto parts =
      llvm_module_split::materializePartitionsInMemory(*M, pres, mopts);
  CHECK(parts.size() == 2);

  llvm::Function *p1_tiny = parts[1]->getFunction("tiny_helper");
  CHECK(p1_tiny != nullptr && !p1_tiny->isDeclaration());
  CHECK(p1_tiny->hasAvailableExternallyLinkage());
  CHECK(p1_tiny->getCallingConv() == llvm::CallingConv::Fast);

  llvm::Function *p1_deep = parts[1]->getFunction("deep_fn");
  CHECK(p1_deep != nullptr && p1_deep->isDeclaration());
  CHECK(p1_deep->hasExternalLinkage());
  CHECK(p1_deep->hasHiddenVisibility());
  CHECK(p1_deep->getCallingConv() == llvm::CallingConv::Fast);
  CHECK(p1_deep->hasParamAttribute(0, llvm::Attribute::StructRet));

  llvm::GlobalVariable *p1_sc = parts[1]->getNamedGlobal("shared_const");
  CHECK(p1_sc != nullptr && p1_sc->hasInitializer());
  CHECK(p1_sc->hasAvailableExternallyLinkage());

  CHECK(parts[0]->getFunction("tiny_helper")->hasExternalLinkage());
  CHECK(parts[0]->getFunction("tiny_helper")->hasHiddenVisibility());
  CHECK(parts[0]->getFunction("deep_fn")->hasExternalLinkage());
  CHECK(parts[0]->getFunction("deep_fn")->hasHiddenVisibility());
  CHECK(parts[0]->getNamedGlobal("shared_const")->hasExternalLinkage());
  CHECK(parts[0]->getNamedGlobal("shared_const")->hasHiddenVisibility());
  CHECK(parts[0]->getNamedGlobal("secret_state")->hasPrivateLinkage());
}

void testExplicitOutputPathsAndThinLTO() {
  llvm::LLVMContext Ctx;
  const char *ir = R"IR(
target datalayout = "e-m:o-i64:64-n32:64-S128"
target triple = "arm64-apple-macosx14.0.0"

@main = alias i32 (i32), ptr @entry_fn

define private fastcc i32 @dup_a(i32 %x) {
  %1 = mul i32 %x, 3
  %2 = add i32 %1, 5
  %3 = xor i32 %2, 11
  ret i32 %3
}

define private fastcc i32 @dup_b(i32 %x) {
  %1 = mul i32 %x, 3
  %2 = add i32 %1, 5
  %3 = xor i32 %2, 11
  ret i32 %3
}

define private fastcc i32 @dead_fn(i32 %x) {
  %1 = add i32 %x, 1
  ret i32 %1
}

define private i32 @entry_fn(i32 %x) {
  %a = call fastcc i32 @dup_a(i32 %x)
  %b = call fastcc i32 @dup_b(i32 %x)
  %s = add i32 %a, %b
  ret i32 %s
}
)IR";

  auto M = parseIR(Ctx, ir);
  auto pstats =
      llvm_module_split::runPrepass(*M, llvm_module_split::PrepassMode::DCEMerge);
  CHECK(pstats.fns_before == 4);
  CHECK(M->getFunction("dead_fn") == nullptr);
  CHECK(pstats.fns_after <= 3);

  llvm::SmallString<128> tmp_dir;
  CHECK(!llvm::sys::fs::createUniqueDirectory("llvm_module_split_test",
                                              tmp_dir));
  std::vector<std::string> explicit_paths = {
      (tmp_dir + "/custom_a.bc").str(),
      (tmp_dir + "/custom_b.bc").str(),
  };

  llvm_module_split::PartitionOptions popts;
  popts.num_partitions = 2;
  popts.strategy = llvm_module_split::PartitionStrategy::LPT;
  auto pres = llvm_module_split::partitionModule(*M, popts);

  llvm_module_split::MaterializeOptions mopts;
  mopts.emit_thinlto = true;
  mopts.thinlto_import_limit = 100;
  mopts.verify = true;

  auto paths = llvm_module_split::materializeAndWritePartitionsToPaths(
      *M, pres, mopts, explicit_paths);
  CHECK(paths == explicit_paths);
  for (const std::string &p : paths) {
    CHECK(llvm::sys::fs::exists(p));
    std::string idx_path = p + ".thinlto.bc";
    CHECK(llvm::sys::fs::exists(idx_path));
    auto IdxOrErr = llvm::getModuleSummaryIndexForFile(idx_path);
    CHECK(static_cast<bool>(IdxOrErr));
    CHECK(*IdxOrErr != nullptr);
  }

  auto tl =
      llvm_module_split::runStandaloneThinLink(paths, /*thinlto_import_limit=*/100);
  CHECK(tl.num_modules == 2);
  CHECK(tl.preserved_roots >= 1);
  CHECK(tl.live_summaries >= 1);

  llvm::sys::fs::remove_directories(tmp_dir);
}

void testMultithreadedMatchesSingleThreaded() {
  llvm::LLVMContext Ctx;
  const char *ir = R"IR(
source_filename = "mt_test"
target datalayout = "e-m:o-i64:64-n32:64-S128"
target triple = "arm64-apple-macosx14.0.0"

@shared_const = private unnamed_addr constant i64 42
@mutable_state = private global i64 1
@main = alias i64 (i64), ptr @entry_fn

define private fastcc i64 @h0(i64 %x) {
  %c = load i64, ptr @shared_const
  %r = add i64 %x, %c
  ret i64 %r
}

define private fastcc i64 @h1(i64 %x) {
  %a = call fastcc i64 @h0(i64 %x)
  %s = load i64, ptr @mutable_state
  %r = add i64 %a, %s
  ret i64 %r
}

define private fastcc i64 @h2(i64 %x) {
  %a = call fastcc i64 @h1(i64 %x)
  %r = mul i64 %a, 3
  ret i64 %r
}

define private fastcc i64 @h3(i64 %x) {
  %a = call fastcc i64 @h2(i64 %x)
  %c = load i64, ptr @shared_const
  %r = xor i64 %a, %c
  ret i64 %r
}

define private i64 @entry_fn(i64 %x) {
  %r = call fastcc i64 @h3(i64 %x)
  ret i64 %r
}
)IR";

  auto M = parseIR(Ctx, ir);
  llvm_module_split::PartitionOptions popts;
  popts.num_partitions = 4;
  popts.strategy = llvm_module_split::PartitionStrategy::LPT;
  auto pres = llvm_module_split::partitionModule(*M, popts);

  llvm::SmallString<128> tmp_dir;
  CHECK(!llvm::sys::fs::createUniqueDirectory("llvm_module_split_mt_test",
                                              tmp_dir));

  std::vector<std::string> st_paths, mt1_paths, mt2_paths, splice_paths;
  for (unsigned i = 0; i < 4; ++i) {
    st_paths.push_back((tmp_dir + "/st_" + std::to_string(i) + ".bc").str());
    mt1_paths.push_back((tmp_dir + "/mt1_" + std::to_string(i) + ".bc").str());
    mt2_paths.push_back((tmp_dir + "/mt2_" + std::to_string(i) + ".bc").str());
    splice_paths.push_back(
        (tmp_dir + "/splice_" + std::to_string(i) + ".bc").str());
  }

  llvm_module_split::MaterializeOptions st_opts;
  st_opts.clone_constants =
      llvm_module_split::CloneConstantsMode::AvailableExternally;
  st_opts.verify = true;
  st_opts.num_threads = 1;
  st_opts.destructive = false;

  llvm_module_split::MaterializeOptions mt_opts = st_opts;
  mt_opts.num_threads = 4;

  llvm_module_split::MaterializeOptions splice_opts = mt_opts;
  splice_opts.destructive = true;

  llvm_module_split::MaterializeStats st_stats, mt1_stats, mt2_stats,
      splice_stats;
  llvm_module_split::materializeAndWritePartitionsToPaths(*M, pres, st_opts,
                                                          st_paths, &st_stats);
  llvm_module_split::materializeAndWritePartitionsToPaths(*M, pres, mt_opts,
                                                          mt1_paths, &mt1_stats);
  llvm_module_split::materializeAndWritePartitionsToPaths(*M, pres, mt_opts,
                                                          mt2_paths, &mt2_stats);
  // Destructive in-place splice runs last (consumes *M).
  llvm_module_split::materializeAndWritePartitionsToPaths(
      *M, pres, splice_opts, splice_paths, &splice_stats);

  CHECK(st_stats.threads_used == 1);
  CHECK(mt1_stats.threads_used == 4);
  CHECK(splice_stats.threads_used == 4);
  CHECK(st_stats.total_private_fns_kept == mt1_stats.total_private_fns_kept);
  CHECK(st_stats.total_externalized_fns == mt1_stats.total_externalized_fns);
  CHECK(st_stats.total_imported_consts == mt1_stats.total_imported_consts);
  CHECK(st_stats.total_private_fns_kept == splice_stats.total_private_fns_kept);
  CHECK(st_stats.total_externalized_fns == splice_stats.total_externalized_fns);
  CHECK(st_stats.total_imported_consts == splice_stats.total_imported_consts);

  auto printNormalizedIR = [](const std::string &path) -> std::string {
    llvm::LLVMContext LCtx;
    auto BufOrErr = llvm::MemoryBuffer::getFile(path);
    CHECK(static_cast<bool>(BufOrErr));
    auto MOrErr = llvm::parseBitcodeFile((*BufOrErr)->getMemBufferRef(), LCtx);
    CHECK(static_cast<bool>(MOrErr));
    CHECK(!llvm::verifyModule(**MOrErr, &llvm::errs()));
    (*MOrErr)->setModuleIdentifier("norm");
    std::string out;
    llvm::raw_string_ostream os(out);
    (*MOrErr)->print(os, nullptr);
    return out;
  };

  for (unsigned i = 0; i < 4; ++i) {
    // MT runs must be 100% byte-for-byte deterministic.
    auto BufMT1 = llvm::MemoryBuffer::getFile(mt1_paths[i]);
    auto BufMT2 = llvm::MemoryBuffer::getFile(mt2_paths[i]);
    CHECK(static_cast<bool>(BufMT1));
    CHECK(static_cast<bool>(BufMT2));
    CHECK((*BufMT1)->getBuffer() == (*BufMT2)->getBuffer());

    // ST, MT, and destructive splice must all produce identical LLVM IR.
    std::string ir_st = printNormalizedIR(st_paths[i]);
    std::string ir_mt = printNormalizedIR(mt1_paths[i]);
    std::string ir_splice = printNormalizedIR(splice_paths[i]);
    CHECK(ir_st == ir_mt);
    CHECK(ir_st == ir_splice);
  }

  llvm::sys::fs::remove_directories(tmp_dir);
}

}  // namespace

int main(int argc, char **argv) {
  llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);
  testBlockAddressAndAliasColocation();
  testDeclPruningAndPrivatePreservation();
  testPromotedSymbolManglingAvoidsCollisions();
  testAvailableExternallyAndTransitivePromotion();
  testExplicitOutputPathsAndThinLTO();
  testMultithreadedMatchesSingleThreaded();
  std::cout << "All module_split_test checks passed!\n";
  return 0;
}
