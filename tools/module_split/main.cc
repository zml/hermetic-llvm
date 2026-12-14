#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include "tools/module_split/materializer.h"
#include "tools/module_split/partitioner.h"
#include "tools/module_split/prepass.h"

namespace {

llvm::cl::OptionCategory SplitCat("module_split options");

llvm::cl::list<std::string> InputFilenames(
    llvm::cl::Positional, llvm::cl::desc("<input.bc> [...]"),
    llvm::cl::OneOrMore, llvm::cl::cat(SplitCat));

llvm::cl::opt<bool> ThinLinkOnlyOpt(
    "thinlink",
    llvm::cl::desc(
        "Run standalone ThinLink on pre-link ThinLTO bitcode inputs and write "
        "<input>.thinlto.bc next to each"),
    llvm::cl::init(false), llvm::cl::cat(SplitCat));

llvm::cl::opt<std::string> OutputPrefix(
    "o", llvm::cl::desc("Output path prefix (writes <prefix>00.bc, ...)"),
    llvm::cl::value_desc("prefix"), llvm::cl::init("part_"),
    llvm::cl::cat(SplitCat));

llvm::cl::list<std::string> OutputFiles(
    "output-file",
    llvm::cl::desc(
        "Explicit output .bc file path (repeatable; count sets partition count)"),
    llvm::cl::value_desc("path"), llvm::cl::cat(SplitCat));

llvm::cl::opt<unsigned> NumPartitions(
    "j", llvm::cl::Prefix, llvm::cl::desc("Number of output partitions"),
    llvm::cl::init(8), llvm::cl::cat(SplitCat));

llvm::cl::opt<std::string> StrategyOpt(
    "strategy",
    llvm::cl::desc("Partition strategy: hash | lpt | callgraph | namespace"),
    llvm::cl::init("callgraph"), llvm::cl::cat(SplitCat));

llvm::cl::opt<std::string> WeightModeOpt(
    "weight-mode",
    llvm::cl::desc("Function cost weighting: inst | superlinear | balanced"),
    llvm::cl::init("balanced"), llvm::cl::cat(SplitCat));

llvm::cl::opt<std::string> PrepassOpt(
    "prepass",
    llvm::cl::desc("Pre-split whole-module pass: none | dce | dce-merge | light"),
    llvm::cl::init("dce-merge"), llvm::cl::cat(SplitCat));

llvm::cl::opt<double> BalanceSlackOpt(
    "balance-slack",
    llvm::cl::desc("Max partition weight slack ratio (default 1.05)"),
    llvm::cl::init(1.05), llvm::cl::cat(SplitCat));

llvm::cl::opt<bool> MergeAffinityOpt(
    "merge-affinity",
    llvm::cl::desc("Co-locate structurally identical large generic twins"),
    llvm::cl::init(true), llvm::cl::cat(SplitCat));

llvm::cl::opt<unsigned> HubDegreeOpt(
    "hub-degree",
    llvm::cl::desc("In-degree above which a callee is treated as a hub"),
    llvm::cl::init(100), llvm::cl::cat(SplitCat));

llvm::cl::opt<unsigned> ImportInstrLimitOpt(
    "ae-import-limit",
    llvm::cl::desc(
        "Max IR instructions for available_externally cross-partition imports"),
    llvm::cl::init(0), llvm::cl::cat(SplitCat));

llvm::cl::opt<double> MaxImportRatioOpt(
    "max-import-ratio",
    llvm::cl::desc("Max imported instructions as fraction of partition size"),
    llvm::cl::init(0.15), llvm::cl::cat(SplitCat));

llvm::cl::opt<bool> SkipColdImportsOpt(
    "skip-cold-imports",
    llvm::cl::desc("Skip cold functions when selecting available_externally"),
    llvm::cl::init(true), llvm::cl::cat(SplitCat));

llvm::cl::opt<bool> ImportDepth2Opt(
    "import-depth2",
    llvm::cl::desc("Allow depth-2 transitive small-callee imports"),
    llvm::cl::init(true), llvm::cl::cat(SplitCat));

llvm::cl::opt<std::string> CloneConstantsOpt(
    "clone-constants",
    llvm::cl::desc(
        "Shared constant handling: none | available_externally | private-unnamed"),
    llvm::cl::init("available_externally"), llvm::cl::cat(SplitCat));

llvm::cl::opt<uint64_t> ConstCloneBytesOpt(
    "const-clone-bytes",
    llvm::cl::desc("Max byte size for private-unnamed constant cloning"),
    llvm::cl::init(256), llvm::cl::cat(SplitCat));

llvm::cl::opt<bool> ManglePromotedOpt(
    "mangle-promoted",
    llvm::cl::desc(
        "Append a deterministic module hash suffix to promoted local symbols"),
    llvm::cl::init(true), llvm::cl::cat(SplitCat));

llvm::cl::opt<bool> ThinLTOOpt(
    "thinlto",
    llvm::cl::desc("Emit ThinLTO summaries and run ThinLink for .thinlto.bc"),
    llvm::cl::init(false), llvm::cl::cat(SplitCat));

llvm::cl::opt<unsigned> ThinLTOImportLimitOpt(
    "thinlto-import-limit",
    llvm::cl::desc("ThinLTO import-instr-limit during ThinLink"),
    llvm::cl::init(100), llvm::cl::cat(SplitCat));

llvm::cl::opt<bool> VerifyOpt(
    "verify", llvm::cl::desc("Run LLVM IR verifier on each output partition"),
    llvm::cl::init(false), llvm::cl::cat(SplitCat));

llvm::cl::opt<bool> QuietOpt(
    "quiet", llvm::cl::desc("Suppress summary output to stdout"),
    llvm::cl::init(false), llvm::cl::cat(SplitCat));

llvm::cl::opt<unsigned> ThreadsOpt(
    "threads",
    llvm::cl::desc(
        "Worker threads for parallel materialization and writing (0 = auto)"),
    llvm::cl::init(0), llvm::cl::cat(SplitCat));

llvm::cl::opt<std::string> StatsJsonOpt(
    "split-stats-json", llvm::cl::desc("Write detailed split stats to JSON file"),
    llvm::cl::init(""), llvm::cl::cat(SplitCat));

}  // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM X(argc, argv);
  llvm::cl::HideUnrelatedOptions(SplitCat);
  llvm::cl::ParseCommandLineOptions(
      argc, argv, "Locality-aware LLVM bitcode module splitter\n");

  auto total_t0 = std::chrono::steady_clock::now();

  if (ThinLinkOnlyOpt) {
    std::vector<std::string> inputs(InputFilenames.begin(),
                                    InputFilenames.end());
    llvm_module_split::ThinLinkStats tl =
        llvm_module_split::runStandaloneThinLink(inputs, ThinLTOImportLimitOpt);
    if (!QuietOpt) {
      llvm::outs() << "thinlink summary (N=" << tl.num_modules
                   << ", import_limit=" << ThinLTOImportLimitOpt << "):\n"
                   << "  elapsed_ms=" << llvm::format("%.1f", tl.elapsed_ms)
                   << " roots=" << tl.preserved_roots
                   << " live=" << tl.live_summaries
                   << " dead=" << tl.dead_summaries
                   << " exported=" << tl.total_exported_syms
                   << " imported_defs=" << tl.total_imported_defs << "\n";
    }
    if (!StatsJsonOpt.empty()) {
      llvm::json::Object root;
      root["num_modules"] = static_cast<int64_t>(tl.num_modules);
      root["import_limit"] = static_cast<int64_t>(ThinLTOImportLimitOpt);
      root["elapsed_ms"] = tl.elapsed_ms;
      root["preserved_roots"] = static_cast<int64_t>(tl.preserved_roots);
      root["live_summaries"] = static_cast<int64_t>(tl.live_summaries);
      root["dead_summaries"] = static_cast<int64_t>(tl.dead_summaries);
      root["total_exported_syms"] =
          static_cast<int64_t>(tl.total_exported_syms);
      root["total_imported_defs"] =
          static_cast<int64_t>(tl.total_imported_defs);
      std::error_code EC;
      llvm::ToolOutputFile Out(StatsJsonOpt, EC, llvm::sys::fs::OF_Text);
      if (EC) {
        llvm::errs() << "Failed to open stats json " << StatsJsonOpt << ": "
                     << EC.message() << "\n";
        return 1;
      }
      Out.os() << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(root)));
      Out.keep();
    }
    return 0;
  }

  unsigned num_parts = NumPartitions;
  if (!OutputFiles.empty()) {
    if (NumPartitions.getNumOccurrences() > 0 &&
        NumPartitions != OutputFiles.size()) {
      llvm::errs() << "error: -j=" << NumPartitions
                   << " does not match number of --output-file entries ("
                   << OutputFiles.size() << ")\n";
      return 1;
    }
    num_parts = static_cast<unsigned>(OutputFiles.size());
  }

  llvm::LLVMContext Ctx;
  llvm::SMDiagnostic Err;
  auto parse_t0 = std::chrono::steady_clock::now();
  std::unique_ptr<llvm::Module> M =
      llvm::parseIRFile(InputFilenames[0], Err, Ctx);
  auto parse_t1 = std::chrono::steady_clock::now();
  if (!M) {
    Err.print(argv[0], llvm::errs());
    return 1;
  }
  double parse_ms =
      std::chrono::duration<double, std::milli>(parse_t1 - parse_t0).count();

  llvm_module_split::PrepassMode prepass_mode =
      llvm_module_split::parsePrepassMode(PrepassOpt);
  llvm_module_split::PrepassStats prepass_stats =
      llvm_module_split::runPrepass(*M, prepass_mode);

  llvm_module_split::PartitionOptions popts;
  popts.num_partitions = num_parts;
  popts.strategy = llvm_module_split::parsePartitionStrategy(StrategyOpt);
  popts.weight_mode = llvm_module_split::parseWeightMode(WeightModeOpt);
  popts.balance_slack = BalanceSlackOpt;
  popts.merge_affinity = MergeAffinityOpt;
  popts.hub_degree_threshold = HubDegreeOpt;

  llvm_module_split::PartitionResult part_res =
      llvm_module_split::partitionModule(*M, popts);

  llvm_module_split::MaterializeOptions mopts;
  mopts.import_instr_limit = ImportInstrLimitOpt;
  mopts.max_import_ratio = MaxImportRatioOpt;
  mopts.skip_cold_imports = SkipColdImportsOpt;
  mopts.import_depth2 = ImportDepth2Opt;
  mopts.clone_constants =
      llvm_module_split::parseCloneConstantsMode(CloneConstantsOpt);
  mopts.const_clone_bytes = ConstCloneBytesOpt;
  mopts.verify = VerifyOpt;
  mopts.mangle_promoted = ManglePromotedOpt;
  mopts.emit_thinlto = ThinLTOOpt;
  mopts.thinlto_import_limit = ThinLTOImportLimitOpt;
  mopts.num_threads = ThreadsOpt;
  mopts.destructive = true;

  llvm_module_split::MaterializeStats mstats;
  std::vector<std::string> written_paths;
  if (!OutputFiles.empty()) {
    std::vector<std::string> explicit_paths(OutputFiles.begin(),
                                            OutputFiles.end());
    written_paths = llvm_module_split::materializeAndWritePartitionsToPaths(
        *M, part_res, mopts, explicit_paths, &mstats);
  } else {
    written_paths = llvm_module_split::materializeAndWritePartitions(
        *M, part_res, mopts, OutputPrefix, &mstats);
  }

  auto total_t1 = std::chrono::steady_clock::now();
  double total_ms =
      std::chrono::duration<double, std::milli>(total_t1 - total_t0).count();

  double min_w = part_res.part_weights.empty() ? 0.0 : part_res.part_weights[0];
  double max_w = min_w;
  double sum_w = 0.0;
  uint64_t total_bc_bytes = 0;
  for (size_t i = 0; i < part_res.part_weights.size(); ++i) {
    min_w = std::min(min_w, part_res.part_weights[i]);
    max_w = std::max(max_w, part_res.part_weights[i]);
    sum_w += part_res.part_weights[i];
  }
  for (const auto &ps : mstats.parts) total_bc_bytes += ps.bc_bytes;
  double avg_w =
      part_res.part_weights.empty()
          ? 1.0
          : sum_w / static_cast<double>(part_res.part_weights.size());
  double weight_skew = avg_w > 0.0 ? max_w / avg_w : 1.0;

  double cut_call_pct =
      part_res.total_call_edges > 0
          ? 100.0 * static_cast<double>(part_res.cut_call_edges) /
                static_cast<double>(part_res.total_call_edges)
          : 0.0;

  if (!QuietOpt) {
    llvm::outs() << "module_split summary (" << StrategyOpt << ", N="
                 << num_parts << ", prepass=" << PrepassOpt
                 << ", import=" << ImportInstrLimitOpt
                 << ", consts=" << CloneConstantsOpt
                 << ", thinlto=" << (ThinLTOOpt ? "on" : "off")
                 << ", threads=" << mstats.threads_used << "):\n"
                 << "  timing_ms: total=" << llvm::format("%.1f", total_ms)
                 << " parse=" << llvm::format("%.1f", parse_ms)
                 << " prepass=" << llvm::format("%.1f", prepass_stats.elapsed_ms)
                 << " partition=" << llvm::format("%.1f", part_res.elapsed_ms)
                 << " plan=" << llvm::format("%.1f", mstats.plan_ms)
                 << " serialize=" << llvm::format("%.1f", mstats.serialize_ms)
                 << " materialize="
                 << llvm::format("%.1f", mstats.materialize_ms)
                 << " verify=" << llvm::format("%.1f", mstats.verify_ms)
                 << " write=" << llvm::format("%.1f", mstats.write_ms)
                 << " thinlink=" << llvm::format("%.1f", mstats.thinlink_ms)
                 << "\n"
                 << "  prepass_fns: " << prepass_stats.fns_before << " -> "
                 << prepass_stats.fns_after
                 << "  insts: " << prepass_stats.insts_before << " -> "
                 << prepass_stats.insts_after << "\n"
                 << "  cut_call_edges: " << part_res.cut_call_edges << "/"
                 << part_res.total_call_edges << " ("
                 << llvm::format("%.1f", cut_call_pct) << "%)"
                 << "  weight_skew(max/avg): "
                 << llvm::format("%.3f", weight_skew) << "\n"
                 << "  fns: private_kept=" << mstats.total_private_fns_kept
                 << " externalized=" << mstats.total_externalized_fns
                 << " imported_ae=" << mstats.total_imported_fns << "\n"
                 << "  gvs: private_kept=" << mstats.total_private_gvs_kept
                 << " externalized=" << mstats.total_externalized_gvs
                 << " imported_ae=" << mstats.total_imported_consts << "\n"
                 << "  total_bc_mb: "
                 << llvm::format("%.2f",
                                 static_cast<double>(total_bc_bytes) /
                                     1048576.0)
                 << "\n";
  }

  if (!StatsJsonOpt.empty()) {
    llvm::json::Object root;
    root["strategy"] = std::string(StrategyOpt);
    root["weight_mode"] = std::string(WeightModeOpt);
    root["prepass"] = std::string(PrepassOpt);
    root["num_partitions"] = static_cast<int64_t>(num_parts);
    root["import_instr_limit"] = static_cast<int64_t>(ImportInstrLimitOpt);
    root["clone_constants"] = std::string(CloneConstantsOpt);
    root["thinlto"] = static_cast<bool>(ThinLTOOpt);
    root["total_ms"] = total_ms;
    root["parse_ms"] = parse_ms;
    root["prepass_ms"] = prepass_stats.elapsed_ms;
    root["partition_ms"] = part_res.elapsed_ms;
    root["plan_ms"] = mstats.plan_ms;
    root["serialize_ms"] = mstats.serialize_ms;
    root["materialize_ms"] = mstats.materialize_ms;
    root["verify_ms"] = mstats.verify_ms;
    root["write_ms"] = mstats.write_ms;
    root["thinlink_ms"] = mstats.thinlink_ms;
    root["threads_used"] = static_cast<int64_t>(mstats.threads_used);
    root["fns_before"] = static_cast<int64_t>(prepass_stats.fns_before);
    root["fns_after"] = static_cast<int64_t>(prepass_stats.fns_after);
    root["insts_before"] = static_cast<int64_t>(prepass_stats.insts_before);
    root["insts_after"] = static_cast<int64_t>(prepass_stats.insts_after);
    root["num_atomic_bundles"] =
        static_cast<int64_t>(part_res.num_atomic_bundles);
    root["total_call_edges"] = static_cast<int64_t>(part_res.total_call_edges);
    root["cut_call_edges"] = static_cast<int64_t>(part_res.cut_call_edges);
    root["cut_call_pct"] = cut_call_pct;
    root["total_ref_edges"] = static_cast<int64_t>(part_res.total_ref_edges);
    root["cut_ref_edges"] = static_cast<int64_t>(part_res.cut_ref_edges);
    root["weight_skew"] = weight_skew;
    root["private_fns_kept"] =
        static_cast<int64_t>(mstats.total_private_fns_kept);
    root["externalized_fns"] =
        static_cast<int64_t>(mstats.total_externalized_fns);
    root["imported_fns"] = static_cast<int64_t>(mstats.total_imported_fns);
    root["private_gvs_kept"] =
        static_cast<int64_t>(mstats.total_private_gvs_kept);
    root["externalized_gvs"] =
        static_cast<int64_t>(mstats.total_externalized_gvs);
    root["imported_consts"] =
        static_cast<int64_t>(mstats.total_imported_consts);
    root["total_bc_bytes"] = static_cast<int64_t>(total_bc_bytes);

    llvm::json::Array parts_arr;
    for (size_t i = 0; i < mstats.parts.size(); ++i) {
      const auto &ps = mstats.parts[i];
      llvm::json::Object po;
      po["part_id"] = static_cast<int64_t>(ps.part_id);
      po["path"] = written_paths[i];
      po["weight"] = part_res.part_weights[i];
      po["insts"] = static_cast<int64_t>(part_res.part_insts[i]);
      po["owned_fns"] = static_cast<int64_t>(ps.owned_fns);
      po["owned_gvs"] = static_cast<int64_t>(ps.owned_gvs);
      po["private_fns_kept"] = static_cast<int64_t>(ps.private_fns_kept);
      po["externalized_fns"] = static_cast<int64_t>(ps.externalized_fns);
      po["imported_fns"] = static_cast<int64_t>(ps.imported_fns);
      po["imported_fn_insts"] = static_cast<int64_t>(ps.imported_fn_insts);
      po["imported_consts"] = static_cast<int64_t>(ps.imported_consts);
      po["cloned_private_consts"] =
          static_cast<int64_t>(ps.cloned_private_consts);
      po["decl_fns"] = static_cast<int64_t>(ps.decl_fns);
      po["decl_gvs"] = static_cast<int64_t>(ps.decl_gvs);
      po["bc_bytes"] = static_cast<int64_t>(ps.bc_bytes);
      parts_arr.push_back(std::move(po));
    }
    root["parts"] = std::move(parts_arr);

    std::error_code EC;
    llvm::ToolOutputFile Out(StatsJsonOpt, EC, llvm::sys::fs::OF_Text);
    if (EC) {
      llvm::errs() << "Failed to open stats json " << StatsJsonOpt << ": "
                   << EC.message() << "\n";
      return 1;
    }
    Out.os() << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(root)));
    Out.keep();
  }

  return 0;
}
