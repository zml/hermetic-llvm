#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "llvm/IR/Module.h"
#include "tools/module_split/partitioner.h"

namespace llvm_module_split {

enum class CloneConstantsMode {
  None,
  AvailableExternally,
  PrivateUnnamed,
};

struct MaterializeOptions {
  unsigned import_instr_limit = 0;
  double max_import_ratio = 0.15;
  bool skip_cold_imports = true;
  bool import_depth2 = true;
  CloneConstantsMode clone_constants = CloneConstantsMode::AvailableExternally;
  uint64_t const_clone_bytes = 256;
  bool verify = true;
  bool mangle_promoted = true;
  bool emit_thinlto = false;
  unsigned thinlto_import_limit = 100;
  // Worker threads for parallel materialization and bitcode writing (0 = auto).
  unsigned num_threads = 0;
  // Allow moving owned definitions out of Src in place (avoids cloning bodies).
  bool destructive = false;
};

struct PartitionMaterializeStats {
  unsigned part_id = 0;
  unsigned owned_fns = 0;
  unsigned owned_gvs = 0;
  unsigned owned_aliases = 0;
  unsigned private_fns_kept = 0;
  unsigned externalized_fns = 0;
  unsigned private_gvs_kept = 0;
  unsigned externalized_gvs = 0;
  unsigned imported_fns = 0;
  uint64_t imported_fn_insts = 0;
  unsigned imported_consts = 0;
  unsigned cloned_private_consts = 0;
  unsigned decl_fns = 0;
  unsigned decl_gvs = 0;
  uint64_t bc_bytes = 0;
};

struct MaterializeStats {
  std::vector<PartitionMaterializeStats> parts;
  unsigned total_externalized_fns = 0;
  unsigned total_externalized_gvs = 0;
  unsigned total_private_fns_kept = 0;
  unsigned total_private_gvs_kept = 0;
  unsigned total_imported_fns = 0;
  unsigned total_imported_consts = 0;
  double plan_ms = 0.0;
  double serialize_ms = 0.0;
  double materialize_ms = 0.0;
  double verify_ms = 0.0;
  double write_ms = 0.0;
  double thinlink_ms = 0.0;
  unsigned threads_used = 1;
};

struct ThinLinkStats {
  unsigned num_modules = 0;
  unsigned preserved_roots = 0;
  unsigned live_summaries = 0;
  unsigned dead_summaries = 0;
  unsigned total_imported_defs = 0;
  unsigned total_exported_syms = 0;
  double elapsed_ms = 0.0;
};

CloneConstantsMode parseCloneConstantsMode(const std::string &name);

std::vector<std::unique_ptr<llvm::Module>> materializePartitionsInMemory(
    llvm::Module &Src, const PartitionResult &PartRes,
    const MaterializeOptions &Opts, MaterializeStats *OutStats = nullptr);

std::vector<std::string> materializeAndWritePartitionsToPaths(
    llvm::Module &Src, const PartitionResult &PartRes,
    const MaterializeOptions &Opts, const std::vector<std::string> &OutputPaths,
    MaterializeStats *OutStats = nullptr);

std::vector<std::string> materializeAndWritePartitions(
    llvm::Module &Src, const PartitionResult &PartRes,
    const MaterializeOptions &Opts, const std::string &OutputPrefix,
    MaterializeStats *OutStats = nullptr);

ThinLinkStats runStandaloneThinLink(const std::vector<std::string> &bc_paths,
                                    unsigned thinlto_import_limit);

}  // namespace llvm_module_split
