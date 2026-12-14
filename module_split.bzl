"""Split an LLVM bitcode module into N locality-aware bitcode shards."""

MODULE_SPLIT_STRATEGIES = ("callgraph", "lpt", "namespace", "hash")
MODULE_SPLIT_PREPASSES = ("dce-merge", "dce", "light", "none")
MODULE_SPLIT_WEIGHT_MODES = ("balanced", "superlinear", "inst")
MODULE_SPLIT_CLONE_CONSTANTS = ("available_externally", "private-unnamed", "none")

DEFAULT_MODULE_SPLITTER = Label("//tools:module_split")

def _zero_pad(value, width):
    text = str(value)
    if len(text) >= width:
        return text
    return ("0" * (width - len(text))) + text

def _strip_ir_extension(basename):
    for suffix in (".bc", ".ll"):
        if basename.endswith(suffix):
            return basename[:-len(suffix)]
    return basename

def split_llvm_module(
        *,
        actions,
        src,
        num_partitions,
        splitter,
        name = None,
        sibling = None,
        strategy = "callgraph",
        prepass = "dce-merge",
        weight_mode = "balanced",
        clone_constants = "available_externally",
        mangle_promoted = True,
        verify = False,
        threads = 0,
        extra_args = [],
        exec_group = None,
        execution_requirements = {},
        mnemonic = "LlvmModuleSplit",
        progress_message = None):
    """Register an action that splits a single LLVM bitcode module into N `.bc` files.

    When `num_partitions == 1`, no split action is registered and `[src]` is
    returned directly.

    Args:
        actions: `ctx.actions` factory used to declare outputs and register the split action.
        src: Input LLVM bitcode (or IR) `File`.
        num_partitions: Number of output `.bc` shards to produce (`>= 1`).
        splitter: Executable `File` or `FilesToRunProvider` for `@llvm//tools:module_split`.
        name: Output filename prefix (without `.part_XX.bc`). Defaults to `src.basename`
            without its `.bc`/`.ll` suffix.
        sibling: Optional `File` forwarded to `actions.declare_file(..., sibling = sibling)`.
        strategy: Partitioning strategy (`"callgraph"`, `"lpt"`, `"namespace"`, or `"hash"`).
        prepass: Whole-module pre-split pass (`"dce-merge"`, `"dce"`, `"light"`, or `"none"`).
        weight_mode: Function weight heuristic (`"balanced"`, `"superlinear"`, or `"inst"`).
        clone_constants: Cross-partition constant handling (`"available_externally"`,
            `"private-unnamed"`, or `"none"`).
        mangle_promoted: Whether to append a deterministic module-hash suffix to promoted
            local symbols so multiple split modules in one link cannot collide.
        verify: Whether to run the LLVM IR verifier on every output shard.
        threads: Number of worker threads for parallel shard materialization (`0` = auto).
        extra_args: Additional CLI flags forwarded to `module_split`.
        exec_group: Optional execution group for the split action.
        execution_requirements: Optional execution requirements dictionary.
        mnemonic: Action mnemonic (defaults to `"LlvmModuleSplit"`).
        progress_message: Optional custom progress message.

    Returns:
        List of `num_partitions` `.bc` `File`s.
    """
    if type(num_partitions) != "int" or num_partitions < 1:
        fail("split_llvm_module: num_partitions must be a positive integer, got {!r}.".format(num_partitions))
    if strategy not in MODULE_SPLIT_STRATEGIES:
        fail("split_llvm_module: unsupported strategy {!r}; expected one of {}.".format(strategy, MODULE_SPLIT_STRATEGIES))
    if prepass not in MODULE_SPLIT_PREPASSES:
        fail("split_llvm_module: unsupported prepass {!r}; expected one of {}.".format(prepass, MODULE_SPLIT_PREPASSES))
    if weight_mode not in MODULE_SPLIT_WEIGHT_MODES:
        fail("split_llvm_module: unsupported weight_mode {!r}; expected one of {}.".format(weight_mode, MODULE_SPLIT_WEIGHT_MODES))
    if clone_constants not in MODULE_SPLIT_CLONE_CONSTANTS:
        fail("split_llvm_module: unsupported clone_constants {!r}; expected one of {}.".format(clone_constants, MODULE_SPLIT_CLONE_CONSTANTS))

    if num_partitions == 1:
        return [src]

    if splitter == None:
        fail("split_llvm_module: splitter executable is required when num_partitions > 1.")

    prefix = name if name != None else _strip_ir_extension(src.basename)
    width = max(2, len(str(num_partitions - 1)))
    declare_kwargs = {"sibling": sibling} if sibling != None else {}
    outputs = [
        actions.declare_file("{}.part_{}.bc".format(prefix, _zero_pad(i, width)), **declare_kwargs)
        for i in range(num_partitions)
    ]

    args = actions.args()
    args.add(src)
    args.add("--quiet")
    args.add("--strategy=" + strategy)
    args.add("--prepass=" + prepass)
    args.add("--weight-mode=" + weight_mode)
    args.add("--clone-constants=" + clone_constants)
    args.add("--mangle-promoted=" + ("true" if mangle_promoted else "false"))
    args.add("--verify=" + ("true" if verify else "false"))
    if threads != 0:
        args.add("--threads=" + str(threads))
    for out in outputs:
        args.add(out, format = "--output-file=%s")
    if extra_args:
        args.add_all(extra_args)

    run_kwargs = {}
    if exec_group != None:
        run_kwargs["exec_group"] = exec_group
    if execution_requirements:
        run_kwargs["execution_requirements"] = execution_requirements

    actions.run(
        executable = splitter,
        arguments = [args],
        inputs = [src],
        outputs = outputs,
        mnemonic = mnemonic,
        progress_message = progress_message or "Splitting LLVM bitcode %{{label}} ({} partitions)".format(num_partitions),
        **run_kwargs
    )
    return outputs

def _llvm_split_module_impl(ctx):
    shards = split_llvm_module(
        actions = ctx.actions,
        src = ctx.file.src,
        name = ctx.label.name,
        num_partitions = ctx.attr.num_partitions,
        splitter = ctx.executable._splitter,
        strategy = ctx.attr.strategy,
        prepass = ctx.attr.prepass,
        weight_mode = ctx.attr.weight_mode,
        clone_constants = ctx.attr.clone_constants,
        mangle_promoted = ctx.attr.mangle_promoted,
        verify = ctx.attr.verify,
        threads = ctx.attr.threads,
        extra_args = ctx.attr.extra_args,
    )
    return [DefaultInfo(files = depset(shards))]

llvm_split_module = rule(
    implementation = _llvm_split_module_impl,
    doc = "Splits a single LLVM bitcode module into N locality-aware `.bc` shards.",
    attrs = {
        "src": attr.label(
            allow_single_file = [".bc", ".ll"],
            mandatory = True,
            doc = "Input LLVM bitcode (or IR) file.",
        ),
        "num_partitions": attr.int(
            mandatory = True,
            doc = "Number of output `.bc` shards to produce (>= 1).",
        ),
        "strategy": attr.string(
            default = "callgraph",
            values = list(MODULE_SPLIT_STRATEGIES),
            doc = "Partitioning strategy.",
        ),
        "prepass": attr.string(
            default = "dce-merge",
            values = list(MODULE_SPLIT_PREPASSES),
            doc = "Whole-module pre-split optimization pass.",
        ),
        "weight_mode": attr.string(
            default = "balanced",
            values = list(MODULE_SPLIT_WEIGHT_MODES),
            doc = "Function cost weighting heuristic.",
        ),
        "clone_constants": attr.string(
            default = "available_externally",
            values = list(MODULE_SPLIT_CLONE_CONSTANTS),
            doc = "Cross-partition constant handling mode.",
        ),
        "mangle_promoted": attr.bool(
            default = True,
            doc = "Append a deterministic module-hash suffix to promoted local symbols.",
        ),
        "verify": attr.bool(
            default = False,
            doc = "Run the LLVM IR verifier on each output shard.",
        ),
        "threads": attr.int(
            default = 0,
            doc = "Number of worker threads for parallel shard materialization (0 = auto).",
        ),
        "extra_args": attr.string_list(
            doc = "Additional CLI flags forwarded to module_split.",
        ),
        "_splitter": attr.label(
            default = DEFAULT_MODULE_SPLITTER,
            executable = True,
            cfg = "exec",
        ),
    },
)
