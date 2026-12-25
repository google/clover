# Copyright 2026 The Clover authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Simple wrapper for mlir-tablegen to work around bad assumption therein."""

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("@bazel_skylib//lib:paths.bzl", "paths")
load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "gentbl_filegroup", "td_library")
load(
    "//clover/tools:snapshot_helpers.bzl",
    "snapshot_banner_note",
    "snapshot_header_guard",
    "snapshot_workspace_path",
)

# Resolve macro-emitted labels relative to Clover's repository so callers in
# external Bzlmod modules do not resolve them in the caller's repository.
_BUILTIN_DIALECT_TD_FILES = Label(
    "@llvm-project//mlir:BuiltinDialectTdFiles",
)
_CLANG_FORMAT = Label("@llvm-project//clang:clang-format")
_CLOVER_OPT = Label("//clover/clover_opt:clover-opt")
_CLOVER_TBLGEN = Label("//clover/tools:clover-tblgen")
_CLOVERC = Label("//clover/cloverc:cloverc")
_CPP_EMITTER = Label("//clover/cpp_emitter:cpp_emitter")
_LLVM_SUPPORT = Label("@llvm-project//llvm:Support")
_MLIR_ASM_PARSER = Label("@llvm-project//mlir:AsmParser")
_MLIR_IR = Label("@llvm-project//mlir:IR")
_MLIR_QUANT_OPS = Label("@llvm-project//mlir:QuantOps")
_MLIR_SUPPORT = Label("@llvm-project//mlir:Support")
_MUTATION_HOOK = Label(
    "//clover/testing/differential:mutation_hook",
)
_SNAPSHOT_TEST_SH = Label("//clover/tools:snapshot_test.sh")
_UPDATE_SNAPSHOT_SH = Label("//clover/tools:update_snapshot.sh")

CloverLibraryInfo = provider(
    doc = "Propagates Clover module files and metadata across dependencies.",
    fields = {
        "modules": (
            "Depset of struct(module_name = str, file = File) in postorder."
        ),
        "transitive_files": "Depset of File in postorder.",
    },
)

# LINT.IfChange(reserved_cpp_namespaces)
RESERVED_CPP_NAMESPACES = {
    "detail": True,
    "llvm": True,
    "mlir": True,
    "std": True,
}
# LINT.ThenChange(symbols.py:reserved_cpp_namespaces)

def _is_valid_identifier(seg):
    return bool(seg) and (seg[0].isalpha() or seg[0] == "_") and all([c.isalnum() or c == "_" for c in seg.elems()])

def is_valid_clover_module_name(mod_name):
    """Validates that a Clover module name is a valid dotted identifier without reserved C++ namespaces."""
    if not mod_name:
        return False
    for seg in mod_name.split("."):
        if not _is_valid_identifier(seg) or seg in RESERVED_CPP_NAMESPACES:
            return False
    return True

def _clover_library_impl(ctx):
    pkg = ctx.label.package
    prefix = pkg + "/" if pkg else ""
    direct_modules = []
    for f in ctx.files.srcs:
        short_path = f.short_path
        if short_path.startswith(prefix):
            rel_path = short_path[len(prefix):]
        else:
            rel_path = short_path
        if rel_path.endswith(".clover"):
            rel_path = rel_path[:-len(".clover")]
        mod_name = rel_path.replace("/", ".")
        if ctx.attr.import_prefix:
            mod_name = ctx.attr.import_prefix + "." + mod_name
        if not is_valid_clover_module_name(mod_name):
            fail(
                "Invalid Clover module name %r (from %r in %s): each dotted segment must be a valid identifier and cannot use reserved C++ namespaces (%s)." % (
                    mod_name,
                    f.short_path,
                    ctx.label,
                    ", ".join(["'%s'" % ns for ns in sorted(RESERVED_CPP_NAMESPACES.keys())]),
                ),
            )
        direct_modules.append(struct(module_name = mod_name, file = f))

    transitive_modules = [
        dep[CloverLibraryInfo].modules
        for dep in ctx.attr.deps
    ]
    transitive_files = [
        dep[CloverLibraryInfo].transitive_files
        for dep in ctx.attr.deps
    ]

    modules_depset = depset(
        direct = direct_modules,
        transitive = transitive_modules,
        order = "postorder",
    )
    files_depset = depset(
        direct = ctx.files.srcs,
        transitive = transitive_files,
        order = "postorder",
    )
    return [
        CloverLibraryInfo(
            modules = modules_depset,
            transitive_files = files_depset,
        ),
        DefaultInfo(files = files_depset),
    ]

clover_library = rule(
    doc = "Defines a library of Clover (.clover) modules.",
    implementation = _clover_library_impl,
    attrs = {
        "deps": attr.label_list(
            doc = "Other clover_library dependencies providing imported modules.",
            providers = [CloverLibraryInfo],
        ),
        "import_prefix": attr.string(
            doc = (
                "Optional prefix prepended to module names in this library.\n\n" +
                "By default, module names are derived from package-relative paths:\n" +
                "a file `foo/helpers.clover` in package `//a/b` is imported as\n" +
                "`import foo.helpers`. With `import_prefix = \"tflite\"`, the same\n" +
                "file is imported as `import tflite.foo.helpers`.\n\n" +
                "Use `import_prefix` when two packages provide same-named modules\n" +
                "(e.g., `//x:helpers.clover` and `//y:helpers.clover`) and a verifier\n" +
                "depends on both. Without prefixes, the build reports an ambiguous\n" +
                "import collision. Giving each library a distinct prefix resolves it:\n\n" +
                "```python\n" +
                "# //x/BUILD:\n" +
                "clover_library(\n" +
                "    name = \"x_helpers\",\n" +
                "    srcs = [\"helpers.clover\"],\n" +
                "    import_prefix = \"x\",\n" +
                ")\n\n" +
                "# //y/BUILD:\n" +
                "clover_library(\n" +
                "    name = \"y_helpers\",\n" +
                "    srcs = [\"helpers.clover\"],\n" +
                "    import_prefix = \"y\",\n" +
                ")\n\n" +
                "# In verifier .clover file:\n" +
                "import x.helpers\n" +
                "import y.helpers\n" +
                "```"
            ),
            default = "",
        ),
        "srcs": attr.label_list(
            doc = "The .clover source files defining modules in this library.",
            allow_files = [".clover"],
            mandatory = True,
        ),
    },
)

def _clover_verifier_gen_impl(ctx):
    seen_module_pairs = {}
    for dep in ctx.attr.deps:
        for m in dep[CloverLibraryInfo].modules.to_list():
            seen_module_pairs[(m.module_name, m.file.path)] = True

    # Step 1: Compile Clover DSL source and TableGen JSON schema to unoptimized MLIR.
    raw_mlir = ctx.actions.declare_file(
        ctx.outputs.mlir_out.basename + ".raw",
        sibling = ctx.outputs.mlir_out,
    )
    clover_compile_args = ctx.actions.args()
    clover_compile_args.add("--input", ctx.file.clover_src)
    clover_compile_args.add("--json_schema", ctx.file.json_schema)
    clover_compile_args.add("--clover_ignore_environment")
    clover_compile_args.add("--clover_no_implicit_search")
    if ctx.attr.wrap_ssa_values:
        clover_compile_args.add("--wrap_ssa_values")
    for name, path in sorted(seen_module_pairs.keys()):
        clover_compile_args.add("--clover_module=%s=%s" % (name, path))
    clover_compile_args.add("--output_file", raw_mlir)

    transitive_dep_files = [
        dep[CloverLibraryInfo].transitive_files
        for dep in ctx.attr.deps
    ]
    ctx.actions.run(
        executable = ctx.executable._cloverc,
        inputs = depset(
            direct = [ctx.file.clover_src, ctx.file.json_schema],
            transitive = transitive_dep_files,
        ),
        outputs = [raw_mlir],
        arguments = [clover_compile_args],
        mnemonic = "CloverCompile",
        progress_message = "Compiling Clover spec %{label}",
    )

    # Step 2: Optimize Clover MLIR IR (CSE, canonicalization, symbol DCE).
    clover_opt_args = ctx.actions.args()
    clover_opt_args.add(raw_mlir)
    clover_opt_args.add("--clover-cleanup")
    clover_opt_args.add("--mlir-print-debuginfo")
    clover_opt_args.add("-o", ctx.outputs.mlir_out)

    ctx.actions.run(
        executable = ctx.executable._clover_opt,
        inputs = [raw_mlir],
        outputs = [ctx.outputs.mlir_out],
        arguments = [clover_opt_args],
        mnemonic = "CloverOpt",
        progress_message = "Optimizing Clover MLIR %{label}",
    )

    # Step 3: Emit unformatted C++ source and header from optimized MLIR.
    unformatted_cc = ctx.actions.declare_file(
        ctx.outputs.cc_out.basename + ".unformatted",
        sibling = ctx.outputs.cc_out,
    )
    unformatted_hdr = ctx.actions.declare_file(
        ctx.outputs.hdr_out.basename + ".unformatted",
        sibling = ctx.outputs.hdr_out,
    )

    cpp_emit_args = ctx.actions.args()
    if ctx.attr.emit_assert_notes:
        cpp_emit_args.add("--emit_assert_notes")
    if ctx.attr.emit_mutation_hooks:
        cpp_emit_args.add("--emit_mutation_hooks")
    cpp_emit_args.add("--emit_source_locations")
    cpp_emit_args.add("--headers", ctx.attr.op_header)
    cpp_emit_args.add("--input_file", ctx.outputs.mlir_out)
    cpp_emit_args.add("--output_file", unformatted_cc)
    cpp_emit_args.add("--output_header_file", unformatted_hdr)
    if ctx.attr.banner_note:
        cpp_emit_args.add("--output_banner_note", ctx.attr.banner_note)
    header_guard = ctx.attr.header_guard
    if not header_guard:
        header_guard = snapshot_header_guard(ctx.outputs.hdr_out.short_path)
    cpp_emit_args.add("--output_header_guard", header_guard)
    self_header = ctx.attr.self_header
    if not self_header:
        hdr_short_path = ctx.outputs.hdr_out.short_path
        if hdr_short_path.startswith("../"):
            # Strip external repo prefix `../<repo>/` so `#include` stays
            # workspace-relative when loaded from an external Bzlmod repo.
            parts = hdr_short_path.split("/", 2)
            hdr_short_path = parts[2] if len(parts) == 3 else hdr_short_path
        self_header = hdr_short_path
    cpp_emit_args.add("--self_header", self_header)

    ctx.actions.run(
        executable = ctx.executable._cpp_emitter,
        inputs = [ctx.outputs.mlir_out],
        outputs = [unformatted_cc, unformatted_hdr],
        arguments = [cpp_emit_args],
        mnemonic = "CloverEmitCpp",
        progress_message = "Emitting Clover C++ %{label}",
    )

    # Step 4: Format emitted C++ source and header files with clang-format.
    fmt_args = ctx.actions.args()
    fmt_args.add(ctx.executable._clang_format)
    fmt_args.add(unformatted_cc)
    fmt_args.add(ctx.outputs.cc_out)
    fmt_args.add(unformatted_hdr)
    fmt_args.add(ctx.outputs.hdr_out)

    ctx.actions.run_shell(
        command = 'set -euo pipefail && cp "$2" "$3" && cp "$4" "$5" && "$1" -style=Google -i "$3" "$5"',
        inputs = [unformatted_cc, unformatted_hdr],
        outputs = [ctx.outputs.cc_out, ctx.outputs.hdr_out],
        tools = [ctx.executable._clang_format],
        arguments = [fmt_args],
        mnemonic = "CloverClangFormat",
        progress_message = "Formatting Clover C++ %{label}",
    )

    return [
        DefaultInfo(
            files = depset([
                ctx.outputs.cc_out,
                ctx.outputs.mlir_out,
                ctx.outputs.hdr_out,
            ]),
        ),
    ]

_clover_verifier_gen = rule(
    doc = (
        "Generates C++ verifiers and MLIR IR from Clover DSL source and" +
        " TableGen JSON schema."
    ),
    implementation = _clover_verifier_gen_impl,
    attrs = {
        "banner_note": attr.string(
            doc = "Optional note included in the generated file comment banner.",
            default = "",
        ),
        "cc_out": attr.output(
            doc = "Declared output C++ source file.",
            mandatory = True,
        ),
        "clover_src": attr.label(
            doc = "Root .clover verifier specification source file.",
            allow_single_file = [".clover"],
            mandatory = True,
        ),
        "deps": attr.label_list(
            doc = "Transitive clover_library targets containing imported modules.",
            providers = [CloverLibraryInfo],
        ),
        "emit_assert_notes": attr.bool(
            doc = (
                "Whether to attach a diagnostic note (FileLineColLoc + assert" +
                " snippet) to emitted emitOpError diagnostics."
            ),
            default = False,
        ),
        "emit_mutation_hooks": attr.bool(
            doc = "Whether to emit CLOVER_SKIP_ASSERT hooks for mutation testing.",
            default = False,
        ),
        "hdr_out": attr.output(
            doc = "Declared output C++ header file.",
            mandatory = True,
        ),
        "header_guard": attr.string(
            doc = "C++ header guard macro name for the generated header.",
            default = "",
        ),
        "json_schema": attr.label(
            doc = "JSON schema file extracted from MLIR TableGen op definitions.",
            allow_single_file = [".json"],
            mandatory = True,
        ),
        "mlir_out": attr.output(
            doc = "Declared output optimized Clover MLIR file.",
            mandatory = True,
        ),
        "op_header": attr.string(
            doc = "Target dialect op header included in the generated verifier C++.",
            mandatory = True,
        ),
        "self_header": attr.string(
            doc = (
                "Optional workspace-relative path of the generated header to" +
                " #include first in the emitted .cc file."
            ),
            default = "",
        ),
        "wrap_ssa_values": attr.bool(
            doc = (
                "Temporary migration flag: if True, pass --wrap_ssa_values to" +
                " cloverc to wrap all SSA operand/result types (including" +
                " tensor/shaped and runtime_type) in ValueType."
            ),
            default = False,
        ),
        "_clang_format": attr.label(
            default = _CLANG_FORMAT,
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_clover_opt": attr.label(
            default = _CLOVER_OPT,
            executable = True,
            cfg = "exec",
        ),
        "_cloverc": attr.label(
            default = _CLOVERC,
            executable = True,
            cfg = "exec",
        ),
        "_cpp_emitter": attr.label(
            default = _CPP_EMITTER,
            executable = True,
            cfg = "exec",
        ),
    },
)

def clover_verifier_library(
        name,
        clover_src,
        op_header,
        op_deps = None,
        deps = None,
        json_schema = None,
        snapshot_hdr = None,
        snapshot_src = None,
        td_deps = None,
        td_file = None,
        emit_assert_notes = False,
        emit_mutation_hooks = False,
        build_cc = True,
        wrap_ssa_values = False,
        **kwargs):
    """Generates a C++ verifier library from a Clover DSL file and TableGen ops.

    Either `json_schema` or `td_file` (with `td_deps`) must be provided, but not
    both.

    When `snapshot_hdr` and `snapshot_src` are specified, header guard macro and
    banner notes are derived automatically from the snapshot files. In addition,
    two helper targets are generated:
      - `<name>_snapshot_test`: A test checking that generated headers and sources
        match checked-in snapshot files.
      - `<name>_update_snapshot`: A runnable target (`bazel run ...`) copying
        generated files over the checked-in snapshots.

    Args:
        name: Base name for generated targets (`<name>_json` when `td_file` is
            used, `<name>_gen`, and the `cc_library` target `<name>` when
            `build_cc` is `True`).
        clover_src: The `.clover` source file.
        op_header: Header path to `#include` in emitted C++ verifier files.
        op_deps: Optional C++ dependencies providing the dialect's op
            definitions. Required when `build_cc` is `True`; must not be set
            when `build_cc` is `False`.
        deps: Optional list of `clover_library` targets providing imported
            `.clover` modules.
        json_schema: Optional existing TableGen JSON target label. Mutually
            exclusive with `td_file`/`td_deps`.
        snapshot_hdr: Optional label of the checked-in header snapshot file.
            Must be specified together with `snapshot_src`.
        snapshot_src: Optional label of the checked-in C++ source snapshot file.
            Must be specified together with `snapshot_hdr`.
        td_deps: `td_library` targets providing `td_file` and its includes.
            Required when `td_file` is set.
        td_file: Optional label (`//...`, `@...`, `:...`) or workspace-relative
            path of the MLIR TableGen `.td` file for the dialect's ops. See
            `gentbl_json_library`.
        emit_assert_notes: Whether to attach a diagnostic note
            (`mlir::FileLineColLoc` + Clover assert statement snippet) via
            `InFlightDiagnostic::attachNote` to emitted `emitOpError`
            diagnostics.
        emit_mutation_hooks: Whether to emit `CLOVER_SKIP_ASSERT` hooks and
            define `CLOVER_MUTABLE_VERIFIERS` for mutation testing.
        build_cc: Whether to emit the `cc_library` target `<name>`. Set to
            `False` to emit only `<name>.h`, `<name>.cc`, and
            `<name>.clover.mlir` for compilation inside an existing `cc_library`.
        wrap_ssa_values: Temporary migration flag. If `True`, wrap all SSA
            operand and result types (including `tensor`/`shaped` and
            `runtime_type`) in `ValueType` and use the migrated standard
            library. Defaults to `False` so unmigrated external dialects keep
            building until migrated.
        **kwargs: Common rule attributes (such as `visibility`, `testonly`, and
            `tags`) forwarded to generated targets.
    """
    if build_cc and op_deps == None:
        fail("clover_verifier_library requires op_deps when build_cc is True")
    if not build_cc and op_deps != None:
        fail("clover_verifier_library cannot specify op_deps when build_cc is False")
    if (json_schema == None) == (td_file == None):
        fail(
            "clover_verifier_library requires exactly one of json_schema or" +
            " td_file",
        )
    if json_schema != None and td_deps != None:
        fail(
            "clover_verifier_library cannot specify td_deps when" +
            " json_schema is set",
        )
    if (snapshot_hdr == None) != (snapshot_src == None):
        fail(
            "clover_verifier_library requires both snapshot_hdr and" +
            " snapshot_src, or neither.",
        )

    has_snapshot = snapshot_hdr != None
    if has_snapshot:
        snapshot_hdr_label = native.package_relative_label(snapshot_hdr)
        snapshot_src_label = native.package_relative_label(snapshot_src)

        header_guard = snapshot_header_guard(snapshot_hdr_label)
        self_header = snapshot_workspace_path(snapshot_hdr_label)

        update_target_label = "//" + native.package_name() + ":" + name + "_update_snapshot"
        test_target_label = "//" + native.package_name() + ":" + name + "_snapshot_test"
        clover_src_label = native.package_relative_label(clover_src)
        clover_src_target = "//" + clover_src_label.package + ":" + clover_src_label.name

        banner_note = snapshot_banner_note(
            clover_src = clover_src_target,
            update_target = update_target_label,
            test_target = test_target_label,
        )
    else:
        banner_note = None
        header_guard = None
        self_header = None
        snapshot_hdr_label = None
        snapshot_src_label = None
        update_target_label = None

    if json_schema != None:
        json_label = json_schema
    else:
        json_target = name + "_json"
        gentbl_json_library(
            name = json_target,
            td_file = td_file,
            deps = td_deps or [],
            **kwargs
        )
        json_label = ":" + json_target

    cc_out = name + ".cc"
    mlir_out = name + ".clover.mlir"
    hdr_out = name + ".h"

    if has_snapshot and build_cc:
        fail(
            "clover_verifier_library requires build_cc = False when" +
            " snapshot_hdr/snapshot_src are set.",
        )

    _clover_verifier_gen(
        name = name + "_gen",
        banner_note = banner_note or "",
        cc_out = cc_out,
        clover_src = clover_src,
        deps = deps or [],
        emit_assert_notes = emit_assert_notes,
        emit_mutation_hooks = emit_mutation_hooks,
        hdr_out = hdr_out,
        header_guard = header_guard or "",
        json_schema = json_label,
        mlir_out = mlir_out,
        op_header = op_header,
        self_header = self_header or "",
        wrap_ssa_values = wrap_ssa_values,
        **kwargs
    )

    if build_cc:
        verifier_deps = op_deps + [
            _LLVM_SUPPORT,
            _MLIR_ASM_PARSER,
            _MLIR_IR,
            _MLIR_QUANT_OPS,
            _MLIR_SUPPORT,
        ]
        if emit_mutation_hooks:
            verifier_deps = verifier_deps + [
                _MUTATION_HOOK,
            ]

        cc_library(
            name = name,
            srcs = [cc_out],
            hdrs = [hdr_out],
            defines = ["CLOVER_MUTABLE_VERIFIERS"] if emit_mutation_hooks else [],
            deps = verifier_deps,
            **kwargs
        )

    if has_snapshot:
        sh_test(
            name = name + "_snapshot_test",
            srcs = [_SNAPSHOT_TEST_SH],
            args = [
                "--update_target=" + update_target_label,
                "$(rootpath :" + hdr_out + ")",
                "$(rootpath " + str(snapshot_hdr_label) + ")",
                "$(rootpath :" + cc_out + ")",
                "$(rootpath " + str(snapshot_src_label) + ")",
            ],
            data = [
                ":" + cc_out,
                ":" + hdr_out,
                snapshot_hdr_label,
                snapshot_src_label,
            ],
            tags = kwargs.get("tags", []),
            testonly = kwargs.get("testonly", False),
        )

        sh_binary(
            name = name + "_update_snapshot",
            srcs = [_UPDATE_SNAPSHOT_SH],
            args = [
                "$(rootpath :" + hdr_out + ")",
                snapshot_workspace_path(snapshot_hdr_label),
                "$(rootpath :" + cc_out + ")",
                snapshot_workspace_path(snapshot_src_label),
            ],
            data = [
                ":" + cc_out,
                ":" + hdr_out,
            ],
            tags = kwargs.get("tags", []),
            testonly = kwargs.get("testonly", False),
        )

def gentbl_cc_wrapper(name, td_file, kind, deps = []):
    """Wrapper for gentbl_cc_library to work around bad assumption therein."""
    gentbl_cc_library(
        name = name,
        tbl_outs = {
            name + ".h.inc": [
                "-gen-" + kind + "-decls",
                "-dialect=clover",
            ],
            name + ".cc.inc": [
                "-gen-" + kind + "-defs",
                "-dialect=clover",
            ],
        },
        tblgen = "@llvm-project//mlir:mlir-tblgen",
        td_file = td_file,
        deps = deps,
    )

def _resolve_td_file_path(td_file):
    """Resolves a `.td` label or workspace-relative path to an execroot path.

    Args:
        td_file: Label string (`//...`, `@...`, `:...`) or workspace-relative
            path of an MLIR TableGen file.

    Returns:
        The execroot-relative path of `td_file`, as a string.
    """
    if td_file.startswith("//") or td_file.startswith("@") or td_file.startswith(":"):
        td_label = native.package_relative_label(td_file)
        base = (
            paths.join(td_label.workspace_root, td_label.package) if td_label.workspace_root else td_label.package
        )
        return paths.join(base, td_label.name) if base else td_label.name
    return td_file

def gentbl_json_library(name, td_file, deps, out_file = None, **kwargs):
    """Generate a JSON file from an MLIR tablegen file.

    `td_file` may be either a label (`//...`, `@...`, `:...`) or a
    workspace-relative path. In both cases its path is passed as a string to
    `clover-tblgen` while `srcs` consumes `deps`, so `td_file` can come from a
    `td_library` in `deps` without its owning package having to `exports_files`
    it.

    Args:
        name: Name for the eventually-defined rule / this macro.
        td_file: Label or workspace-relative path of the MLIR TableGen file from
            which to generate the JSON file (e.g.,
            `"@llvm-project//mlir:include/mlir/Dialect/Tensor/IR/TensorOps.td"`
            or `"tensorflow/compiler/mlir/lite/ir/tfl_ops.td"`).
            Must be provided by one of `deps`.
        deps: `td_library` targets providing `td_file` and everything it
            includes.
        out_file: Optional output filename. Defaults to
            `paths.basename(td_path) + ".json"`.
        **kwargs: Additional rule attributes forwarded to `native.genrule`.
    """
    if not deps:
        fail("gentbl_json_library requires deps providing td_file")

    td_path = _resolve_td_file_path(td_file)
    deps = deps + [
        _BUILTIN_DIALECT_TD_FILES,
    ]
    include_paths = []
    for dep in deps:
        target_label = native.package_relative_label(dep)
        package_path = (
            paths.join(target_label.workspace_root, target_label.package) if target_label.workspace_root else target_label.package
        )
        include_paths.append(package_path or ".")
        include_paths.append(paths.join(package_path, "include"))

    include_str = " ".join(["-I" + x for x in include_paths])

    if out_file == None:
        out_file = paths.basename(td_path) + ".json"

    # mlir-tblgen has no JSON backend, so use clover-tblgen, which always emits
    # the equivalent of `llvm-tblgen -dump-json`.
    args = " ".join([
        "$(location %s)" % _CLOVER_TBLGEN,
        include_str,
        td_path,
        "> $(location {})".format(out_file),
    ])

    native.genrule(
        name = name,
        outs = [out_file],
        cmd = args,
        srcs = deps,
        tools = [
            _CLOVER_TBLGEN,
        ],
        **kwargs
    )

def gentbl_py_op_filegroup(name, td_file, out, dialect, deps):
    """Generate Python bindings for ops in MLIR tablegen files.

    Args:
        name: Name for the eventually-defined rule / this macro.
        td_file: The MLIR TableGen file from which to generate ops.
        out: The file to which to write the generated source.
        dialect: The MLIR dialect to bind.
        deps: Any libs required by / referenced in the generated source.
    """

    gentbl_filegroup(
        name = name,
        tbl_outs = [
            (
                [
                    "-gen-python-op-bindings",
                    "-bind-dialect=" + dialect,
                ],
                out,
            ),
        ],
        tblgen = "@llvm-project//mlir:mlir-tblgen",
        td_file = td_file,
        deps = deps + [
            "@llvm-project//mlir:OpBaseTdFiles",
        ],
    )

def gentbl_py_filegroup(name, td_file, kind, out, dialect, deps):
    """Generate Python bindings for enums in MLIR tablegen files.

    Args:
        name: Name for the eventually-defined rule / this macro.
        td_file: The MLIR TableGen file from which to generate enums.
        kind: The kind of Python bindings to generate (e.g., "enum" or "op").
        out: The file to which to write the generated source.
        dialect: The MLIR dialect to bind.
        deps: Any libs required by / referenced in the generated source.
    """

    rule_name = name
    out_file = out
    if kind == "enum":
        rule_name = "_" + name
        out_file = "_" + out
    gentbl_filegroup(
        name = rule_name,
        tbl_outs = [
            (
                [
                    "-gen-python-" + kind + "-bindings",
                    "-bind-dialect=" + dialect,
                ],
                out_file,
            ),
        ],
        tblgen = "@llvm-project//mlir:mlir-tblgen",
        td_file = td_file,
        deps = deps + [
            "@llvm-project//mlir:OpBaseTdFiles",
        ],
    )

    if kind == "enum":
        # Fix the relative import generated by mlir-tblgen.
        native.genrule(
            name = name,
            srcs = [out_file],
            outs = [out],
            cmd = "cat $(location :" + out_file + ") | sed -e 's/^from \\.\\.ir/from mlir\\.ir/g' > $@",
        )

def clover_attrs(
        name,
        td_file,
        td_deps = [],
        build_cc = False,
        build_py = False,
        build_td = True):
    """Generates TableGen, C++, and Python targets for Clover attributes.

    Args:
        name: Name for the generated targets.
        td_file: The MLIR TableGen file for attributes.
        td_deps: `td_library` targets providing `td_file` and its includes.
        build_cc: Whether to generate C++ enum declarations and definitions.
        build_py: Whether to generate Python enum bindings.
        build_td: Whether to generate TableGen filegroup and JSON targets.
    """
    if build_td:
        clover_td_targets(
            name = name,
            td_file = td_file,
            td_deps = td_deps,
        )

    if build_cc:
        gentbl_cc_library(
            name = name + "_cc",
            tbl_outs = {
                name + "_cc.h.inc": ["-gen-enum-decls"],
                name + "_cc.cc.inc": ["-gen-enum-defs"],
            },
            tblgen = "@llvm-project//mlir:mlir-tblgen",
            td_file = td_file,
            deps = td_deps,
        )

    if build_py:
        gentbl_py_filegroup(
            name = name + "_py_gen",
            td_file = td_file,
            kind = "enum",
            out = name + ".py",
            dialect = "clover",
            deps = ([":" + name + "_td_files"] if build_td else []) + td_deps,
        )

        py_library(
            name = name + "_py",
            srcs = [
                "_ods_common.py",
                ":" + name + "_py_gen",
            ],
            # TODO: How to properly handle these deps?
            deps = [
                "//deps/mlir",
                "//deps/mlir:core",
                "//deps/mlir:ir",
            ],
        )

def clover_dialect(name, td_file, td_deps = [], build_cc = False):
    clover_td_targets(
        name = name,
        td_file = td_file,
        td_deps = td_deps,
    )

    if build_cc:
        gentbl_cc_wrapper(
            name = name + "_cc",
            td_file = td_file,
            kind = "dialect",
            deps = td_deps,
        )

def clover_ops(
        name,
        td_file,
        td_deps = [],
        build_cc = False,
        build_py = False,
        build_td = True):
    """Generates TableGen, C++, and Python targets for Clover ops.

    Args:
        name: Name for the generated targets.
        td_file: The MLIR TableGen file for operations.
        td_deps: `td_library` targets providing `td_file` and its includes.
        build_cc: Whether to generate C++ op declarations and definitions.
        build_py: Whether to generate Python op bindings.
        build_td: Whether to generate TableGen filegroup and JSON targets.
    """
    if build_td:
        clover_td_targets(
            name = name,
            td_file = td_file,
            td_deps = td_deps,
        )

    if build_cc:
        gentbl_cc_wrapper(
            name = name + "_cc",
            td_file = td_file,
            kind = "op",
            deps = td_deps,
        )

    if build_py:
        gentbl_py_filegroup(
            name = name + "_py_gen",
            td_file = td_file,
            kind = "op",
            out = name + ".py",
            dialect = "clover",
            deps = ([":" + name + "_td_files"] if build_td else []) + td_deps,
        )

        # These don't successfully typecheck.
        py_library(
            name = name + "_py",
            srcs = [
                "_ods_common.py",
                ":" + name + "_py_gen",
            ],
            # TODO: How to properly handle deps?
            deps = [
                "//deps/mlir",
                "//deps/mlir:core",
                "//deps/mlir:ir",
            ],
        )

def clover_types(name, td_file, td_deps = [], build_cc = False):
    clover_td_targets(
        name = name,
        td_file = td_file,
        td_deps = td_deps,
    )

    if build_cc:
        gentbl_cc_wrapper(
            name = name + "_cc",
            td_file = td_file,
            kind = "typedef",
            deps = td_deps,
        )

def clover_td_targets(
        name,
        td_file,
        td_deps = []):
    td_library_name = name + "_td_files"
    td_library(
        name = td_library_name,
        srcs = [td_file],
        deps = td_deps,
    )

    gentbl_json_library(
        name = name + "_json",
        td_file = paths.join(native.package_name(), td_file),
        deps = [":" + td_library_name] + td_deps,
    )
