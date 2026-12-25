// Copyright 2026 The Clover authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "mlir-c/IR.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "nanobind/nanobind.h"
#include "clover/ir/dialect_reg.h"

namespace nb = nanobind;

NB_MODULE(_clover_ext, m) {
  m.doc() = "Clover MLIR dialect Python registration extension";

  m.def(
      "register_dialect",
      [](MlirContext context, bool load) {
        MlirDialectHandle handle = mlirGetDialectHandle__clover__();
        mlirDialectHandleRegisterDialect(handle, context);
        if (load) {
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context"), nb::arg("load") = true,
      "Registers and loads the Clover dialect in the given MLIR context.");

  m.def(
      "register_upstream_dialects",
      [](MlirContext context) { mlirCloverRegisterUpstreamDialects(context); },
      nb::arg("context"),
      "Registers and loads the upstream dialects used in Clover IR (`arith`, "
      "`func`, and `scf`) in the given MLIR context.");
}
