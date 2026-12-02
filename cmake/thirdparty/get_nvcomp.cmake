# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# nvCOMP is used by the EXPERIMENTAL spill compression (see
# include/rapidsmpf/memory/spill_compression.hpp). We rely on an installed package (e.g. the
# conda `libnvcomp-dev` package, which ships `lib/cmake/nvcomp/nvcomp-config.cmake` and the
# `nvcomp::nvcomp` imported target) rather than downloading the proprietary binary via
# `rapids_cpm_nvcomp()`.
rapids_find_package(
  nvcomp REQUIRED
  BUILD_EXPORT_SET rapidsmpf-exports
  INSTALL_EXPORT_SET rapidsmpf-exports
)
