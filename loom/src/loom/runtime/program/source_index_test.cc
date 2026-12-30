// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests the code objects a package declares. The source index opens each as
// it is built, so that one missing or empty fails the catalog then, and folds
// its bytes into the identity a compilation cache is keyed by.

#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "iree/base/tooling/flags.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/program/source_index.h"
#include "loom/runtime/program/sources.h"
#include "loomc/iree.h"

IREE_FLAG(string, extern_module, "", "Loom module that names a code object.");
IREE_FLAG(string, extern_code_object, "", "Bytes of a code object.");

namespace {

using CodeObjects = std::vector<iree_string_view_t>;

std::string StatusToStringAndFree(iree_status_t status) {
  iree_allocator_t allocator = iree_allocator_system();
  char* buffer = nullptr;
  iree_host_size_t buffer_length = 0;
  std::string result = iree_status_code_string(iree_status_code(status));
  if (iree_status_to_string(status, &allocator, &buffer, &buffer_length)) {
    result.assign(buffer, buffer_length);
    iree_allocator_free(allocator, buffer);
  }
  iree_status_free(status);
  return result;
}

std::vector<char> ReadBytes(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::vector<char>(std::istreambuf_iterator<char>(stream),
                           std::istreambuf_iterator<char>());
}

bool SameDigest(const loom_sha256_t& a, const loom_sha256_t& b) {
  return memcmp(a.bytes, b.bytes, sizeof(a.bytes)) == 0;
}

// A package directory. A package carries the code objects of its external
// kernels beside the modules that name them, and declares them.
class SourceIndexTest : public ::testing::Test {
 protected:
  void SetUp() override {
    directory_ = std::filesystem::temp_directory_path() /
                 ("loom-source-index-" + std::to_string(getpid()));
    std::filesystem::remove_all(directory_);
    std::filesystem::create_directories(directory_);
    module_ =
        std::filesystem::absolute(std::string(FLAG_extern_module)).string();
    code_object_ = ReadBytes(
        std::filesystem::absolute(std::string(FLAG_extern_code_object)));
    ASSERT_FALSE(code_object_.empty());
  }

  void TearDown() override { std::filesystem::remove_all(directory_); }

  void Write(const std::string& name, const std::vector<char>& bytes) const {
    std::ofstream stream(directory_ / name, std::ios::binary);
    stream.write(bytes.data(), bytes.size());
    ASSERT_TRUE(stream.good());
  }

  // Builds the index of the package declaring |code_objects|, beside the one
  // module. An identity is wanted unless NULL.
  iree_status_t Build(const CodeObjects& code_objects,
                      loom_sha256_t* out_identity) const {
    const iree_string_view_t providers[] = {
        iree_make_cstring_view(module_.c_str())};
    const loom_runtime_sources_t sources = {
        .base_directory = iree_make_cstring_view(directory_.c_str()),
        .count = IREE_ARRAYSIZE(providers),
        .values = providers,
        .code_object_count = code_objects.size(),
        .code_objects = code_objects.data(),
    };
    const iree_allocator_t allocator = iree_allocator_system();
    loomc_context_t* context = nullptr;
    IREE_RETURN_IF_ERROR(iree_status_from_loomc(loomc_context_create(
        nullptr, loomc_allocator_from_iree(allocator), &context)));
    loom_runtime_compilation_report_t report = {};
    loomc_link_index_t* index = nullptr;
    iree_status_t status = loom_runtime_source_index_create(
        context, &sources, nullptr, &report, allocator, out_identity, &index);
    loomc_link_index_release(index);
    loomc_context_release(context);
    return status;
  }

  std::filesystem::path directory_;
  // The module lies outside the package; only its code objects vary here.
  std::string module_;
  std::vector<char> code_object_;
};

TEST_F(SourceIndexTest, DeclaredCodeObjectBytesJoinTheIdentity) {
  const CodeObjects declared = {IREE_SV("rms_norm_g128_fp32.co")};
  Write("rms_norm_g128_fp32.co", code_object_);
  loom_sha256_t first = {};
  loom_sha256_t again = {};
  loom_sha256_t replaced = {};
  IREE_ASSERT_OK(Build(declared, &first));
  IREE_ASSERT_OK(Build(declared, &again));
  EXPECT_TRUE(SameDigest(first, again));

  // A replaced code object is a new generation, not a stale stage.
  std::vector<char> other = code_object_;
  other[other.size() / 2] ^= 0x5A;
  Write("rms_norm_g128_fp32.co", other);
  IREE_ASSERT_OK(Build(declared, &replaced));
  EXPECT_FALSE(SameDigest(first, replaced));
}

TEST_F(SourceIndexTest, OnlyDeclaredCodeObjectsJoinTheIdentity) {
  const CodeObjects none = {};
  const CodeObjects declared = {IREE_SV("rms_norm_g128_fp32.co")};
  Write("rms_norm_g128_fp32.co", code_object_);
  loom_sha256_t undeclared = {};
  loom_sha256_t with = {};
  loom_sha256_t beside = {};
  IREE_ASSERT_OK(Build(none, &undeclared));
  IREE_ASSERT_OK(Build(declared, &with));
  EXPECT_FALSE(SameDigest(undeclared, with));

  // A file the package carries but does not declare is no part of it.
  Write("other.co", {'c', 'o'});
  IREE_ASSERT_OK(Build(none, &beside));
  EXPECT_TRUE(SameDigest(undeclared, beside));
}

TEST_F(SourceIndexTest, AMissingDeclaredCodeObjectFailsTheIndex) {
  const CodeObjects declared = {IREE_SV("absent.co")};
  loom_sha256_t identity = {};
  EXPECT_THAT(StatusToStringAndFree(Build(declared, &identity)),
              testing::HasSubstr("declared code object 'absent.co'"));
  // Checked as well when no identity is wanted.
  EXPECT_FALSE(iree_status_is_ok(Build(declared, nullptr)));
}

TEST_F(SourceIndexTest, AnEmptyDeclaredCodeObjectFailsTheIndex) {
  Write("empty.co", {});
  const CodeObjects declared = {IREE_SV("empty.co")};
  loom_sha256_t identity = {};
  EXPECT_THAT(StatusToStringAndFree(Build(declared, &identity)),
              testing::HasSubstr("code object 'empty.co' is empty"));
}

}  // namespace
