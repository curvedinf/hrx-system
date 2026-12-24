// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/prefix_cache.h"

#include <string.h>

#include "loom/serve/service/text/retention.h"

// Records are lookup metadata only. Native checkpoints retain their logical
// state independently, and a spare exchange slot lets a new capture pin its
// checkpoint before any older entry is released. Matching is content-keyed by
// exact consumed tokens and ordered media identity, with recency updated on
// successful admission and capture.
static iree_host_size_t loom_serve_text_prefix_cache_slots(
    const loom_serve_text_prefix_cache_t* cache) {
  return cache->capacity ? cache->capacity + 1 : 0;
}

iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache) {
  *out_cache = (loom_serve_text_prefix_cache_t){
      .host_allocator = host_allocator, .capacity = capacity};
  const iree_host_size_t slots =
      loom_serve_text_prefix_cache_slots(out_cache);
  if (!slots) {
    return iree_ok_status();
  }
  return iree_allocator_malloc_array(host_allocator, slots,
                                     sizeof(*out_cache->entries),
                                     (void**)&out_cache->entries);
}

void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code) {
  const iree_host_size_t slots =
      loom_serve_text_prefix_cache_slots(cache);
  for (iree_host_size_t i = 0; cache->entries && i < slots; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (terminal_code == IREE_STATUS_OK) {
      loom_serve_text_checkpoint_release(entry->state);
    }
    iree_allocator_free(cache->host_allocator, entry->tokens);
    loom_serve_text_chat_media_identity_deinitialize(&entry->media);
    memset(entry, 0, sizeof(*entry));
  }
  cache->count = 0;
}

void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache) {
  iree_allocator_free(cache->host_allocator, cache->entries);
  memset(cache, 0, sizeof(*cache));
}

loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens) {
  loom_serve_text_prefix_entry_t* selected = NULL;
  const iree_host_size_t slots =
      loom_serve_text_prefix_cache_slots(cache);
  for (iree_host_size_t i = 0; i < slots; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry->state && entry->count < count &&
        (!selected || entry->count > selected->count) &&
        loom_serve_text_chat_media_identity_equal_chat(&entry->media, chat) &&
        !memcmp(entry->tokens, tokens, entry->count * sizeof(*tokens))) {
      selected = entry;
    }
  }
  return selected;
}

static uint64_t loom_serve_text_prefix_cache_next_serial(
    loom_serve_text_prefix_cache_t* cache) {
  ++cache->serial;
  if (!cache->serial) {
    ++cache->serial;
  }
  return cache->serial;
}

void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry) {
  entry->serial = loom_serve_text_prefix_cache_next_serial(cache);
}

static loom_serve_text_prefix_reference_t loom_serve_text_prefix_reference(
    const loom_serve_text_prefix_entry_t* entry) {
  return entry ? (loom_serve_text_prefix_reference_t){
                     .entry = entry,
                     .incarnation = entry->incarnation,
                     .serial = entry->serial,
                 }
               : (loom_serve_text_prefix_reference_t){0};
}

void loom_serve_text_prefix_request_initialize(
    const loom_serve_text_prefix_entry_t* restored_entry,
    loom_serve_text_prefix_request_t* out_request) {
  *out_request = (loom_serve_text_prefix_request_t){
      .restored = loom_serve_text_prefix_reference(restored_entry)};
}

static bool loom_serve_text_prefix_reference_matches(
    const loom_serve_text_prefix_reference_t* reference,
    const loom_serve_text_prefix_entry_t* entry) {
  return reference->entry == entry && entry && entry->state &&
         reference->incarnation == entry->incarnation;
}

bool loom_serve_text_prefix_reference_unchanged(
    const loom_serve_text_prefix_reference_t* reference) {
  const loom_serve_text_prefix_entry_t* entry = reference->entry;
  return loom_serve_text_prefix_reference_matches(reference, entry) &&
         reference->serial == entry->serial;
}

void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry) {
  loom_serve_text_checkpoint_release(entry->state);
  iree_allocator_free(cache->host_allocator, entry->tokens);
  loom_serve_text_chat_media_identity_deinitialize(&entry->media);
  memset(entry, 0, sizeof(*entry));
  --cache->count;
}

static bool loom_serve_text_prefix_cache_eligible(
    const loom_serve_text_prefix_entry_t* entry,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  return entry->state && !entry->pending && entry != protected_entry;
}

void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  const iree_host_size_t slots =
      loom_serve_text_prefix_cache_slots(cache);
  for (iree_host_size_t i = 0; i < slots; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (loom_serve_text_prefix_cache_eligible(entry, protected_entry)) {
      loom_serve_text_retention_add_checkpoint(entry->state);
    }
  }
}

static loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_oldest(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry,
    const loom_serve_text_prefix_entry_t* preserved_entry) {
  loom_serve_text_prefix_entry_t* oldest = NULL;
  const iree_host_size_t slots =
      loom_serve_text_prefix_cache_slots(cache);
  for (iree_host_size_t i = 0; i < slots; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry != preserved_entry &&
        loom_serve_text_prefix_cache_eligible(entry, protected_entry) &&
        (!oldest || entry->serial < oldest->serial)) {
      oldest = entry;
    }
  }
  return oldest;
}

bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  loom_serve_text_prefix_entry_t* entry =
      loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
  if (!entry) {
    return false;
  }
  loom_serve_text_prefix_cache_release(cache, entry);
  return true;
}

static loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_unused(
    loom_serve_text_prefix_cache_t* cache) {
  const iree_host_size_t slots =
      loom_serve_text_prefix_cache_slots(cache);
  for (iree_host_size_t i = 0; i < slots; ++i) {
    if (!cache->entries[i].state) {
      return &cache->entries[i];
    }
  }
  return NULL;
}

// Chooses one existing entry to make room for a captured frontier. A request
// that created its own early frontier may advance it, and a restored descendant
// advances its deepest ancestor while a shallower checkpoint remains. When no
// such provenance exists, an unrelated least-recently-used entry is displaced
// before a sole matching ancestor; content-matched shared or reincarnated
// entries still advance rather than freezing the table. Protected and pending
// records are never eligible.
static loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_victim(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    const int32_t* tokens, loom_serve_text_prefix_entry_t* ancestor,
    const loom_serve_text_prefix_request_t* request,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  const bool created =
      ancestor && loom_serve_text_prefix_reference_matches(&request->created,
                                                           ancestor);
  const bool restored =
      ancestor && loom_serve_text_prefix_reference_matches(&request->restored,
                                                           ancestor);
  const loom_serve_text_prefix_entry_t* predecessor =
      ancestor ? loom_serve_text_prefix_cache_find(cache, chat,
                                                    ancestor->count, tokens)
               : NULL;
  if (created && loom_serve_text_prefix_cache_eligible(ancestor,
                                                       protected_entry)) {
    return ancestor;
  }
  if (restored && predecessor &&
      loom_serve_text_prefix_cache_eligible(ancestor, protected_entry)) {
    return ancestor;
  }
  // Preserve the longest shared ancestor while replacing an unrelated leaf.
  loom_serve_text_prefix_entry_t* other = NULL;
  if (ancestor) {
    other = loom_serve_text_prefix_cache_oldest(cache, protected_entry,
                                                ancestor);
  } else {
    other = loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
  }
  if (other) {
    return other;
  }
  // A sole restored/shared ancestor can still advance; denying capture would
  // freeze the frontier forever. Protected and pending entries remain intact.
  if (ancestor && loom_serve_text_prefix_cache_eligible(ancestor,
                                                        protected_entry)) {
    return ancestor;
  }
  return NULL;
}

iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t capture_start, iree_host_size_t extension_start,
    loom_serve_text_prefix_request_t* request,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_evicted = false;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  if (!cache->capacity || count < capture_start) {
    return iree_ok_status();
  }
  // A successfully captured frontier keeps the request on the semantic late
  // threshold even if ordinary cache pressure evicts that endpoint meanwhile.
  // This avoids turning every smaller physical cut into a new LRU capture.
  if (request->created.entry && count < extension_start) {
    return iree_ok_status();
  }
  // Include equality when checking ancestors; admission itself is strict.
  loom_serve_text_prefix_entry_t* ancestor =
      loom_serve_text_prefix_cache_find(cache, chat, count + 1, tokens);
  if (ancestor && ancestor->count == count) {
    loom_serve_text_prefix_cache_touch(cache, ancestor);
    return iree_ok_status();
  }
  if (ancestor &&
      (count < extension_start || ancestor->count >= extension_start)) {
    return iree_ok_status();
  }
  loom_serve_text_prefix_entry_t* entry =
      loom_serve_text_prefix_cache_unused(cache);
  if (!entry) {
    return iree_ok_status();
  }
  loom_serve_text_prefix_entry_t* victim = NULL;
  if (cache->count == cache->capacity) {
    victim = loom_serve_text_prefix_cache_victim(
        cache, chat, tokens, ancestor, request, protected_entry);
    if (!victim) {
      return iree_ok_status();
    }
  }
  int32_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      cache->host_allocator,
      iree_make_const_byte_span(tokens, count * sizeof(*tokens)),
      (void**)&copy));
  loom_serve_text_chat_media_identity_t media = {0};
  iree_status_t status = loom_serve_text_chat_media_identity_initialize(
      chat, cache->host_allocator, &media);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(cache->host_allocator, copy);
    return status;
  }
  // Pin the new frontier before releasing any victim so a denied native
  // checkpoint leaves the existing cache untouched.
  status = loom_serve_text_row_submit_pin(row, &entry->state, out_frontier);
  if (!iree_status_is_ok(status) || !entry->state) {
    iree_allocator_free(cache->host_allocator, copy);
    loom_serve_text_chat_media_identity_deinitialize(&media);
    return status;
  }
  entry->incarnation = loom_serve_text_prefix_cache_next_serial(cache);
  entry->tokens = copy;
  entry->count = count;
  entry->media = media;
  entry->serial = entry->incarnation;
  ++cache->count;
  request->created = loom_serve_text_prefix_reference(entry);
  if (victim) {
    loom_serve_text_prefix_cache_release(cache, victim);
    *out_evicted = true;
  }
  return iree_ok_status();
}
