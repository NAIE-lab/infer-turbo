# SPDX-License-Identifier: Apache-2.0
"""Adapt the v0.30.0 Mamba runner's metadata construction for #20345/#23935."""
from functools import wraps
from types import SimpleNamespace

import torch
from vllm.logger import logger


def build_reusing_gdn_layouts(original):
    from infer_turbo.attention.gdn_attn_builder import GDNReuseMixin
    from infer_turbo.ops.triton.mamba.aligned_indices import compute_aligned_state_indices

    @wraps(original)
    def build(**batch):
        groups = batch["attn_groups"]
        leaders = {}
        retained = []
        followers = []
        for group_id, entries in enumerate(groups):
            kept = []
            for group in entries:
                builder = group.get_metadata_builder(0)
                if callable(getattr(builder, "prepare_step_metadata", None)):
                    return original(**batch)
                if not isinstance(builder, GDNReuseMixin) or not builder.supports_update_block_table:
                    kept.append(group)
                    continue
                key = (group.kv_cache_spec, type(builder), batch["block_tables"][group_id].stride())
                if key in leaders:
                    followers.append((group_id, group, builder, leaders[key]))
                else:
                    leaders[key] = (group.layer_names[0], builder)
                    kept.append(group)
            retained.append(kept)

        if not followers:
            return original(**batch)
        # In v0.30.0 state-copy pointers can use request-state rather than batch
        # row order. Gather from the actual tables passed to this attention step.
        by_leader = {}
        for group_id, _, builder, (_, leader) in followers:
            by_leader.setdefault(leader, []).append((group_id, builder))
        for leader, members in by_leader.items():
            if leader.vllm_config.cache_config.mamba_cache_mode != "align":
                continue
            table_list = [batch["block_tables"][group_id] for group_id, _ in members]
            first = table_list[0]
            if not all(t.dtype == torch.int32 and t.stride() == first.stride() and t.stride(1) == 1 for t in table_list):
                for _, builder in members:
                    builder.mamba_aligned_state_indices = None
                continue
            capacity = leader.vllm_config.scheduler_config.max_num_seqs
            rows = batch["num_reqs"]
            capacity = max(rows, capacity)
            signature = (tuple(t.data_ptr() for t in table_list), first.stride(), capacity)
            cached = getattr(leader, "_turbo_gather", None)
            if cached is None or cached[0] != signature:
                ctx = SimpleNamespace(
                    is_initialized=True,
                    block_table_ptrs=torch.tensor(signature[0], device=first.device, dtype=torch.int64),
                    block_table_stride_req=first.stride(0),
                    block_size=leader.kv_cache_spec.block_size,
                    aligned_state_indices=torch.empty(
                        (len(members), capacity, 1 + leader.kv_cache_spec.num_speculative_blocks),
                        device=first.device, dtype=torch.int32,
                    ),
                )
                # Keep source allocations alive while their addresses are cached.
                leader._turbo_gather = (signature, ctx, table_list)
            ctx = leader._turbo_gather[1]
            indices = compute_aligned_state_indices(ctx, batch["seq_lens"], rows)
            for index, (_, builder) in enumerate(members):
                builder.mamba_aligned_state_indices = indices[index]

        metadata = original(**{**batch, "attn_groups": retained})
        writes = {}
        for group_id, group, builder, (first_layer, leader) in followers:
            updated = builder.update_block_table(
                metadata[first_layer], batch["block_tables"][group_id],
                graph_state_updates=writes.setdefault(leader.graph_state_updater, []),
            )
            for name in group.layer_names:
                metadata[name] = updated
        for updater, pending in writes.items():
            updater.apply(pending)
        logger.info_once("infer-turbo GDN metadata reuse active (%d follower groups)", len(followers))
        return metadata

    return build


def register_gdn():
    from vllm_ascend.ops import gdn_attn_builder as base
    from vllm_ascend.worker.v2.model_states import mamba_hybrid
    from infer_turbo.attention.gdn_attn_builder import TurboGDNBuilder, TurboGDNHostBuilder

    if base.AscendGDNAttentionMetadataBuilder is TurboGDNBuilder:
        return
    # The three baseline backend factories resolve these two globals at call time.
    base.AscendGDNAttentionMetadataBuilder = TurboGDNBuilder
    base.AscendGDNHostMetadataBuilder = TurboGDNHostBuilder
    mamba_hybrid.build_attn_metadata = build_reusing_gdn_layouts(mamba_hybrid.build_attn_metadata)
