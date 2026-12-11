# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm-ascend #20345 for the v0.30.0 builder.
from copy import copy
from dataclasses import replace

import torch
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID, mamba_get_block_table_tensor
from vllm_ascend.ops.gdn_attn_builder import (
    AscendGDNAttentionMetadataBuilder,
    AscendGDNHostMetadataBuilder,
    GDNSpecCausalConv1dMetadata,
    GDNSpecDecodeMetadata,
    _materialize_graph_request_tensor,
    _remove_spec_graph_padding_queries,
)
from infer_turbo.ops.triton.mamba.graph_state import GDNGraphStateUpdater


class GDNReuseMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.supports_update_block_table = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and not getattr(self.kv_cache_spec, "num_prefill_checkpoint_blocks", 0)
        )
        self.mamba_aligned_state_indices = None
        self._decode_layout_key = None
        self._decode_layout_metadata = None
        self._spec_state_view = None
        self.graph_state_updater = GDNGraphStateUpdater()

    def _materialize_cached_spec_decode(self, metadata: GDNAttentionMetadata, graph_request_count: int) -> None:
        """Refresh graph-owned pure decode buffers in one NPU launch."""
        from infer_turbo.ops.triton.mamba.cached_decode import materialize_cached_gdn_decode

        assert self.spec_actual_seq_lengths is not None
        actual_request_count = metadata.num_spec_decodes
        token_count = metadata.spec_token_indx.numel()
        assert metadata.non_spec_token_indx.numel() == 0
        materialize_cached_gdn_decode(
            metadata.spec_state_indices_tensor,
            metadata.spec_query_start_loc,
            metadata.num_accepted_tokens,
            metadata.spec_token_indx,
            self.spec_state_indices_tensor,
            self.spec_query_start_loc,
            self.num_accepted_tokens,
            self.spec_token_indx,
            self.spec_sequence_masks,
            self.spec_actual_seq_lengths,
            actual_request_count,
            graph_request_count,
        )
        metadata.spec_state_indices_tensor = self.spec_state_indices_tensor[:graph_request_count]
        metadata.spec_query_start_loc = self.spec_query_start_loc[: graph_request_count + 1]
        metadata.num_accepted_tokens = self.num_accepted_tokens[:graph_request_count]
        metadata.spec_sequence_masks = self.spec_sequence_masks[:graph_request_count]
        metadata.spec_token_indx = self.spec_token_indx[:token_count]
        metadata.non_spec_token_indx = self.non_spec_token_indx[:0]
        if metadata.spec_decode_metadata is None:
            metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
                spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                    query_start_loc=metadata.spec_query_start_loc,
                    cache_indices=metadata.spec_state_indices_tensor,
                    num_accepted_tokens=metadata.num_accepted_tokens,
                ),
                actual_seq_lengths=self.spec_actual_seq_lengths[: graph_request_count + 1],
            )
        else:
            # Keep the descriptor's adaptive policy fields and the
            # actual_seq_lengths=None contract; only the refreshed buffers move.
            spec = metadata.spec_decode_metadata
            metadata.spec_decode_metadata = replace(
                spec,
                spec_causal_conv1d=replace(
                    spec.spec_causal_conv1d,
                    query_start_loc=metadata.spec_query_start_loc,
                    cache_indices=metadata.spec_state_indices_tensor,
                    num_accepted_tokens=metadata.num_accepted_tokens,
                ),
            )

    def _get_decode_layout_key(
        self,
        common: CommonAttentionMetadata,
        draft_tokens: torch.Tensor | None,
        accepted_tokens: torch.Tensor | None,
        num_actual_reqs: int | None,
    ) -> tuple | None:
        """Identify a pure MRV2 decode layout using host metadata only."""
        if not (self.supports_update_block_table and self.use_full_cuda_graph and self.use_spec_decode):
            return None
        if draft_tokens is None or accepted_tokens is None or draft_tokens.device.type != "cpu":
            return None
        graph_reqs = common.num_reqs
        actual_reqs = graph_reqs if num_actual_reqs is None else num_actual_reqs
        if not 0 < actual_reqs <= graph_reqs or draft_tokens.numel() < graph_reqs:
            return None
        prefilling = common.is_prefilling
        if prefilling is not None:
            if prefilling.device.type != "cpu" or any(prefilling[:actual_reqs].tolist()):
                return None
        drafts = tuple(draft_tokens[:graph_reqs].tolist())
        if any(count < 0 for count in drafts[:actual_reqs]):
            return None
        queries = tuple(common.query_start_loc_cpu[: graph_reqs + 1].tolist())
        if len(queries) != graph_reqs + 1 or any(
            not 0 < queries[i + 1] - queries[i] <= self.num_spec + 1 for i in range(actual_reqs)
        ):
            return None
        host_lengths = common.seq_lens_cpu_upper_bound
        # Padding normalization depends on zero host lengths, not their values.
        padding = None if host_lengths is None else tuple(length == 0 for length in host_lengths[:graph_reqs].tolist())
        return (graph_reqs, actual_reqs, queries, drafts, padding, common.num_actual_tokens)

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
    ) -> GDNAttentionMetadata:
        # Normalize FIA's full-width dummy queries before slicing requests:
        # its common token count may still include those inactive rows.
        layout_key = self._get_decode_layout_key(
            common_attn_metadata, num_decode_draft_tokens_cpu, num_accepted_tokens, num_actual_reqs
        )
        # Preserve padding normalization and its current query Tensor before
        # reusing a host layout. Captured inputs can be overwritten by other
        # executions even when the next batch has the same host shape.
        if layout_key is not None and layout_key == self._decode_layout_key:
            common_attn_metadata = _remove_spec_graph_padding_queries(
                common_attn_metadata,
                num_decode_draft_tokens_cpu,
            )
            assert self._decode_layout_metadata is not None
            assert num_accepted_tokens is not None
            # Ascend descriptors are attached dynamically on older vLLM
            # releases, so dataclasses.replace would discard those fields.
            metadata = copy(self._decode_layout_metadata)
            num_reqs = metadata.gdn_num_reqs
            metadata.gdn_seq_lens = common_attn_metadata.seq_lens[:num_reqs]
            metadata.spec_query_start_loc = common_attn_metadata.query_start_loc[: num_reqs + 1]
            # A cached pure decode layout has an identity speculative row map.
            # Keep current accepted counts in the graph-owned buffer below.
            metadata.num_accepted_tokens = num_accepted_tokens[:num_reqs]
            aligned = self.mamba_aligned_state_indices
            block_table = (
                aligned[:num_reqs]
                if aligned is not None
                else mamba_get_block_table_tensor(
                    common_attn_metadata.block_table_tensor[:num_reqs],
                    metadata.gdn_seq_lens,
                    self.kv_cache_spec,
                    self.vllm_config.cache_config.mamba_cache_mode,
                )
            )
            metadata.spec_state_indices_tensor = block_table[:, : self.num_spec + 1]
            if (
                self._USE_COMMON_KERNEL_METADATA
                and metadata.spec_state_indices_tensor.device.type == "npu"
                and all(
                    value.dtype == torch.int32
                    for value in (
                        metadata.spec_state_indices_tensor,
                        metadata.spec_query_start_loc,
                        metadata.num_accepted_tokens,
                        metadata.spec_token_indx,
                    )
                )
            ):
                self._materialize_cached_spec_decode(metadata, common_attn_metadata.num_reqs)
            else:
                self._pad_spec_decode_metadata(metadata, common_attn_metadata.num_reqs)
                self._attach_spec_decode_metadata(metadata)
            return metadata
        self._decode_layout_key = None
        self._decode_layout_metadata = None
        attn_metadata = super().build(
            common_prefix_len, common_attn_metadata, num_accepted_tokens,
            num_decode_draft_tokens_cpu, fast_build, num_actual_reqs,
        )
        graph_request_count = common_attn_metadata.num_reqs
        rows = graph_request_count if num_actual_reqs is None else num_actual_reqs
        attn_metadata.gdn_num_reqs = rows
        attn_metadata.gdn_seq_lens = common_attn_metadata.seq_lens[:rows]
        num_spec_decodes = attn_metadata.num_spec_decodes
        attn_metadata.spec_sequence_indices = self.spec_sequence_indices[:num_spec_decodes]
        attn_metadata.non_spec_sequence_indices = self.non_spec_sequence_indices[:rows - num_spec_decodes]
        if (
            layout_key is not None
            and num_spec_decodes == num_actual_reqs
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
            and self._can_pad_spec_decode(graph_request_count, attn_metadata.num_spec_decode_tokens)
            and getattr(attn_metadata, "checkpoint", None) is None
        ):
            self._decode_layout_key = layout_key
            # The template owns immutable layout sources, not captured inputs.
            # Every hit copies them back into the current graph buffers.
            template = copy(attn_metadata)
            for name in (
                "spec_sequence_masks",
                "spec_token_indx",
                "non_spec_token_indx",
                "spec_sequence_indices",
                "non_spec_sequence_indices",
            ):
                layout_source = getattr(attn_metadata, name)
                setattr(template, name, None if layout_source is None else layout_source.clone())
            self._decode_layout_metadata = template
        return attn_metadata

    def update_block_table(
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor | None = None,
        graph_state_updates: list | None = None,
    ) -> GDNAttentionMetadata:
        """Follow upstream's update contract: replace only group-local inputs.

        Request tensors, graph buffers, chunks and recurrent lengths stay shared
        with the first group. Ascend's conv descriptors must rebind cache IDs.
        GDN does not consume slot_mapping.
        """
        assert self.supports_update_block_table
        m = metadata
        if (
            graph_state_updates is not None
            and self.use_full_cuda_graph
            and m.num_prefills == 0
            and m.num_decodes == 0
            and m.num_spec_decodes > 0
            and getattr(m, "checkpoint", None) is None
            and self._can_pad_spec_decode(m.spec_query_start_loc.size(0) - 1, m.num_spec_decode_tokens)
        ):
            # The batched writer already bounds live rows and state columns.
            # Pass the full current table instead of rebuilding prefix views
            # for every cache group, and reuse only the captured output view.
            source = blk_table
            if self.vllm_config.cache_config.mamba_cache_mode == "align":
                source = self.mamba_aligned_state_indices
                if source is None:
                    # vLLM #58737 asserts block_table rows match seq_lens rows.
                    source = mamba_get_block_table_tensor(
                        blk_table[: m.gdn_seq_lens.shape[0]], m.gdn_seq_lens, self.kv_cache_spec, "align"
                    )
            graph_rows = m.spec_query_start_loc.size(0) - 1
            view = self._spec_state_view
            if (
                view is None
                or view.size(0) != graph_rows
                or view.data_ptr() != self.spec_state_indices_tensor.data_ptr()
            ):
                view = self.spec_state_indices_tensor[:graph_rows]
                self._spec_state_view = view
            graph_state_updates.append(
                (
                    source,
                    self.spec_state_indices_tensor,
                    m.num_spec_decodes,
                    graph_rows,
                    self._SPEC_GRAPH_PAD_SLOT_ID,
                    None,
                )
            )
            result = copy(m)
            result.spec_state_indices_tensor = view
            result.non_spec_state_indices_tensor = result.prefill_state_indices = None
            if m.spec_decode_metadata is not None:
                spec = m.spec_decode_metadata
                # Preserve the adaptive/fixed-length policy flags and the
                # actual_seq_lengths contract; only the state view changes.
                result.spec_decode_metadata = replace(
                    spec,
                    spec_causal_conv1d=replace(spec.spec_causal_conv1d, cache_indices=view),
                )
            return result
        block_table = blk_table[: m.gdn_num_reqs]
        # vLLM #58737 derives num_reqs from the block table and asserts that
        # seq_lens has the same number of rows. Ascend's unpadded() keeps the
        # padded block-table rows, so on vLLM main pass only the real request
        # rows (same rule as build()).
        if self.vllm_config.cache_config.mamba_cache_mode != "none" and block_table.shape[0] != m.gdn_seq_lens.shape[0]:
            block_table = block_table[: m.gdn_seq_lens.shape[0]]
        if self.vllm_config.cache_config.mamba_cache_mode == "align":
            aligned = self.mamba_aligned_state_indices
            if aligned is not None:
                block_table = aligned[: m.gdn_num_reqs]
            elif m.gdn_num_reqs == 0:
                block_table = block_table[:, : 1 + self.kv_cache_spec.num_speculative_blocks]
            else:
                block_table = mamba_get_block_table_tensor(block_table, m.gdn_seq_lens, self.kv_cache_spec, "align")
        spec_indices = non_spec_indices = prefill_indices = conv_cache_indices = None
        if m.spec_sequence_masks is None:
            non_spec_indices = block_table[:, 0]
            conv_cache_indices = block_table
            if m.num_prefills > 0:
                prefill_indices = non_spec_indices[m.num_decodes :]
        elif m.num_prefills == 0:
            # Like upstream, pure decode rows form a prefix before graph padding.
            spec_indices = block_table[: m.num_spec_decodes, : self.num_spec + 1]
        else:
            spec_indices = torch.index_select(block_table[:, : self.num_spec + 1], 0, m.spec_sequence_indices)
            non_spec_indices = torch.index_select(block_table[:, 0], 0, m.non_spec_sequence_indices)
            prefill_indices = conv_cache_indices = non_spec_indices

        clear_spec = self.use_full_cuda_graph and self.use_spec_decode and m.num_spec_decodes == 0
        if clear_spec and (graph_state_updates is None or m.num_prefills > 0):
            # The first build already clears shared query/accepted/length inputs.
            # Each group's captured physical state input still needs clearing.
            self.spec_state_indices_tensor[: m.non_spec_query_start_loc.size(0) - 1].fill_(PAD_SLOT_ID)
        if (
            self.use_full_cuda_graph
            and m.num_prefills == 0
            and m.num_decodes == 0
            and m.num_spec_decodes > 0
            and self._can_pad_spec_decode(m.spec_query_start_loc.size(0) - 1, m.num_spec_decode_tokens)
        ):
            graph_rows = m.spec_query_start_loc.size(0) - 1
            if graph_state_updates is None:
                spec_indices = _materialize_graph_request_tensor(
                    self.spec_state_indices_tensor,
                    spec_indices,
                    m.num_spec_decodes,
                    graph_rows,
                    self._SPEC_GRAPH_PAD_SLOT_ID,
                )
            else:
                graph_state_updates.append(
                    (
                        spec_indices,
                        self.spec_state_indices_tensor,
                        m.num_spec_decodes,
                        graph_rows,
                        self._SPEC_GRAPH_PAD_SLOT_ID,
                        None,
                    )
                )
                spec_indices = self.spec_state_indices_tensor[:graph_rows]
        elif (
            self.use_full_cuda_graph
            and m.num_prefills == 0
            and m.num_spec_decodes == 0
            and m.non_spec_query_start_loc.size(0) - 1 <= self.decode_cudagraph_max_bs
        ):
            graph_rows = m.non_spec_query_start_loc.size(0) - 1
            if graph_state_updates is None:
                non_spec_indices = _materialize_graph_request_tensor(
                    self.non_spec_state_indices_tensor,
                    non_spec_indices,
                    m.num_decode_tokens,
                    graph_rows,
                    NULL_BLOCK_ID,
                )
            else:
                graph_state_updates.append(
                    (
                        non_spec_indices,
                        self.non_spec_state_indices_tensor,
                        m.num_decode_tokens,
                        graph_rows,
                        NULL_BLOCK_ID,
                        self.spec_state_indices_tensor if clear_spec else None,
                    )
                )
                non_spec_indices = self.non_spec_state_indices_tensor[:graph_rows]
            conv_cache_indices = non_spec_indices
        elif clear_spec and graph_state_updates is not None and m.num_prefills == 0:
            self.spec_state_indices_tensor[: m.non_spec_query_start_loc.size(0) - 1].fill_(PAD_SLOT_ID)
        # A shallow copy preserves declared fields and dynamically attached
        # Ascend metadata (e.g. pcp_context, gdn_num_reqs) without the vars()
        # walk that dataclasses.replace() needs. Rebind only the group-local
        # state inputs; nested descriptors are replaced below so this group
        # does not mutate the cached template.
        result = copy(m)
        result.spec_state_indices_tensor = spec_indices
        result.non_spec_state_indices_tensor = non_spec_indices
        result.prefill_state_indices = prefill_indices
        result.non_spec_prefill_metadata = m.non_spec_prefill_metadata
        if m.non_spec_prefill_metadata is not None:
            assert conv_cache_indices is not None, "Prefill metadata requires cache indices"
            prefill = m.non_spec_prefill_metadata
            result.non_spec_prefill_metadata = replace(
                prefill,
                causal_conv1d=replace(
                    prefill.causal_conv1d, cache_indices=conv_cache_indices[: m.non_spec_query_start_loc.size(0) - 1]
                ),
            )
        result.spec_decode_metadata = m.spec_decode_metadata
        if m.spec_decode_metadata is not None:
            assert spec_indices is not None, "Speculative metadata requires state indices"
            spec = m.spec_decode_metadata
            result.spec_decode_metadata = replace(
                spec,
                spec_causal_conv1d=replace(
                    spec.spec_causal_conv1d, cache_indices=spec_indices[: m.spec_query_start_loc.size(0) - 1]
                ),
            )
        result.non_spec_decode_metadata = m.non_spec_decode_metadata
        if m.non_spec_decode_metadata is not None:
            assert conv_cache_indices is not None, "Decode metadata requires cache indices"
            decode = m.non_spec_decode_metadata
            result.non_spec_decode_metadata = replace(
                decode,
                causal_conv1d=replace(
                    decode.causal_conv1d, cache_indices=conv_cache_indices[: m.non_spec_query_start_loc.size(0) - 1]
                ),
            )
        return result


class TurboGDNBuilder(GDNReuseMixin, AscendGDNAttentionMetadataBuilder):
    pass


class TurboGDNHostBuilder(GDNReuseMixin, AscendGDNHostMetadataBuilder):
    pass
