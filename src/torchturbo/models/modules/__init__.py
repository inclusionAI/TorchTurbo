"""Reusable model building blocks."""

from .lm_head import DetachedHeadMixin, LMHead, project_draft_logits

# TODO: This package currently exposes only the shared modules that are used by
# active model paths, such as MoE and Ulysses utilities. As more model families
# are added, the common layer wrappers should be organized behind consistent
# factories or registries instead of being patched independently in each model.

__all__ = ["DetachedHeadMixin", "LMHead", "project_draft_logits"]
