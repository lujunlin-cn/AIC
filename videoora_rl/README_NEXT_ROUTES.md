# Candidate policy follow-up routes

These modules implement the four routes that can run after T2 without changing
the frozen 9B base:

- `candidate_contract_v2.py`: multi-scale boundary, joint shrink/expand and
  center-scale candidates with parser-equivalent clipping.
- `confidence_gated_rerank.py`: deterministic margin/top-gap/normalized-margin
  gates with a global direction guard. Selection uses policy scores only.
- `reward_alignment.py`: complete manual candidate F1/IoU, PHD2 observed
  positive coverage, and TVSum continuous pairwise vote margins. Unknown
  frames are never converted into hard negatives.
- `build_multiscale_cache.py`: expands a T0 cache and recomputes public reward
  diagnostics without model inference.
- `temporal_postprocess.py`: shot-boundary snapping, motion-peak snapping,
  minimum-duration repair and EMA boundary smoothing. It has zero trainable
  parameters.

`candidate_rerank_eval.py` now retains raw scored rows so the confidence gate
can be audited without rerunning the model.  Public development labels are
used only for post-selection analysis; the 426-video official test set and
official score are intentionally absent from every route.
