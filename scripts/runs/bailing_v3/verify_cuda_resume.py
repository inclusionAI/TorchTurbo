"""Verify native AdamW checkpoint recovery in a fresh Swift process."""

from collections import Counter
from typing import Any

import torch
from swift.callbacks import TrainerCallback, callbacks_map


class StopAfterNativeCheckpoint(TrainerCallback):
    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if state.global_step == 100 and control.should_save:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if state.global_step == 100:
            torch.cuda.synchronize()
            print(
                f"CHECKPOINT_MEMORY_PEAK rank={args.process_index} step=100 "
                f"allocated_bytes={torch.cuda.max_memory_allocated()} "
                f"reserved_bytes={torch.cuda.max_memory_reserved()}",
                flush=True,
            )
            control.should_training_stop = True
        return control


class VerifyResumedState(TrainerCallback):
    def on_train_begin(
        self, args: Any, state: Any, control: Any, optimizer: Any, lr_scheduler: Any, **kwargs: Any,
    ) -> Any:
        if state.global_step != 100 or lr_scheduler.last_epoch != 100:
            raise RuntimeError("The trainer and scheduler must resume at step 100.")
        moments = Counter()
        for value in optimizer.state.values():
            if {"exp_avg", "exp_avg_sq"} <= value.keys():
                moments[str(value["exp_avg"].dtype)] += value["exp_avg"].numel()
                moments[str(value["exp_avg_sq"].dtype)] += value["exp_avg_sq"].numel()
        if not moments:
            raise RuntimeError("The resumed optimizer did not restore AdamW moments.")
        print(f"RESUME_STATE_OK step={state.global_step} moments={dict(moments)}", flush=True)
        return control


callbacks_map["stop_after_native_checkpoint"] = StopAfterNativeCheckpoint
callbacks_map["verify_resumed_state"] = VerifyResumedState
