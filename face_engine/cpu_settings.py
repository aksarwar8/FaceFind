"""Process-level AdaFace CPU configuration. Defaults retain the portable ORT behavior."""
from dataclasses import dataclass
import os


BATCH_SIZES = (1, 2, 4, 8, 16, 32)


def check_batch_size(value):
    if type(value) is not int or not 1 <= value <= BATCH_SIZES[-1]:
        raise ValueError("AdaFace batch size must be an integer from 1 to 32")
    return value


@dataclass(frozen=True)
class AdaFaceCPUSettings:
    max_batch_size: int = 1
    intra_threads: int = 0
    inter_threads: int = 0
    mode: str = "sequential"
    graph: str = "all"

    def __post_init__(self):
        check_batch_size(self.max_batch_size)
        for number in (self.intra_threads, self.inter_threads):
            if type(number) is not int or not 0 <= number <= (os.cpu_count() or 1):
                raise ValueError("ORT thread count must be between 0 and the logical CPU count")
        if self.mode not in ("sequential", "parallel"):
            raise ValueError("AdaFace ORT execution must be sequential or parallel")
        if self.graph not in ("disabled", "basic", "extended", "all"):
            raise ValueError("AdaFace ORT graph optimization must be disabled, basic, extended or all")
        if self.mode == "sequential" and self.inter_threads > 1:
            raise ValueError("Inter-op threads above 1 require parallel ORT execution")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        return cls(
            max_batch_size=int(env.get("FACEFIND_ADAFACE_MAX_BATCH", "1")),
            intra_threads=int(env.get("FACEFIND_ADAFACE_ORT_INTRA", "0")),
            inter_threads=int(env.get("FACEFIND_ADAFACE_ORT_INTER", "0")),
            mode=env.get("FACEFIND_ADAFACE_ORT_MODE", "sequential"),
            graph=env.get("FACEFIND_ADAFACE_ORT_GRAPH", "all"),
        )

    def session_options(self, ort):
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.intra_threads
        options.inter_op_num_threads = self.inter_threads
        options.execution_mode = {
            "sequential": ort.ExecutionMode.ORT_SEQUENTIAL,
            "parallel": ort.ExecutionMode.ORT_PARALLEL,
        }[self.mode]
        options.graph_optimization_level = {
            "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }[self.graph]
        return options
