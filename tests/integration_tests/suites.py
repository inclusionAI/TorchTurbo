"""Integration test case catalog, suite models, and suite registrations."""

from __future__ import annotations

from dataclasses import dataclass

from tests.integration_tests.metrics_comparer import Metrics, MetricTolerance


@dataclass(frozen=True)
class TestCase:
    """Path, runtime metadata, and evaluation criteria for a single integration test case."""

    path: str
    framework: str
    mode: str = "train"
    test_type: str = "regular"
    platform: str = "npu"
    compare: bool = True
    metrics: Metrics | None = None


@dataclass(frozen=True)
class TestSuite:
    """Named collection of integration test cases."""

    name: str
    cases: list[TestCase]

    def select_cases(
        self, platform: str | None, path: str | None = None
    ) -> list[TestCase]:
        """Select cases from this suite matching ``platform`` and optional ``path``."""
        selected: list[TestCase] = []
        for case in self.cases:
            if path is not None and case.path != path:
                continue
            if platform is not None and case.platform != platform:
                print(
                    f"Skip {case.path}: case platform is {case.platform}, "
                    f"target platform is {platform}",
                    flush=True,
                )
                continue
            selected.append(case)
        return selected


_SUITE_REGISTRY: dict[str, TestSuite] = {}


def register_suite(suite: TestSuite) -> TestSuite:
    """Register ``suite`` by its ``name``."""
    _SUITE_REGISTRY[suite.name] = suite
    return suite


def list_suite_names() -> list[str]:
    """Return sorted names of all registered test suites."""
    return sorted(_SUITE_REGISTRY)


def get_test_suite(name: str) -> TestSuite:
    """Return the registered ``TestSuite`` named ``name``."""
    return _SUITE_REGISTRY[name]


class TestCaseCatalog:
    """Catalog of integration test cases."""

    BAILING_V3_SFT_16NPU = TestCase(
        path="bailing_v3/sft_16npu",
        framework="swift",
        mode="train",
        test_type="frozen-start",
        platform="npu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
            grad_norm=MetricTolerance(atol=1.0e-5, rtol=1.6e-2),
        ),
    )

    QWEN3_5_MOE_SFT_2NPU = TestCase(
        path="qwen3_5_moe/sft_2npu",
        framework="llamafactory",
        mode="train",
        test_type="regular",
        platform="npu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
            grad_norm=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
        ),
    )

    QWEN3_5_MOE_SFT_2CPU = TestCase(
        path="qwen3_5_moe/sft_2cpu",
        framework="swift",
        mode="train",
        test_type="regular",
        platform="cpu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=0.0, rtol=0.0),
            grad_norm=MetricTolerance(atol=0.0, rtol=0.0),
        ),
    )


DEFAULT_SUITE: list[TestCase] = [
    TestCaseCatalog.BAILING_V3_SFT_16NPU,
    TestCaseCatalog.QWEN3_5_MOE_SFT_2NPU,
    TestCaseCatalog.QWEN3_5_MOE_SFT_2CPU,
]

register_suite(
    TestSuite(
        name="default_suite",
        cases=DEFAULT_SUITE,
    )
)
