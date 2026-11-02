"""Quality gate: решает, можно ли выпускать новую версию модели в эксплуатацию."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from hotel_cancellation.config import QualityGateConfig


@dataclass
class GateCheck:
    name: str
    value: float
    threshold: float
    passed: bool
    description: str


@dataclass
class GateResult:
    checks: list[GateCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failed_checks(self) -> list[GateCheck]:
        return [check for check in self.checks if not check.passed]

    def to_dict(self) -> dict[str, object]:
        return {"passed": self.passed, "checks": [asdict(check) for check in self.checks]}


def evaluate_gate(
    challenger: dict[str, float],
    gate: QualityGateConfig,
    champion: dict[str, float] | None = None,
) -> GateResult:
    """Абсолютные проверки + сравнение с текущей production-моделью (если она есть).

    ``challenger`` и ``champion`` должны быть посчитаны на одной и той же тестовой выборке.
    """
    result = GateResult()
    add = result.checks.append

    add(
        GateCheck(
            "min_test_rows",
            challenger["n_rows"],
            gate.min_test_rows,
            challenger["n_rows"] >= gate.min_test_rows,
            "Достаточный объём тестовой выборки",
        )
    )
    add(
        GateCheck(
            "min_roc_auc",
            challenger["roc_auc"],
            gate.min_roc_auc,
            challenger["roc_auc"] >= gate.min_roc_auc,
            "Качество ранжирования не ниже минимума",
        )
    )
    add(
        GateCheck(
            "max_roc_auc",
            challenger["roc_auc"],
            gate.max_roc_auc,
            challenger["roc_auc"] <= gate.max_roc_auc,
            "Нет признаков утечки таргета (слишком высокий ROC-AUC)",
        )
    )
    add(
        GateCheck(
            "max_brier",
            challenger["brier"],
            gate.max_brier,
            challenger["brier"] <= gate.max_brier,
            "Вероятности достаточно откалиброваны",
        )
    )

    if champion is not None:
        auc_floor = champion["roc_auc"] - gate.max_roc_auc_drop
        add(
            GateCheck(
                "no_roc_auc_degradation",
                challenger["roc_auc"],
                auc_floor,
                challenger["roc_auc"] >= auc_floor,
                "ROC-AUC не хуже текущей production-модели",
            )
        )
        brier_ceiling = champion["brier"] + gate.max_brier_increase
        add(
            GateCheck(
                "no_brier_degradation",
                challenger["brier"],
                brier_ceiling,
                challenger["brier"] <= brier_ceiling,
                "Калибровка не хуже текущей production-модели",
            )
        )
    return result
