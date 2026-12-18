"""Small interpretable baseline forecasters."""
from dataclasses import dataclass
from statistics import fmean
from .simulation import checked_int


def naive(history: tuple[int, ...], horizon: int) -> tuple[float, ...]:
    return (float(history[-1]),) * horizon


@dataclass(frozen=True)
class MovingAverage:
    window: int = 7

    def __post_init__(self):
        checked_int(self.window, "window", 1)

    def __call__(self, history: tuple[int, ...], horizon: int) -> tuple[float, ...]:
        return (fmean(history[-self.window:]),) * horizon


@dataclass(frozen=True)
class SeasonalNaive:
    period: int = 7

    def __post_init__(self):
        checked_int(self.period, "period", 1)

    def __call__(self, history: tuple[int, ...], horizon: int) -> tuple[float, ...]:
        cycle = history[-self.period:] if len(history) >= self.period else history[-1:]
        return tuple(float(cycle[i % len(cycle)]) for i in range(horizon))


def registry():
    return {"naive": naive, "moving_average": MovingAverage(), "seasonal_naive": SeasonalNaive(),
            "sklearn_ridge": SklearnRidge()}


@dataclass(frozen=True)
class SklearnRidge:
    """Optional lagged Ridge model, refit on each observed prefix only."""
    lag: int = 7

    def __post_init__(self):
        checked_int(self.lag, "lag", 1)

    @staticmethod
    def _ridge_class():
        try:
            from sklearn.linear_model import Ridge
        except ImportError as error:
            raise ValueError("sklearn_ridge requires pip install 'forecast-decision-lab[ml]'") from error
        return Ridge

    def __call__(self, history: tuple[int, ...], horizon: int) -> tuple[float, ...]:
        ridge = self._ridge_class()
        if len(history) < 2*self.lag + 1 or min(history) == max(history):
            return naive(history, horizon)
        features = [history[t-self.lag:t] for t in range(self.lag, len(history))]
        model = ridge(alpha=1.0, solver="svd").fit(features, history[self.lag:])
        window = list(history[-self.lag:])
        result = []
        for _ in range(horizon):
            prediction = max(0.0, float(model.predict([window])[0]))
            result.append(prediction)
            window = window[1:] + [prediction]
        return tuple(result)
