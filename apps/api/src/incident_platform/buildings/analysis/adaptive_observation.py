"""Decision-risk observation selection with a joint correlated likelihood."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from incident_platform.buildings.analysis.thermal_observation import (
    Cause,
    Hypothesis,
    OperatingChange,
    Room,
    trajectory,
)

FloatArray = NDArray[np.float64]

@dataclass(frozen=True)
class Settings:
    horizon: int = 1800
    step: int = 60
    point_budget: int = 12
    read_cost: float = 0.003
    wait_cost: float = 0.00001
    reject_cost: float = 0.16
    wrong_cost: float = 1.0
    source_weight: float = 0.25
    quadrature_samples: int = 8
    max_sample_age_seconds: int = 60
    # Candidate review policy, not a calibrated sensor or safety threshold.
    sensor_review_seconds: int = 120
    planning_seed: int = 19731
    temperature_shared_sigma: float = 0.14
    temperature_sensor_sigma: float = 0.08
    flow_sigma: float = 0.008

@dataclass(frozen=True)
class Action:
    second: int
    channels: tuple[int, ...]

@dataclass(frozen=True)
class Sample:
    second: int
    channel: int
    value: float


def make_bank(room: Room, commands: tuple[OperatingChange, ...], settings: Settings,
              available_channels: tuple[int, ...], through: int) -> tuple[tuple[Hypothesis, ...], FloatArray, FloatArray]:
    hypotheses, priors = [], []
    times = tuple(range(0, through + settings.step + 1, settings.step))
    onsets = tuple(range(0, through + 1, settings.step))
    severities = {Cause.COOLING: (0.25,0.5,0.75), Cause.FLOW:(0.0,0.35,0.6,0.8),
                  Cause.BIAS_A:(-4.0,-2.0,-0.5,0.5,2.0,4.0), Cause.BIAS_B:(-4.0,-2.0,-0.5,0.5,2.0,4.0),
                  Cause.LOAD:(750.0,1500.0,3000.0)}
    if 1 not in available_channels:
        del severities[Cause.BIAS_B]
    rooms = [Room(room.capacity*c, room.conductance, room.heat*q, room.flow, room.supply, room.outside, room.initial)
             for c in (0.85, 1.0, 1.15) for q in (1.0,)]
    for candidate_room in rooms:
        hypotheses.append(Hypothesis(Cause.HEALTHY,0,1,candidate_room)); priors.append(0.50/len(rooms))
        for cause, values in severities.items():
            for onset in onsets:
                for severity in values:
                    hypotheses.append(Hypothesis(cause,onset,severity,candidate_room))
                    priors.append(0.45/(len(rooms)*len(severities)*len(onsets)*len(values)))
    hypotheses.append(Hypothesis(Cause.OUTSIDE,0,1,rooms[1])); priors.append(0.05)
    return tuple(hypotheses), np.asarray(priors), predict_trajectories(tuple(hypotheses), commands, times)


def predict_trajectories(hypotheses: tuple[Hypothesis, ...], commands: tuple[OperatingChange, ...],
                         times: tuple[int, ...]) -> FloatArray:
    capacity = np.asarray([h.room.capacity for h in hypotheses])
    conductance = np.asarray([h.room.conductance for h in hypotheses])
    heat = np.asarray([h.room.heat for h in hypotheses])
    rated = np.asarray([h.room.flow for h in hypotheses])
    supply = np.asarray([h.room.supply for h in hypotheses])
    outside = np.asarray([h.room.outside for h in hypotheses])
    temperature = np.asarray([h.room.initial for h in hypotheses])
    onset = np.asarray([h.onset for h in hypotheses])
    severity = np.asarray([h.severity for h in hypotheses])
    causes = np.asarray([str(h.cause) for h in hypotheses])
    changes = {c.second: c for c in commands}
    opening, fraction, previous = 1.0, 1.0, 0
    rows = []
    for second in times:
        command = changes.get(previous)
        if command is not None:
            opening, fraction = command.opening, command.heat_fraction
            if command.outdoor_temperature is not None:
                outside = np.full(len(hypotheses), command.outdoor_temperature)
        active = previous >= onset
        flow = rated * opening * np.where(active & (causes == Cause.FLOW), severity, 1)
        delivered = np.where(active & (causes == Cause.COOLING), outside + (supply-outside)*severity, supply)
        gains = heat*fraction + np.where(active & (causes == Cause.LOAD), severity, 0)
        total = conductance + 1005.0*flow
        equilibrium = (conductance*outside + gains + 1005.0*flow*delivered)/total
        temperature = equilibrium + (temperature-equilibrium)*np.exp(-(second-previous)*total/capacity)
        command = changes.get(second)
        if command is not None:
            opening, fraction = command.opening, command.heat_fraction
            if command.outdoor_temperature is not None:
                outside = np.full(len(hypotheses), command.outdoor_temperature)
        active = second >= onset
        flow = rated*opening*np.where(active & (causes == Cause.FLOW), severity, 1)
        rows.append(np.stack((temperature+np.where(active & (causes == Cause.BIAS_A),severity,0),
                              temperature+np.where(active & (causes == Cause.BIAS_B),severity,0),flow),axis=1))
        previous = second
    return np.stack(rows, axis=1)


class Search:
    def __init__(self, room: Room, settings: Settings,
                 available_channels: tuple[int, ...] = (0, 1, 2)) -> None:
        self.room, self.settings = room, settings
        self.available_channels = frozenset(available_channels)
        self.commands: dict[int, OperatingChange] = {}
        self.model_history: dict[int, tuple[float, float, float]] = {}
        self.current_second = -1
        self.samples: list[Sample] = []
        self.used: set[tuple[int, int]] = set()
        self.now = 0
        self.log: list[dict[str, object]] = []
        self.hypotheses, self.prior, self.predictions = make_bank(room, (), settings, available_channels, 0)
        self.posterior = self.prior.copy()

    def publish_context(self, second: int, command: OperatingChange,
                        model_now: tuple[float, float, float],
                        model_next: tuple[float, float, float]) -> None:
        if second < self.current_second or second % self.settings.step or command.second > second:
            raise ValueError("Publish only current or earlier operating context at a valid cadence.")
        if second != (0 if self.current_second < 0 else self.current_second + self.settings.step):
            raise ValueError("Missing operating context is not a normal observation.")
        self.commands[command.second] = command
        self.model_history[second] = model_now
        self.current_second = second
        commands = tuple(self.commands[t] for t in sorted(self.commands))
        self.hypotheses, self.prior, self.predictions = make_bank(
            self.room, commands, self.settings, tuple(sorted(self.available_channels)), second,
        )
        times = tuple(range(0, second+self.settings.step+1, self.settings.step))
        model = np.asarray([self.model_history[t] if t <= second else model_next for t in times])
        rooms = tuple(dict.fromkeys(h.room for h in self.hypotheses))
        healthy = {room: trajectory(Hypothesis(Cause.HEALTHY, 0, 1, room), commands, times) for room in rooms}
        for room in rooms:
            indices = [i for i, h in enumerate(self.hypotheses) if h.room == room]
            self.predictions[indices] += model - healthy[room]
        self._update_posterior()

    def _update_posterior(self) -> None:
        if not self.samples:
            self.posterior = self.prior.copy()
            return
        logp = np.log(self.prior) + self.likelihood(
            [(s.second, s.channel) for s in self.samples[-self.settings.point_budget:]],
            np.asarray([s.value for s in self.samples[-self.settings.point_budget:]]),
        )
        self.posterior = np.exp(logp - np.logaddexp.reduce(logp))

    def covariance(self, keys: list[tuple[int,int]], *, outside: bool = False) -> FloatArray:
        s = self.settings
        result = np.zeros((len(keys),len(keys)))
        for i,(ti,ci) in enumerate(keys):
            for j,(tj,cj) in enumerate(keys):
                if ci < 2 and cj < 2:
                    # Shared room/process uncertainty, plus persistent sensor offset.
                    result[i,j] = s.temperature_shared_sigma**2*np.exp(-abs(ti-tj)/600)
                    if ci == cj:
                        result[i,j] += s.temperature_sensor_sigma**2*0.4
                    if i == j:
                        result[i,j] += s.temperature_sensor_sigma**2*0.6
                elif ci == cj:
                    result[i,j] = s.flow_sigma**2*(0.2*np.exp(-abs(ti-tj)/600)+0.8*(i==j))
        if outside:
            for i,(_,channel) in enumerate(keys):
                result[i,i] += 100.0 if channel < 2 else 0.25
        return result

    def means(self, keys: list[tuple[int,int]]) -> FloatArray:
        return np.stack([self.predictions[:,t//self.settings.step,c] for t,c in keys],axis=1)

    def likelihood(self, keys: list[tuple[int,int]], values: FloatArray) -> FloatArray:
        means = self.means(keys)
        result = np.empty(len(self.hypotheses))
        for selection, outside in ((slice(None,-1),False),(slice(-1,None),True)):
            covariance = self.covariance(keys,outside=outside)
            factor = np.linalg.cholesky(covariance)
            residual = np.linalg.solve(factor,(values-means[selection]).T).T
            result[selection] = -0.5*np.sum(residual**2,axis=1)-np.log(np.diag(factor)).sum()-len(keys)*np.log(2*np.pi)/2
        return result

    def update(self, action: Action, values: tuple[float | None, ...]) -> None:
        if action.second < self.now or action.second > self.current_second or action.second % self.settings.step:
            raise ValueError("Observation time is outside the remaining window.")
        if len(values)!=len(action.channels):
            raise ValueError("Return one value or explicit missing value per selected channel.")
        for channel,value in zip(action.channels,values,strict=True):
            key=(action.second,channel)
            if key in self.used:
                raise ValueError("The same stored sample cannot count twice.")
            self.used.add(key)
            if value is not None:
                if not np.isfinite(value):
                    raise ValueError("Use an explicit missing observation, not a nonfinite number.")
                self.samples.append(Sample(action.second,channel,value))
        self.now=action.second
        self._update_posterior()

    def observe_available(self, second: int, read: Callable[[tuple[int, ...]], tuple[float, ...]]) -> Action | None:
        """Honor continuation after updating belief; never alert from a provisional stop.

        At most one reading per available channel can be consumed at this tick.
        A cheaper future observation remains pending until it is actually delivered.
        """
        for _ in range(len(self.available_channels)):
            action = self.choose()
            if action is None or action.second != second:
                return action
            self.update(action, read(action.channels))
        return self.choose()

    def current_pair_state(self, second: int) -> str | None:
        """Use only an actually selected contemporaneous pair and the existing noise model."""
        pair = [sample for sample in self.samples if sample.second == second and sample.channel in (0, 1)]
        if {sample.channel for sample in pair} != {0, 1}:
            return None
        pair.sort(key=lambda sample: sample.channel)
        # Marginalize the common room temperature. A room-wide thermal change
        # cancels in this contrast; the persistent sensor term does not.
        contrast = np.asarray((1.0, -1.0))
        variance = float(contrast @ self.covariance([(second, 0), (second, 1)]) @ contrast)
        bias_rows = [(h, weight) for h, weight in zip(self.hypotheses, self.prior, strict=True)
                     if h.cause in (Cause.BIAS_A, Cause.BIAS_B)]
        prior_bias = sum(weight for _, weight in bias_rows)
        if not prior_bias:
            return None
        bias_variance = sum(weight * h.severity ** 2 for h, weight in bias_rows) / prior_bias
        difference = pair[0].value - pair[1].value
        # Unknown bias magnitude is continuous, rather than snapping the contrast
        # to a calibration-grid severity. Its scale comes from the fixed bank.
        log_normal = np.log1p(-prior_bias) - 0.5 * (np.log(variance) + difference ** 2 / variance)
        log_bias = np.log(prior_bias) - 0.5 * (np.log(variance + bias_variance) + difference ** 2 / (variance + bias_variance))
        probability = float(np.exp(log_bias - np.logaddexp(log_bias, log_normal)))
        limit = 1 - self.settings.reject_cost / self.settings.wrong_cost
        return "disagreement" if probability > limit else "agreement" if 1 - probability > limit else None

    def read_pair_for_review(self, second: int, read: Callable[[tuple[int, ...]], tuple[float, ...]]) -> None:
        """A watched sensor comparison can spend the same rolling observation budget."""
        if not {0, 1} <= self.available_channels:
            return
        channels = tuple(channel for channel in (0, 1) if (second, channel) not in self.used)
        used = sum(t >= second - self.settings.max_sample_age_seconds for t, _ in self.used)
        if channels and used + len(channels) <= self.settings.point_budget:
            self.update(Action(second, channels), read(channels))

    def probabilities(self, weights: FloatArray) -> dict[str,float]:
        return {str(c):float(sum(w for h,w in zip(self.hypotheses,weights,strict=True) if h.cause==c)) for c in Cause}

    def risk(self, weights: FloatArray) -> float:
        p=self.probabilities(weights)
        normal=p[Cause.HEALTHY]; outside=p[Cause.OUTSIDE]; fault=1-normal-outside
        incident_risk=min(self.settings.reject_cost,1-normal,1-fault)
        source_risk=min(self.settings.reject_cost,1-max(p.values()))
        return incident_risk+self.settings.source_weight*source_risk

    def decision(self) -> dict[str,object]:
        p=self.probabilities(self.posterior)
        fault=1-p[Cause.HEALTHY]-p[Cause.OUTSIDE]
        limit=1-self.settings.reject_cost/self.settings.wrong_cost
        if not self.samples:
            incident="missing_evidence"
        elif self.current_second - self.now > self.settings.max_sample_age_seconds:
            incident="stale_evidence"
        elif p[Cause.OUTSIDE]>limit:
            incident="outside_model"
        elif fault>limit:
            incident="incident"
        elif p[Cause.HEALTHY]>limit:
            incident="normal_for_observed_context"
        else:
            incident="not_identified"
        best=max(p,key=lambda name:p[name])
        source=best if incident == "incident" and p[best]>limit and best not in (Cause.HEALTHY,Cause.OUTSIDE) else None
        return {"incident":incident,"source_class":source,"probabilities":p,"decision_second":self.now,
                "source_limit":"Cooling capacity loss does not identify a coil or refrigerant cause; reduced air delivery does not distinguish fan loss from an unreported common restriction."}

    def expected_risk(self, action: Action) -> float:
        retained = self.samples[-self.settings.point_budget:]
        keys=[(s.second,s.channel) for s in retained]
        extra=[(action.second,c) for c in action.channels]
        old=np.asarray([s.value for s in retained])
        rng=np.random.default_rng(self.settings.planning_seed+action.second+sum(action.channels))
        chosen=rng.choice(len(self.hypotheses),size=self.settings.quadrature_samples,p=self.posterior)
        means=self.means(keys+extra)
        expected=0.0
        # Prospective outcomes come only from the model, never unread trace values.
        for index in chosen:
            cov=self.covariance(keys+extra,outside=index==len(self.hypotheses)-1)
            if keys:
                cross=cov[len(keys):,:len(keys)]
                gain=np.linalg.solve(cov[:len(keys),:len(keys)],cross.T).T
                mean=means[index,len(keys):]+gain@(old-means[index,:len(keys)])
                conditional=cov[len(keys):,len(keys):]-gain@cross.T
            else:
                mean=means[index]; conditional=cov
            y=rng.multivariate_normal(mean,conditional)
            logp=np.log(self.prior)+self.likelihood(keys+extra,np.concatenate((old,y)))
            expected+=self.risk(np.exp(logp-np.logaddexp.reduce(logp)))
        return expected/len(chosen)

    def choose(self) -> Action | None:
        # Budget limits each rolling observation window, not the lifetime of
        # monitoring; late incidents must still have observation opportunities.
        window_start = self.current_second-self.settings.max_sample_age_seconds
        remaining = self.settings.point_budget - sum(t >= window_start for t,_ in self.used)
        if remaining <= 0 or self.current_second < 0:
            return None
        candidates = [Action(t, channels)
                      for t in (self.current_second, self.current_second+self.settings.step)
                      for channels in ((0,), (1,), (2,), (0, 1), (0, 1, 2))
                      if len(channels) <= remaining and set(channels) <= self.available_channels
                      and all((t, channel) not in self.used for channel in channels)]
        if not candidates:
            return None
        scores = [(self.settings.read_cost*len(a.channels)
                   + self.settings.wait_cost*(a.second-self.current_second)
                   + self.expected_risk(a), a) for a in candidates]
        value, action = min(scores, key=lambda pair: pair[0])
        stop = self.risk(self.posterior)
        stale = self.current_second-self.now > self.settings.max_sample_age_seconds
        self.log.append({"at_second": self.current_second, "stop_risk": stop,
                         "chosen": {"second":action.second,"channels":list(action.channels)}, "expected_total_risk": value,
                         "approximation": "One-step decision-risk rollout using only published context; unknown future commands are held with model uncertainty."})
        return action if value < stop or not self.samples or stale else None
