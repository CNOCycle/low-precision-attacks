"""Approaches: how the attack sees a model that runs in low precision.

Built-in approaches (the names of the paper):

- ``native``: the attack sees the model at the chosen precision.
- ``verify``: as ``native``, but AutoAttack's success bookkeeping (which images are broken) uses true FP32.
- ``st``: ``verify``, and every logit value the attack sees is the true-FP32 value, while the gradient stays in low
  precision (ST, see ``lowprec.st``).
- ``st<K>`` (K from 1 to 100): ST in the last K updates of every APGD run (ST-K); ``st100`` is ``st``.
- ``st-first<K>``: ST in the first K updates of every APGD run (ST-FK, a placement control).
- the suffix ``-dw`` on any of them: depthwise convolutions in FP32 (DW, see ``lowprec.depthwise``).

Other methods add themselves with ``register_approach``: a regular expression for their names and a function that
turns a match into an ``Approach`` (usually a subclass that overrides ``wrap`` and ``attach``).
"""

import dataclasses
import re

from .depthwise import depthwise_in_fp32
from .st import StraightThroughModel, reset_calls_per_run


@dataclasses.dataclass(frozen=True)
class Approach:
    """A parsed approach.

    ``verify``: the success bookkeeping uses true FP32. ``straight_through``: the attack sees true-FP32 values;
    ``last`` / ``first``: only in the last / first K updates of each APGD run (None: every call). ``depthwise``:
    depthwise convolutions run in FP32.
    """

    name: str
    verify: bool = False
    straight_through: bool = False
    last: int = None
    first: int = None
    depthwise: bool = False

    def prepare(self, model):
        """Change the FP32 model in place before it is wrapped (DW); returns the number of changed layers."""
        return depthwise_in_fp32(model) if self.depthwise else 0

    def wrap(self, low, model):
        """The model the attack sees, from ``low`` (the model at the attack's precision) and ``model`` (FP32)."""
        return StraightThroughModel(low, model) if self.straight_through else low

    def attach(self, adversary, attack_model):
        """Hook into the APGD attacks of an AutoAttack instance before it runs."""
        if self.straight_through:
            for attack in (adversary.apgd, adversary.apgd_targeted):
                reset_calls_per_run(attack, attack_model, last=self.last, first=self.first)


_REGISTRY = []
_HELP = []


def register_approach(pattern, builder, help_text=None):
    """Accept the names that fully match ``pattern``; ``builder(name, match)`` returns their ``Approach``.

    Later registrations take precedence, so a method can refine a built-in name.
    """
    _REGISTRY.insert(0, (re.compile(pattern), builder))
    _HELP.append(help_text or pattern)


def parse_approach(name):
    """The ``Approach`` of ``name``; raises ValueError for a name no registered pattern accepts."""
    for pattern, builder in _REGISTRY:
        match = pattern.fullmatch(name)
        if match:
            approach = builder(name, match)
            if approach is not None:
                return approach
    raise ValueError('unknown approach {!r} (accepted: {})'.format(name, '; '.join(_HELP)))


def _builtin(name, match):
    base, k, first = match.group('base'), match.group('k'), match.group('first')
    if (k and int(k) > 100) or (first and int(first) > 100):
        return None
    last = int(k) if k else None
    return Approach(name=name, verify=base != 'native', straight_through=base.startswith('st'),
                    last=None if last is None or last >= 100 else last, first=int(first) if first else None,
                    depthwise=bool(match.group('dw')))


register_approach(r'(?P<base>native|verify|st-first(?P<first>[1-9][0-9]{0,2})|st(?P<k>[1-9][0-9]{0,2})?)(?P<dw>-dw)?',
                  _builtin, 'native, verify, st, st<K> or st-first<K> with K from 1 to 100, each with an optional -dw')
