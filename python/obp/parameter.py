"""Parameter -- a mutable scalar or ND-tensor leaf usable in Expression arithmetic.

Unlike Expression's other terms (numeric coefficients captured at
construction time), a Parameter's contribution is resolved lazily -- each
time the Expression is assembled into matrices (i.e. at solve() time). This
lets you build a Problem once, mutate Parameter.value, and re-solve without
reconstructing variables, constraints, or the objective.

Parameter values may be:
- **Scalar** (float, int): the classical use case, contributes one scalar
  term per expression.
- **ND-tensor** (numpy array): the parameter contributes ``sum(coeff * value)``
  per expression, enabling *single-problem sensitivity sweeps* -- solve once
  with value ``a`` and again with value ``b`` without rebuilding.

Usage (scalar)::

    budget = Parameter(10.0)
    pb.add_constraint(x[0] + x[1] <= budget)
    solve(pb)
    budget.value = 20.0
    solve(pb)  # re-assembles with the new bound, no rebuild needed

Usage (ND-tensor / batch)::

    demand = ParameterVector(10.0, shape=(5,), name="demand")
    pb.add_constraint(x[0] <= demand[0])
    pb.add_constraint(x[1] <= demand[1])
    solve(pb)  # uses demand.value = [10, 10, ...]
    demand.value = [5, 8, 3, 12, 7]
    solve(pb)  # re-assembles with new values, no rebuild needed
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .expression import _BoundExpression


class Parameter:
    """A named, mutable parameter usable as an additive term or a bound/RHS.

    The underlying ``.value`` may be a scalar (float/int) or an ND numpy
    array.  When used in expressions the parameter's contribution is
    ``coeff * value`` -- for ND values this becomes a vector that is summed
    (reduced) when forming constraint bounds so that every constraint
    remains scalar-valued.

    Combining a Parameter with a Variable or Expression produces an
    Expression that keeps a live reference to the Parameter (via
    ``_param_linear``) instead of baking in its current value -- later
    changes to ``.value`` are picked up on the next solve.

    Parameters:
        value: Initial numeric value.  A scalar (int/float) or a numpy array.
        name: Optional identifier for debugging / logging.
    """

    __slots__ = ("_value", "name")

    def __init__(self, value: float | int | np.ndarray = 0.0, name: str = "") -> None:
        self._value = np.atleast_1d(np.asarray(value, dtype=np.float64))
        self.name = name

    @property
    def value(self) -> np.ndarray:
        """Current numeric value (always an ndarray).

        Setting accepts scalar, list, or ndarray -- the value is stored as
        an ndarray internally.
        """
        return self._value

    @value.setter
    def value(self, v: float | int | np.ndarray) -> None:
        self._value = np.atleast_1d(np.asarray(v, dtype=np.float64))

    @property
    def ndim(self) -> int:
        """Number of dimensions of the current value."""
        return self._value.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the current value."""
        return self._value.shape

    @property
    def size(self) -> int:
        """Total number of elements in the value."""
        return self._value.size

    def _resolve(self, coeff: float) -> float:
        """Resolve parameter contribution for a single expression coefficient.

        For scalar values returns ``coeff * value``.
        For ND values returns ``coeff * sum(value)`` (sum-reduction).
        """
        if self._value.ndim == 0:
            return float(coeff) * float(self._value.item())
        return float(coeff) * float(np.sum(self._value))

    def __add__(self, other: object) -> "Expression":
        from .expression import Expression

        return Expression._from_raw({}, [], 0.0, {self: 1.0}) + other

    def __radd__(self, other: object) -> "Expression":
        return self.__add__(other)

    def __sub__(self, other: object) -> "Expression":
        from .expression import Expression

        return Expression._from_raw({}, [], 0.0, {self: 1.0}) - other

    def __rsub__(self, other: object) -> "Expression":
        from .expression import Expression

        return Expression.constant(0.0) + other - Expression._from_raw(
            {}, [], 0.0, {self: 1.0}
        )

    def __mul__(self, other: object) -> "Expression":
        if isinstance(other, (int, float)):
            from .expression import Expression

            return Expression._from_raw({}, [], 0.0, {self: float(other)})
        return NotImplemented

    def __rmul__(self, other: object) -> "Expression":
        return self.__mul__(other)

    def __neg__(self) -> "Expression":
        from .expression import Expression

        return Expression._from_raw({}, [], 0.0, {self: -1.0})

    def __le__(self, other: object) -> _BoundExpression:
        from .expression import Expression

        return Expression._from_raw({}, [], 0.0, {self: 1.0}) <= other

    def __ge__(self, other: object) -> _BoundExpression:
        from .expression import Expression

        return Expression._from_raw({}, [], 0.0, {self: 1.0}) >= other

    def __eq__(self, other: object) -> _BoundExpression:
        from .expression import Expression

        return Expression._from_raw({}, [], 0.0, {self: 1.0}) == other

    def __repr__(self) -> str:
        if self._value.ndim == 0:
            return f"Parameter({self.name or '?'}={self._value.item():.6g})"
        return f"Parameter({self.name or '?'}, shape={self.shape})"

    def __hash__(self) -> int:
        return id(self)

    def __getitem__(self, key: int | slice) -> float:
        """Index into the value array for documentation/testing.

        Returns a Python float for the indexed element.  The Parameter
        itself is not sliced -- use ``ParameterVector`` for creating
        independent parameters indexed by position.
        """
        return float(self._value[key])

    def item(self) -> float:
        """Extract the scalar value (error if ND with size > 1)."""
        if self._value.size != 1:
            raise ValueError(
                f"Cannot call .item() on Parameter '{self.name}' with "
                f"size={self._value.size}. Use .value to inspect the full array."
            )
        return float(self._value.item())


class ParameterVector:
    """Factory that creates a group of named, independent Parameters sharing
    a name prefix.

    Each element ``vec[i]`` is a separate :class:`Parameter` instance that
    can be mutated individually.  Useful for time-series parameters,
    scenario vectors, or batch RHS values.

    Parameters:
        value: Initial values -- a scalar (broadcast to all elements),
            or an array-like with one value per element.
        n: Number of Parameters to create (if *value* is a scalar).
        shape: Shape of the vector (default ``(n,)``).
        name: Name prefix; individual parameters are named ``{name}_0``,
            ``{name}_1``, ....

    Usage::

        demand = ParameterVector(10.0, n=5, name="demand")
        demand[0].value = 5.0       # mutate one element
        demand.value = [1, 2, 3, 4, 5]  # or replace the whole array
    """

    def __init__(
        self,
        value: float | int | np.ndarray | list,
        n: int = 1,
        shape: tuple[int, ...] | None = None,
        name: str = "",
    ) -> None:
        initial = np.atleast_1d(np.asarray(value, dtype=np.float64))

        if initial.size == 1:
            # Scalar broadcast
            if shape is not None:
                total = int(np.prod(shape))
            else:
                total = n
            flat = np.full(total, float(initial.ravel()[0]))
        else:
            flat = initial.ravel()

        self._flat: np.ndarray = flat
        self._components: list[Parameter] = []
        self._name = name
        self._original_shape = flat.shape if shape is None else shape
        self._flat_shape = flat.shape

        for i in range(len(flat)):
            pname = f"{name}_{i}" if name else f"p{i}"
            p = Parameter(value=float(flat[i]), name=pname)
            self._components.append(p)

    @property
    def value(self) -> np.ndarray:
        """Current full array value.  Setting accepts scalar, list, or ndarray."""
        return self._flat

    @value.setter
    def value(self, v: float | int | np.ndarray | list) -> None:
        new = np.atleast_1d(np.asarray(v, dtype=np.float64))
        if new.size != self._flat.size:
            raise ValueError(
                f"ParameterVector size mismatch: expected {self._flat.size}, "
                f"got {new.size}."
            )
        self._flat[:] = new.ravel()
        for p, val in zip(self._components, self._flat):
            p.value = val

    def __len__(self) -> int:
        return len(self._components)

    def __getitem__(self, key: int | slice) -> Parameter:
        return self._components[key]

    def __repr__(self) -> str:
        return (
            f"ParameterVector(name={self._name!r}, shape={self._flat.shape})"
        )

    def to_dict(self) -> dict:
        """Return {component_name: value} for all parameters."""
        return {p.name: float(p.value.ravel()[0]) for p in self._components}
