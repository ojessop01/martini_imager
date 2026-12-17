"""
Atomic counter for dynamic scheduling of parallel work in numba.

numba's ``prange`` divides iterations statically between threads, which is slow when
the work per iteration is uneven, or the cores are (e.g. performance and efficiency
cores). Instead each thread can claim the next block of work from a shared counter.
"""

from numba import types
from numba.core import cgutils
from numba.extending import intrinsic


@intrinsic
def atomic_fetch_add(typingctx, counter, value):
    """
    Atomically add to ``counter[0]`` and return its previous value.

    Parameters
    ----------
    counter : ~numpy.ndarray
        One-dimensional ``int64`` array, the counter is its first element.
    value : int
        Increment.

    Returns
    -------
    int
        The value of the counter before the increment.
    """
    if not (
        isinstance(counter, types.Array)
        and counter.ndim == 1
        and counter.dtype == types.int64
        and isinstance(value, types.Integer)
    ):
        return None
    sig = types.int64(counter, value)

    def codegen(context, builder, signature, args):
        counter_type, value_type = signature.args
        array = context.make_array(counter_type)(context, builder, args[0])
        pointer = cgutils.get_item_pointer(
            context,
            builder,
            counter_type,
            array,
            [context.get_constant(types.intp, 0)],
        )
        increment = context.cast(builder, args[1], value_type, types.int64)
        # only the counter is shared, so no ordering of other memory is needed:
        return builder.atomic_rmw("add", pointer, increment, "monotonic")

    return sig, codegen
