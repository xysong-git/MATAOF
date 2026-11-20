"""Full value comparison shared by runtime and experiments."""

from pandas.api.types import is_float_dtype
from pandas.testing import assert_frame_equal

def compare_results(reference, actual, *, rtol=1e-7, atol=1e-9,
                    allow_column_reorder=False) -> tuple[bool, str | None]:
    """Preserve row order, multiplicity and nulls. Tolerance applies only to floats.

    Wildcard FROM expansion has no stable column order in the current adapter;
    only that case may reorder columns. Time, booleans and integers remain exact.
    """
    try:
        left, right = reference.copy(deep=False), actual.copy(deep=False)
        if not left.columns.is_unique or not right.columns.is_unique:
            raise AssertionError("duplicate result column names")
        if allow_column_reorder:
            if set(left.columns) != set(right.columns):
                raise AssertionError("column sets differ")
            right = right.loc[:, left.columns]
        if list(left.columns) != list(right.columns) or left.shape != right.shape:
            raise AssertionError(f"shape/columns differ: {left.shape} vs {right.shape}")
        approximate = [col for col in left.columns
                       if col != "Time" and not str(col).lower().startswith('count(')
                       and is_float_dtype(left[col].dtype)
                       and is_float_dtype(right[col].dtype)]
        exact = [col for col in left.columns if col not in approximate]
        # Compare whole groups rather than allocating two frames per column;
        # wide scans can contain hundreds of columns. This remains untimed.
        for columns, check_exact in ((exact, True), (approximate, False)):
            if columns:
                lhs = left[columns].reset_index(drop=True)
                rhs = right[columns].reset_index(drop=True)
                if check_exact:
                    # NumPy mixed int/float comparison may round large integers
                    # before comparing. Python scalar equality preserves them.
                    lhs, rhs = lhs.astype(object), rhs.astype(object)
                assert_frame_equal(lhs, rhs,
                                   check_dtype=False, check_exact=check_exact,
                                   rtol=rtol, atol=atol, check_names=True)
        return True, None
    except AssertionError as exc:
        return False, str(exc)[:1200]
