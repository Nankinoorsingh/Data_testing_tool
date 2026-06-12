# =========================
# Imports
# =========================
import pandas as pd
import numpy as np
import re
from pandasql import sqldf

def build_result(
    status,
    rows_checked=0,
    failure_count=0,
    detail="",
    failures_df=None
):
    return {
        "status": status,
        "rows_checked": int(rows_checked),
        "failure_count": int(failure_count),
        "detail": detail,
        "sample_failures": (
            failures_df.head(5)
            .fillna("")
            .astype(str)
            .to_dict(orient="records")
            if failures_df is not None and not failures_df.empty
            else []
        ),
    }

# =========================
# Global constants
# =========================
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
RESET = "\033[0m"

# This will be overridden by backend at runtime
Respondent_Col = "Respondent"

# =========================
# Helper functions
# =========================
def get_multiselect_columns(df, q_prefix, include_blank_cols=False):
    pattern = re.compile(rf"^{re.escape(q_prefix)}\s*[:|._-]")
    cols = [c for c in df.columns if pattern.match(str(c))]

    if include_blank_cols:
        return cols

    non_blank = []
    for c in cols:
        if df[c].notna().any():
            non_blank.append(c)
    return non_blank


def is_contiguous(values):
    values = sorted(values)
    return values == list(range(values[0], values[-1] + 1))


# =========================
# Check functions
# =========================
def check_blank(df, q_prefix):
    column = q_prefix

    if column not in df.columns:
        return build_result(
            "ERROR",
            detail=f"Column '{column}' not found in dataframe"
        )

    blank_mask = df[column].isna() | (df[column].astype(str).str.strip() == "")
    failures = df.loc[blank_mask, [Respondent_Col, column]]

    blank_count = len(failures)


    return build_result(
        status="PASS" if blank_count == 0 else "FAIL",
        rows_checked=len(df),
        failure_count=blank_count,
        detail=f"Blank rows: {blank_count}",
        failures_df=failures,
    )


def check_actual_options(df, q_prefix, expected_values):
    column = q_prefix

    if column not in df.columns:
        return build_result(
            "ERROR",
            detail=f"Column '{column}' not found in dataframe"
        )

    # Convert column to numeric safely
    series = pd.to_numeric(df[column], errors="coerce")

    # Drop blanks / NaN / 0
    series = series.dropna()
    series = series[series != 0]

    present_set = set(series.astype(int).unique())

    # Convert expected list to integers
    expected_set = set(int(v) for v in expected_values)

    extra = present_set - expected_set
    missing = expected_set - present_set

    ok = (not extra) and (not missing)

    detail_parts = []

    if extra:
        detail_parts.append(
            f"Unexpected option value(s): {', '.join(map(str, sorted(extra)))}"
        )

    if missing:
        detail_parts.append(
            f"Missing option value(s): {', '.join(map(str, sorted(missing)))}"
        )

    detail = " | ".join(detail_parts) if detail_parts else "All expected options are present."

    return build_result(
        status="PASS" if ok else "FAIL",
        rows_checked=len(df),
        failure_count=0 if ok else len(df),
        detail=detail,
        failures_df=None,
    )

def check_range_options(df, q_prefix, min_val, max_val):
    column = q_prefix

    if column not in df.columns:
        return build_result(
            "ERROR",
            detail=f"Column '{column}' not found in dataframe"
        )

    # Convert to numeric safely
    num = pd.to_numeric(df[column], errors="coerce")

    # Ignore blanks (NaN)
    valid_mask = num.notna()

    out_of_range_mask = valid_mask & (
        (num < float(min_val)) | (num > float(max_val))
    )

    failures = df.loc[out_of_range_mask, [Respondent_Col, column]]

    failure_count = len(failures)

    return build_result(
        status="PASS" if failure_count == 0 else "FAIL",
        rows_checked=len(df),
        failure_count=failure_count,
        detail=f"Allowed range: {min_val} to {max_val}",
        failures_df=failures,
    )

def check_range_options(df, q_prefix, min_val, max_val, strict=True):
    column = q_prefix

    if column not in df.columns:
        return build_result(
            "ERROR",
            detail=f"Column '{column}' not found in dataframe"
        )

    # Convert to numeric safely
    num = pd.to_numeric(df[column], errors="coerce")

    # Count nulls
    null_mask = num.isna()
    null_count = int(null_mask.sum())

    # Valid numeric values only
    valid_num = num.dropna()

    # Convert to integers where possible
    present_set = set(valid_num.astype(int).tolist())

    expected_set = set(range(int(min_val), int(max_val) + 1))

    missing = expected_set - present_set
    extra = present_set - expected_set

    # STRICT MODE
    if strict:
        if not missing and not extra and null_count == 0:
            return build_result(
                "PASS",
                rows_checked=len(df),
                detail=f"Values strictly within {min_val}–{max_val}, no nulls."
            )
        else:
            detail_parts = []

            if missing:
                detail_parts.append(
                    f"Missing required value(s): {sorted(missing)}"
                )
            if extra:
                detail_parts.append(
                    f"Out-of-range value(s): {sorted(extra)}"
                )
            if null_count:
                detail_parts.append(
                    f"Null/blank count: {null_count}"
                )

            return build_result(
                "FAIL",
                rows_checked=len(df),
                failure_count=len(missing) + len(extra) + null_count,
                detail=" | ".join(detail_parts),
            )

    # NON-STRICT MODE
    if extra:
        return build_result(
            "FAIL",
            rows_checked=len(df),
            failure_count=len(extra),
            detail=f"Out-of-range value(s): {sorted(extra)}",
        )

    warn_parts = []
    if missing:
        warn_parts.append(f"Missing optional value(s): {sorted(missing)}")
    if null_count:
        warn_parts.append(f"Null/blank count: {null_count}")

    if warn_parts:
        return build_result(
            "PASS",
            rows_checked=len(df),
            detail=" | ".join(warn_parts),
        )

    return build_result(
        "PASS",
        rows_checked=len(df),
        detail=f"Values within allowed range {min_val}–{max_val}.",
    )

def check_dependent_column(df, q_prefix, parent_col, option_vals, dep_col):
    """
    Dependency rule:
    1. If parent_col has specified option_vals → dep_col must be filled
    2. If dep_col is filled → parent_col must contain option_vals
    """

    # Convert option_vals to list of integers
    if isinstance(option_vals, str):
        option_vals = [int(v.strip()) for v in option_vals.split(",") if v.strip()]
    elif isinstance(option_vals, (list, tuple, set)):
        option_vals = [int(v) for v in option_vals]
    else:
        option_vals = [int(option_vals)]

    # Ensure columns exist
    for col in [parent_col, dep_col]:
        if col not in df.columns:
            return build_result(
                "ERROR",
                detail=f"Column '{col}' not found in dataframe"
            )

    # Convert parent column to numeric safely
    parent_series = pd.to_numeric(df[parent_col], errors="coerce")
    dep_series = df[dep_col].astype(str).str.strip()

    dep_blank = dep_series.isna() | (dep_series == "")
    dep_filled = ~dep_blank
    parent_condition = parent_series.isin(option_vals)

    # Rule 1: Parent has value → dependent must be filled
    missing_dep = df.loc[parent_condition & dep_blank, [Respondent_Col, parent_col, dep_col]]

    # Rule 2: Dependent filled → parent must have value
    unexpected_dep = df.loc[~parent_condition & dep_filled, [Respondent_Col, parent_col, dep_col]]

    failures = pd.concat([missing_dep, unexpected_dep]).drop_duplicates()
    failure_count = len(failures)

    detail_parts = []
    if not missing_dep.empty:
        detail_parts.append(
            f"Dependent column '{dep_col}' is blank when '{parent_col}' has value(s) {option_vals}"
        )
    if not unexpected_dep.empty:
        detail_parts.append(
            f"Dependent column '{dep_col}' is filled when '{parent_col}' does not have value(s) {option_vals}"
        )

    detail_msg = " | ".join(detail_parts) if detail_parts else \
        f"'{dep_col}' correctly depends on '{parent_col}'"

    return build_result(
        status="PASS" if failure_count == 0 else "FAIL",
        rows_checked=len(df),
        failure_count=failure_count,
        detail=detail_msg,
        failures_df=failures,
    )

def check_dependent_single_single(df, q_prefix, parent_col, child_col, allowed_parent_values):
    """
    Two-way dependency between two single-select columns.

    Rule:
    1. If parent_col has allowed_parent_values → child_col must be filled.
    2. If child_col is filled → parent_col must have allowed_parent_values.
    """

    # Normalize allowed_parent_values
    if isinstance(allowed_parent_values, str):
        allowed_parent_values = [
            v.strip() for v in allowed_parent_values.split(",") if v.strip()
        ]
    elif not isinstance(allowed_parent_values, (list, tuple, set)):
        allowed_parent_values = [allowed_parent_values]

    # Ensure columns exist
    for col in [parent_col, child_col]:
        if col not in df.columns:
            return build_result(
                "ERROR",
                detail=f"Column '{col}' not found in dataframe"
            )

    parent_series = df[parent_col].astype(str).str.strip()
    child_series = df[child_col].astype(str).str.strip()

    child_blank = child_series.isna() | (child_series == "")
    child_filled = ~child_blank
    parent_condition = parent_series.isin(allowed_parent_values)

    # Violations
    missing_child = df.loc[parent_condition & child_blank,
                           [Respondent_Col, parent_col, child_col]]

    unexpected_child = df.loc[~parent_condition & child_filled,
                              [Respondent_Col, parent_col, child_col]]

    failures = pd.concat([missing_child, unexpected_child]).drop_duplicates()
    failure_count = len(failures)

    detail_parts = []

    if not missing_child.empty:
        detail_parts.append(
            f"'{child_col}' is blank when '{parent_col}' has {allowed_parent_values}"
        )

    if not unexpected_child.empty:
        detail_parts.append(
            f"'{child_col}' is filled when '{parent_col}' does not have {allowed_parent_values}"
        )

    detail_msg = " | ".join(detail_parts) if detail_parts else \
        f"'{child_col}' correctly depends on '{parent_col}'"

    return build_result(
        status="PASS" if failure_count == 0 else "FAIL",
        rows_checked=len(df),
        failure_count=failure_count,
        detail=detail_msg,
        failures_df=failures,
    )

def check_termination_blank_after(df, q_prefix, termination_value):
    """
    If a respondent selects a terminating option in the given question,
    all subsequent columns must be blank.
    """

    term_col = q_prefix

    # Ensure the termination column exists
    if term_col not in df.columns:
        return build_result(
            "ERROR",
            detail=f"Column '{term_col}' not found in dataframe"
        )

    # Convert termination column to numeric for comparison
    term_series = pd.to_numeric(df[term_col], errors="coerce")

    try:
        termination_value = int(termination_value)
    except Exception:
        return build_result(
            "ERROR",
            detail=f"Invalid termination value '{termination_value}'"
        )

    # Rows where termination condition is met
    termination_mask = term_series == termination_value

    # Identify all columns after the termination question
    all_columns = list(df.columns)
    term_index = all_columns.index(term_col)
    subsequent_columns = all_columns[term_index + 1 :]

    if not subsequent_columns:
        return build_result(
            "SKIP",
            rows_checked=len(df),
            detail=f"No columns exist after '{term_col}' to validate"
        )

    # Check for non-blank values in subsequent columns
    subsequent_data = df.loc[termination_mask, subsequent_columns]

    non_blank_mask = subsequent_data.apply(
        lambda row: row.astype(str).str.strip() != "", axis=1
    )

    failures = df.loc[
        termination_mask & non_blank_mask.any(axis=1),
        [Respondent_Col, term_col] + subsequent_columns
    ]

    failure_count = len(failures)

    return build_result(
        status="PASS" if failure_count == 0 else "FAIL",
        rows_checked=len(df),
        failure_count=failure_count,
        detail=f"If '{term_col}' = {termination_value}, all subsequent columns must be blank.",
        failures_df=failures,
    )

def check_multiselect_exact(df, q_prefix, n):
    cols = get_multiselect_columns(df, q_prefix)

    if not cols:
        return build_result(
            "SKIP",
            detail=f"No columns found for prefix {q_prefix}"
        )

    num = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    is_selected = num == 1
    count_selected = is_selected.sum(axis=1)

    failures = df.loc[count_selected != int(n), [Respondent_Col] + cols]

    return build_result(
        status="PASS" if failures.empty else "FAIL",
        rows_checked=len(df),
        failure_count=len(failures),
        detail=f"Exact selections required = {n}",
        failures_df=failures,
    )

def check_dependent_single_multi(df, parent_col, allowed_parent_values, child_prefix):
    if parent_col not in df.columns:
        print(f"{RED}❌ Config Error:{RESET} Column '{parent_col}' not found.")
        return None

    child_cols = get_multiselect_columns(df, child_prefix)
    if not child_cols:
        print(f"{YELLOW}⚠️ Warning:{RESET} No child columns for {child_prefix}.")
        return None

    parent_allowed = df[parent_col].isin(allowed_parent_values)

    child_num = df[child_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    child_any = (child_num > 0).any(axis=1)

    missing_child = df[parent_allowed & ~child_any]
    unexpected_child = df[~parent_allowed & child_any]

    ok = True

    if not missing_child.empty:
        ok = False
        print(f"{RED}❌ Logic Failed:{RESET} Parent selected but no child.")
        display(missing_child[[Respondent_Col, parent_col] + child_cols])

    if not unexpected_child.empty:
        ok = False
        print(f"{RED}❌ Logic Failed:{RESET} Child selected but parent invalid.")
        display(unexpected_child[[Respondent_Col, parent_col] + child_cols])

    if ok:
        print(f"{GREEN}✅ Logic Passed:{RESET} Parent–child dependency OK.")

    return ok

def check_multiselect_upto(df, q_prefix, n):
    cols = get_multiselect_columns(df, q_prefix)

    if not cols:
        return build_result(
            "SKIP",
            detail=f"No columns found for prefix {q_prefix}"
        )

    # Convert everything safely to numeric
    num = df[cols].apply(pd.to_numeric, errors="coerce")

    # Treat NA as 0
    num = num.fillna(0)

    # Selection logic: exactly numeric 1
    is_selected = num == 1

    count_selected = is_selected.sum(axis=1)

    failures = df.loc[count_selected > int(n), [Respondent_Col] + cols]

    return build_result(
        status="PASS" if failures.empty else "FAIL",
        rows_checked=len(df),
        failure_count=len(failures),
        detail=f"Maximum selections allowed = {n}",
        failures_df=failures,
    )
    
def check_multiselect_at_least(df, q_prefix, n):
    cols = get_multiselect_columns(df, q_prefix)

    if not cols:
        return build_result(
            "SKIP",
            detail=f"No columns found for prefix {q_prefix}"
        )

    num = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    is_selected = num == 1
    count_selected = is_selected.sum(axis=1)

    failures = df.loc[count_selected < int(n), [Respondent_Col] + cols]

    return build_result(
        status="PASS" if failures.empty else "FAIL",
        rows_checked=len(df),
        failure_count=len(failures),
        detail=f"Minimum selections required = {n}",
        failures_df=failures,
    )
    

def check_multiselect_exclusive(df, q_prefix, exclusive_col):
    cols = get_multiselect_columns(df, q_prefix)

    if not cols:
        return build_result(
            "SKIP",
            detail=f"No columns found for prefix {q_prefix}"
        )

    if exclusive_col not in cols:
        return build_result(
            "ERROR",
            detail=f"{exclusive_col} not found among question columns"
        )

    num = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    is_selected = num == 1

    # Exclusive selected?
    exclusive_selected = is_selected[exclusive_col]

    # Any other selected?
    others_selected = is_selected.drop(columns=[exclusive_col]).sum(axis=1)

    failures = df.loc[
        (exclusive_selected) & (others_selected > 0),
        [Respondent_Col] + cols
    ]

    return build_result(
        status="PASS" if failures.empty else "FAIL",
        rows_checked=len(df),
        failure_count=len(failures),
        detail=f"If '{exclusive_col}' is selected, no other options should be selected.",
        failures_df=failures,
    )

