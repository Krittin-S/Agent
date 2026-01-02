import os
import json
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timedelta, date

import pandas as pd
from google.adk.agents import LlmAgent

# =========================
# Configuration
# =========================
EXCEL_PATH = os.getenv("ART_IAP_EXCEL_PATH", "Copy of ART IAP.xlsx")
PERSONNEL_LIMIT = int(os.getenv("PERSONNEL_LIMIT", "200"))
OTF_DEPARTMENTS = set(os.getenv("OTF_DEPARTMENTS", "OTF-D,OTF-R,OTF-W").split(","))
DATE_FMT = "%d-%b-%y"  # e.g., "01-Aug-25"

# =========================
# Excel loading & utilities
# =========================

_df_cache: Optional[pd.DataFrame] = None
_sorted_dates_cache: Optional[List[pd.Timestamp]] = None
_date_lookup_cache: Optional[Dict[pd.Timestamp, str]] = None

def _clean_date_cell(val: Any) -> pd.Timestamp:
    """Clean and coerce date-like cells to pandas Timestamp (or NaT)."""
    if isinstance(val, str):
        s = val.replace("*", "").strip()
        try:
            return pd.to_datetime(datetime.strptime(s, DATE_FMT))
        except Exception:
            return pd.NaT
    return pd.to_datetime(val, errors="coerce")

def _load_and_prepare_excel(path: str) -> Tuple[pd.DataFrame, List[pd.Timestamp], Dict[pd.Timestamp, str]]:
    """Load Excel, coerce Start/Finish, detect date columns."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Excel file not found: {path}")

    df = pd.read_excel(path, engine="openpyxl")

    if "Start" not in df.columns or "Finish" not in df.columns:
        raise ValueError("Excel must contain 'Start' and 'Finish' columns.")

    df["Start"] = df["Start"].apply(_clean_date_cell)
    df["Finish"] = df["Finish"].apply(_clean_date_cell)

    # Detect daily date columns by header pattern dd-MMM-yy
    date_lookup: Dict[pd.Timestamp, str] = {}
    for col in df.columns:
        try:
            parsed = pd.to_datetime(col, format=DATE_FMT, errors="coerce")
            if pd.notna(parsed):
                date_lookup[pd.Timestamp(parsed.normalize())] = col
        except Exception:
            continue

    sorted_dates = sorted(date_lookup.keys())
    if not sorted_dates:
        raise ValueError("No daily date columns (dd-MMM-yy) found in Excel headers.")

    return df, sorted_dates, date_lookup

def _ensure_loaded():
    global _df_cache, _sorted_dates_cache, _date_lookup_cache
    if _df_cache is None:
        df, sorted_dates, date_lookup = _load_and_prepare_excel(EXCEL_PATH)
        # Ensure duration column
        if "Duration" not in df.columns:
            df["Duration"] = (df["Finish"].dt.date - df["Start"].dt.date).dt.days + 1
        _df_cache, _sorted_dates_cache, _date_lookup_cache = df, sorted_dates, date_lookup

def _duration_in_days(start_dt: datetime, finish_dt: datetime) -> int:
    return (finish_dt.date() - start_dt.date()).days + 1

def _parse_date_ddmmmyy(s: str) -> datetime:
    s = (s or "").strip().replace("*", "")
    try:
        return datetime.strptime(s, DATE_FMT)
    except Exception:
        # allow ISO also
        d = pd.to_datetime(s, errors="raise")
        return pd.Timestamp(d).to_pydatetime()

# =========================
# Core logic
# =========================

def _process_new_activity(
    df: pd.DataFrame,
    sorted_dates: List[pd.Timestamp],
    date_lookup: Dict[pd.Timestamp, str],
    new_activity: Dict[str, Any],
    personnel_limit: int = PERSONNEL_LIMIT
) -> pd.DataFrame:
    """Check clashes and propose next available slot with personnel constraint."""
    df = df.copy()
    df_records = df.to_dict(orient="records")

    # Extract & normalize new activity fields
    activity_id = new_activity.get("Activity ID")
    activity_name = new_activity.get("Activity Name")
    location = (new_activity.get("Location") or "").strip()
    pf_zone = new_activity.get("PF Zone")
    start_dt = _parse_date_ddmmmyy(new_activity.get("Start"))
    finish_dt = _parse_date_ddmmmyy(new_activity.get("Finish"))
    company_resource = new_activity.get("Company/Resource")
    department = new_activity.get("Department")
    major_transportation = new_activity.get("Major Transportation")
    pob_extra = int(new_activity.get("POB Extra") or 0)
    project_owner = new_activity.get("Project Owner")
    sd_mode = new_activity.get("SD Mode")
    remark = new_activity.get("Remark")
    daily_pob_map_input: Dict[str, int] = new_activity.get("Daily POB") or {}

    if start_dt > finish_dt:
        raise ValueError("Finish must be on/after Start.")

    duration_new = _duration_in_days(start_dt, finish_dt)

    # Build per-day POB mapping, else fallback to POB Extra per day
    daily_pob_map: Dict[pd.Timestamp, int] = {}
    if daily_pob_map_input:
        for k, v in daily_pob_map_input.items():
            try:
                dt = pd.to_datetime(datetime.strptime(k.strip(), DATE_FMT)).normalize()
                daily_pob_map[dt] = int(v)
            except Exception:
                continue
    default_daily_pob = pob_extra

    clashes_with_suggestions: List[Dict[str, Any]] = []

    activity_report_fields = [
        "Activity Name", "Location", "PF Zone", "Duration", "Start", "Finish",
        "Company/Resource", "Department", "Major Transportation", "POB Extra",
        "Project Owner", "SD Mode", "Remark"
    ]

    # Iterate existing for potential clash (same location + date overlap)
    for existing in df_records:
        if pd.isna(existing.get("Start")) or pd.isna(existing.get("Finish")):
            continue
        same_location = (str(existing.get("Location", "")).strip() == location)
        overlap = max(start_dt, existing["Start"]) <= min(finish_dt, existing["Finish"])
        if not (same_location and overlap):
            continue

        # OTF rule
        if (department in OTF_DEPARTMENTS) or (existing.get("Department") in OTF_DEPARTMENTS):
            clash_record: Dict[str, Any] = {
                "New Activity ID": activity_id,
                "Clashing Existing Activity ID": existing.get("Activity ID")
            }

            # NEW activity details
            new_payload = {
                "Activity Name": activity_name,
                "Location": location,
                "PF Zone": pf_zone,
                "Duration": duration_new,
                "Start": start_dt,
                "Finish": finish_dt,
                "Company/Resource": company_resource,
                "Department": department,
                "Major Transportation": major_transportation,
                "POB Extra": pob_extra,
                "Project Owner": project_owner,
                "SD Mode": sd_mode,
                "Remark": remark
            }
            for f in activity_report_fields:
                if f == "Start":
                    clash_record["Start New (Original)"] = new_payload.get(f)
                elif f == "Finish":
                    clash_record["Finish New (Original)"] = new_payload.get(f)
                else:
                    clash_record[f"{f} New"] = new_payload.get(f)

            # EXISTING details (ensure duration)
            existing_duration = None
            try:
                existing_duration = (existing["Finish"].date() - existing["Start"].date()).days + 1
            except Exception:
                pass
            existing_payload = existing.copy()
            existing_payload["Duration"] = existing_duration
            for f in activity_report_fields:
                clash_record[f"{f} Existing"] = existing_payload.get(f)

            # Suggest next slot strictly after original finish
            suggested_start_found = False
            for idx in range(len(sorted_dates)):
                candidate_start = sorted_dates[idx]
                if candidate_start <= pd.Timestamp(finish_dt.date()):
                    continue
                candidate_end = candidate_start + pd.Timedelta(days=duration_new - 1)

                if candidate_end.date() > sorted_dates[-1].date():
                    break

                # No overlap at same location
                conflict = False
                for other in df_records:
                    if pd.isna(other.get("Start")) or pd.isna(other.get("Finish")):
                        continue
                    if str(other.get("Location", "")).strip() != location:
                        continue
                    if max(candidate_start, pd.Timestamp(other["Start"])) <= min(candidate_end, pd.Timestamp(other["Finish"])):
                        conflict = True
                        break
                if conflict:
                    continue

                # Personnel capacity check (must have headers for all days in range)
                personnel_ok = True
                for d_offset in range(duration_new):
                    day_ts = (candidate_start + pd.Timedelta(days=d_offset)).normalize()
                    if day_ts not in date_lookup:
                        personnel_ok = False
                        break
                    col_name = date_lookup[day_ts]
                    personnel_without_new = 0
                    for current in df_records:
                        if pd.isna(current.get("Start")) or pd.isna(current.get("Finish")):
                            continue
                        if current["Start"] <= day_ts <= current["Finish"]:
                            personnel_without_new += int(current.get(col_name, 0) or 0)

                    new_pob_for_day = daily_pob_map.get(day_ts, default_daily_pob)
                    if (personnel_without_new + new_pob_for_day) > personnel_limit:
                        personnel_ok = False
                        break

                if personnel_ok:
                    clash_record["Suggested Start New Activity"] = candidate_start.to_pydatetime()
                    clash_record["Suggested Finish New Activity"] = candidate_end.to_pydatetime()
                    suggested_start_found = True
                    break

            if suggested_start_found:
                clashes_with_suggestions.append(clash_record)

    suggestion_df = pd.DataFrame(clashes_with_suggestions)

    if suggestion_df.empty:
        # Keep a valid structure
        base_cols_new = [f"{f} New" for f in activity_report_fields if f not in ("Start", "Finish")]
        base_cols_existing = [f"{f} Existing" for f in activity_report_fields]
        ordered = (
            ["New Activity ID"] +
            ["Start New (Original)", "Finish New (Original)"] +
            base_cols_new +
            ["Suggested Start New Activity", "Suggested Finish New Activity"] +
            ["Clashing Existing Activity ID"] +
            base_cols_existing
        )
        return pd.DataFrame(columns=ordered)

    # Reorder columns
    new_cols = [f"{f} New" for f in activity_report_fields]
    if "Start New" in new_cols:
        new_cols[new_cols.index("Start New")] = "Start New (Original)"
    if "Finish New" in new_cols:
        new_cols[new_cols.index("Finish New")] = "Finish New (Original)"
    exist_cols = [f"{f} Existing" for f in activity_report_fields]
    ordered = (
        ["New Activity ID"] +
        new_cols +
        ["Suggested Start New Activity", "Suggested Finish New Activity"] +
        ["Clashing Existing Activity ID"] +
        exist_cols
    )
    final_cols = [c for c in ordered if c in suggestion_df.columns]
    return suggestion_df[final_cols]

# =========================
# Tool: submit_new_activity
# =========================

def submit_new_activity(
    activity_id: str,
    activity_name: str,
    location: str,
    start: str,
    finish: str,
    department: str,
    pf_zone: str = "",
    company_resource: str = "",
    major_transportation: str = "",
    pob_extra: int = 0,
    project_owner: str = "",
    sd_mode: str = "",
    remark: str = "",
    daily_pob_json: str = ""
) -> str:
    """
    Submit a new activity to ART IAP and compute clash suggestions.

    Args:
        activity_id: Unique ID of the activity (e.g., "NEW-ACT-001").
        activity_name: Name/title (e.g., "New Project Launch").
        location: Location code (e.g., "AWP04").
        start: Start date in dd-MMM-yy (e.g., "01-Aug-25") or ISO.
        finish: Finish date in dd-MMM-yy (e.g., "05-Aug-25") or ISO.
        department: Department name (clash rule applies if new or existing is in OTF-D/OTF-R/OTF-W).
        pf_zone: Optional PF Zone.
        company_resource: Optional company/resource.
        major_transportation: Optional transport mode (e.g., "MSB").
        pob_extra: Default per-day POB if Daily POB per-day map not provided.
        project_owner: Optional owner.
        sd_mode: Optional SD Mode.
        remark: Optional remark.
        daily_pob_json: Optional JSON object mapping "dd-MMM-yy" -> int (per-day POB).

    Returns:
        Markdown string summarizing the result, including JSON suggestions and output file path.
    """
    _ensure_loaded()

    # Build payload
    payload: Dict[str, Any] = {
        "Activity ID": activity_id,
        "Activity Name": activity_name,
        "Location": location,
        "PF Zone": pf_zone or None,
        "Start": start,
        "Finish": finish,
        "Company/Resource": company_resource or None,
        "Department": department,
        "Major Transportation": major_transportation or None,
        "POB Extra": int(pob_extra or 0),
        "Project Owner": project_owner or None,
        "SD Mode": sd_mode or None,
        "Remark": remark or None,
        "Daily POB": None
    }

    # Parse Daily POB JSON if provided
    daily_map: Optional[Dict[str, int]] = None
    if daily_pob_json:
        try:
            parsed = json.loads(daily_pob_json)
            if isinstance(parsed, dict):
                daily_map = {str(k): int(v) for k, v in parsed.items()}
        except Exception:
            pass
    payload["Daily POB"] = daily_map

    # Validate requireds
    missing = [k for k in ["Activity ID", "Activity Name", "Location", "Start", "Finish", "Department"] if not payload.get(k)]
    if missing:
        return f"❌ Missing required fields: {', '.join(missing)}"

    # Compute suggestions
    df_out = _process_new_activity(_df_cache, _sorted_dates_cache, _date_lookup_cache, payload, PERSONNEL_LIMIT)

    # Persist output
    out_file = f"new_activity_clash_suggestions_{activity_id}.xlsx"
    df_out.to_excel(out_file, index=False)

    # Craft response
    if df_out.empty:
        return (
            f"### ✅ Submitted `{activity_id}` – No reschedule suggestion was required or no valid suggestion found.\n"
            f"- **Excel**: `{out_file}` (empty structure)\n"
            f"- **Personnel limit**: {PERSONNEL_LIMIT}\n"
        )

    preview = df_out.head(3).fillna("").to_dict(orient="records")
    return (
        f"### ✅ Submitted `{activity_id}` – Found **{len(df_out)}** clash(es) needing a suggestion.\n"
        f"- **First suggestion**: start `{df_out.iloc[0]['Suggested Start New Activity']}`, "
        f"finish `{df_out.iloc[0]['Suggested Finish New Activity']}`\n"
        f"- **Excel**: `{out_file}`\n"
        f"- **Personnel limit**: {PERSONNEL_LIMIT}\n\n"
        f"**Preview (up to 3 rows):**\n\n"
        f"```json\n{json.dumps(preview, default=str, indent=2)}\n```"
    )
