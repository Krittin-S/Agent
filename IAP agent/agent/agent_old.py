import os
import json
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime
import pandas as pd
from google.adk.agents import LlmAgent

# =========================
# Configuration
# =========================
# Default folder where your Excel file is located (your OneDrive path)
DEFAULT_FOLDER = r"C:\Users\KrittinS\OneDrive - PTT Exploration and Production Public Company Limited\Genius brain GPT\AI Agent\IAP agent\agent"

DATE_FMT = "%d-%b-%y"  # e.g., "01-Aug-25"
PERSONNEL_LIMIT = int(os.getenv("PERSONNEL_LIMIT", "200"))
OTF_DEPARTMENTS = set(os.getenv("OTF_DEPARTMENTS", "OTF-D,OTF-R,OTF-W").split(","))

def _find_excel_file() -> str:
    """Find Excel file path from env or by scanning the default folder for a file containing 'ART IAP'."""
    env_path = os.getenv("ART_IAP_EXCEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path

    if not os.path.isdir(DEFAULT_FOLDER):
        raise FileNotFoundError(
            f"Default folder not found: {DEFAULT_FOLDER}. "
            f"Set ART_IAP_EXCEL_PATH env var to the full file path."
        )

    # Auto-search for file containing "ART IAP" in name
    for fname in os.listdir(DEFAULT_FOLDER):
        if fname.lower().endswith(".xlsx") and "art iap" in fname.lower():
            return os.path.join(DEFAULT_FOLDER, fname)

    raise FileNotFoundError(
        f"No Excel file found in {DEFAULT_FOLDER} containing 'ART IAP' in the filename. "
        f"Set ART_IAP_EXCEL_PATH to the correct file path."
    )

EXCEL_PATH = _find_excel_file()

# =========================
# Helpers
# =========================

def _safe_int(val, default: int = 0) -> int:
    """
    Safely convert a value to int:
      - Treats None/NaN/''/'nan'/'null' as default (0).
      - Handles numeric strings, floats, and ints.
    """
    try:
        if val is None:
            return default
        if isinstance(val, int):
            return val
        if isinstance(val, float):
            if pd.isna(val):
                return default
            return int(val)
        if isinstance(val, str):
            s = val.strip()
            if s == "" or s.lower() in ("nan", "none", "null"):
                return default
            s = s.replace(",", "")
            return int(float(s))
        return int(val)
    except Exception:
        return default

def _clean_date_cell(val: Any) -> pd.Timestamp:
    """Clean and coerce date-like cells to pandas Timestamp (or NaT)."""
    if isinstance(val, str):
        s = val.replace("*", "").strip()
        try:
            return pd.to_datetime(datetime.strptime(s, DATE_FMT))
        except Exception:
            return pd.NaT
    return pd.to_datetime(val, errors="coerce")

def _parse_date_ddmmmyy(s: str) -> datetime:
    """Parse dd-MMM-yy or ISO input into a Python datetime."""
    s = (s or "").strip().replace("*", "")
    try:
        return datetime.strptime(s, DATE_FMT)
    except Exception:
        d = pd.to_datetime(s, errors="raise")
        return pd.Timestamp(d).to_pydatetime()

# =========================
# Excel loading & caching
# =========================
_df_cache: Optional[pd.DataFrame] = None
_sorted_dates_cache: Optional[List[pd.Timestamp]] = None
_date_lookup_cache: Optional[Dict[pd.Timestamp, str]] = None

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

    # Ensure Duration column exists
    if "Duration" not in df.columns:
        df["Duration"] = (df["Finish"].dt.date - df["Start"].dt.date).dt.days + 1

    return df, sorted_dates, date_lookup

def _ensure_loaded():
    """Load Excel and caches once."""
    global _df_cache, _sorted_dates_cache, _date_lookup_cache
    if _df_cache is None:
        df, sorted_dates, date_lookup = _load_and_prepare_excel(EXCEL_PATH)
        _df_cache, _sorted_dates_cache, _date_lookup_cache = df, sorted_dates, date_lookup

# =========================
# Clash & Suggestion Logic
# =========================
def _process_new_activity(
    df: pd.DataFrame,
    sorted_dates: List[pd.Timestamp],
    date_lookup: Dict[pd.Timestamp, str],
    new_activity: Dict[str, Any],
    personnel_limit: int = PERSONNEL_LIMIT
) -> pd.DataFrame:
    """
    Check for clashes (same location + date overlap) where either side is OTF,
    and propose the next available slot after the original finish date that
    satisfies personnel limit and has no location overlap.
    """
    df_records = df.to_dict(orient="records")

    # Normalize new activity fields
    activity_id = new_activity.get("Activity ID")
    location = (new_activity.get("Location") or "").strip()
    department = new_activity.get("Department")
    start_dt = _parse_date_ddmmmyy(new_activity["Start"])
    finish_dt = _parse_date_ddmmmyy(new_activity["Finish"])
    if finish_dt < start_dt:
        raise ValueError("Finish must be on/after Start.")
    duration_new = (finish_dt.date() - start_dt.date()).days + 1

    # Build per-day POB mapping (optional)
    daily_pob_map: Dict[pd.Timestamp, int] = {}
    if new_activity.get("Daily POB"):
        for k, v in (new_activity["Daily POB"] or {}).items():
            try:
                dt = pd.to_datetime(datetime.strptime(k.strip(), DATE_FMT)).normalize()
                daily_pob_map[dt] = _safe_int(v, 0)
            except Exception:
                continue
    default_daily_pob = _safe_int(new_activity.get("POB Extra"), 0)

    clashes: List[Dict[str, Any]] = []

    for existing in df_records:
        start_exist = existing.get("Start")
        finish_exist = existing.get("Finish")
        if pd.isna(start_exist) or pd.isna(finish_exist):
            continue

        same_location = (str(existing.get("Location", "")).strip() == location)
        overlap = max(start_dt, start_exist) <= min(finish_dt, finish_exist)
        if not (same_location and overlap):
            continue

        # Apply OTF rule
        if (department in OTF_DEPARTMENTS) or (existing.get("Department") in OTF_DEPARTMENTS):
            clash = {
                "New Activity ID": activity_id,
                "Clashing Existing Activity ID": existing.get("Activity ID"),
                "Start New (Original)": start_dt,
                "Finish New (Original)": finish_dt,
            }

            # Find the next viable slot strictly after original finish
            for idx in range(len(sorted_dates)):
                candidate_start = sorted_dates[idx]
                if candidate_start <= pd.Timestamp(finish_dt.date()):
                    continue

                candidate_end = candidate_start + pd.Timedelta(days=duration_new - 1)
                if candidate_end.date() > sorted_dates[-1].date():
                    # Out of calendar horizon
                    break

                # No overlap at same location during candidate window
                has_overlap = False
                for other in df_records:
                    os = other.get("Start")
                    of = other.get("Finish")
                    if pd.isna(os) or pd.isna(of):
                        continue
                    if str(other.get("Location", "")).strip() != location:
                        continue
                    if max(candidate_start, pd.Timestamp(os)) <= min(candidate_end, pd.Timestamp(of)):
                        has_overlap = True
                        break
                if has_overlap:
                    continue

                # Personnel capacity check across the entire candidate range
                personnel_ok = True
                for d_offset in range(duration_new):
                    day_ts = (candidate_start + pd.Timedelta(days=d_offset)).normalize()
                    if day_ts not in date_lookup:
                        personnel_ok = False
                        break
                    col_name = date_lookup[day_ts]

                    personnel_without_new = 0
                    for current in df_records:
                        cs = current.get("Start")
                        cf = current.get("Finish")
                        if pd.isna(cs) or pd.isna(cf):
                            continue
                        if cs <= day_ts <= cf:
                            cell_val = current.get(col_name, 0)
                            personnel_without_new += _safe_int(cell_val, 0)

                    new_pob_for_day = daily_pob_map.get(day_ts, default_daily_pob)
                    if (personnel_without_new + _safe_int(new_pob_for_day, 0)) > personnel_limit:
                        personnel_ok = False
                        break

                if personnel_ok:
                    clash["Suggested Start New Activity"] = candidate_start
                    clash["Suggested Finish New Activity"] = candidate_end
                    break

            clashes.append(clash)

    return pd.DataFrame(clashes)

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
    Tool callable by the ADK agent. It computes clash suggestions and saves an Excel output.
    Returns a human-readable summary for the chat.
    """
    _ensure_loaded()

    # Parse daily POB JSON (optional)
    daily_map = None
    if daily_pob_json:
        try:
            parsed = json.loads(daily_pob_json)
            if isinstance(parsed, dict):
                daily_map = {str(k): _safe_int(v, 0) for k, v in parsed.items()}
        except Exception:
            daily_map = None

    payload = {
        "Activity ID": activity_id,
        "Activity Name": activity_name,
        "Location": location,
        "Start": start,
        "Finish": finish,
        "Department": department,
        "PF Zone": pf_zone or None,
        "Company/Resource": company_resource or None,
        "Major Transportation": major_transportation or None,
        "POB Extra": _safe_int(pob_extra, 0),
        "Project Owner": project_owner or None,
        "SD Mode": sd_mode or None,
        "Remark": remark or None,
        "Daily POB": daily_map
    }

    # Compute
    df_out = _process_new_activity(
        _df_cache, _sorted_dates_cache, _date_lookup_cache, payload, PERSONNEL_LIMIT
    )

    # Save output next to your Excel (same folder)
    out_file = os.path.join(
        os.path.dirname(EXCEL_PATH),
        f"new_activity_clash_suggestions_{activity_id}.xlsx"
    )
    df_out.to_excel(out_file, index=False)

    # Response
    if df_out.empty:
        return (
            f"✅ Submitted `{activity_id}` – No clashes requiring reschedule were found, "
            f"or no valid suggestion within the calendar horizon.\n"
            f"**Saved**: `{out_file}`"
        )

    first_row = df_out.iloc[0].to_dict()
    s_start = first_row.get("Suggested Start New Activity")
    s_finish = first_row.get("Suggested Finish New Activity")
    return (
        f"✅ Submitted `{activity_id}` – Found **{len(df_out)}** clash(es) and computed suggestion(s).\n"
        f"- **First suggestion**: start `{s_start}`, finish `{s_finish}`\n"
        f"**Saved**: `{out_file}`"
    )

# =========================
# Agent
# =========================
root_agent = LlmAgent(
    name="iap_new_activity_agent",
    model="gemini-2.5-pro",
    description="Collects new activity details and checks for clashes.",
    instruction=f"""You help users create a new ART IAP activity and call `submit_new_activity`.

**Required fields**: Activity ID, Activity Name, Location, Start, Finish, Department.
- Dates must use '{DATE_FMT}' (e.g., 01-Aug-25). If user gives another format, normalize it.
- If user doesn't provide per-day POB, ask for a per-day 'POB Extra' (default 0).
- If per-day POB is provided, ask for a JSON map like: {{"01-Aug-25": 100, "02-Aug-25": 100}}.
- When you have enough fields, call the tool once and return its result as-is.
""",
    tools=[submit_new_activity],
)
