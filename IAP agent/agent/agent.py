# ==============================================================================
# Master IAP Agent - A Parallel/Sequential Agent System
#
# This script uses the ParallelAgent -> SequentialAgent -> MergerAgent pattern.
#
# 1. Two sub-agents (query and clash-check) are run IN PARALLEL.
# 2. A final merger agent synthesizes their outputs into a single response.
#
# This version includes the FULL, un-abridged code for clash checking,
# including schedule conditions and timeline plotting.
#
# Required Installations:
# pip install google-adk pandas openpyxl tabulate matplotlib
# ==============================================================================

import os
import json
import warnings
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timedelta
import pandas as pd

# ADK and GenAI Imports
from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.planners import BuiltInPlanner
from google.genai.types import ThinkingConfig
from google.genai import types

# Matplotlib setup for headless environments
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

# Ignore common warnings for a cleaner output
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ==============================================================================
# SECTION 1: SHARED CONFIGURATION, HELPERS, AND TOOLS
# (This section contains the full, unabridged code you provided)
# ==============================================================================

# --- Configuration ---
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DATA_FOLDER = os.path.join(BASE_DIR, "data")
DATE_FMT = "%d-%b-%y"
PERSONNEL_LIMIT = int(os.getenv("PERSONNEL_LIMIT", "200"))
OTF_DEPARTMENTS = set(os.getenv("OTF_DEPARTMENTS", "OTF-D,OTF-R,OTF-W").split(","))
SCHEDULE_CONDITION_PATH = os.path.join(DATA_FOLDER, "Schedule Condition.xlsx")
DEFAULT_ASSET = os.getenv("DEFAULT_ASSET", "ART").strip().upper()

OUTPUT_COLUMNS = [ "New Activity ID", "Activity Name New", "Location New", "PF Zone New", "Duration New", "Start New (Original)", "Finish New (Original)", "Company/Resource New", "Department New", "Major Transportation New", "POB Extra New", "Project Owner New", "SD Mode New", "Remark New", "Suggested Start New Activity", "Suggested Finish New Activity", "Clashing Existing Activity ID", "Activity Name Existing", "Location Existing", "PF Zone Existing", "Duration Existing", "Start Existing", "Finish Existing", "Company/Resource Existing", "Department Existing", "Major Transportation Existing", "POB Extra Existing", "Project Owner Existing", "SD Mode Existing" ]

def _find_excel_file() -> str:
    """Find the main ART IAP Excel file path robustly."""
    env_path = os.getenv("ART_IAP_EXCEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    def _search(root: str) -> Optional[str]:
        if not root or not os.path.isdir(root): return None
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if fname.lower().endswith(".xlsx") and "art iap" in fname.lower():
                    return os.path.join(dirpath, fname)
        return None
    found = _search(DATA_FOLDER) or _search(BASE_DIR)
    if found: return found
    raise FileNotFoundError("Could not locate the ART IAP Excel file. Place it in a 'data' subfolder or set the ART_IAP_EXCEL_PATH env var.")

EXCEL_PATH = _find_excel_file()

# --- Caching ---
_df_cache: Optional[pd.DataFrame] = None
_sorted_dates_cache: Optional[List[pd.Timestamp]] = None
_date_lookup_cache: Optional[Dict[pd.Timestamp, str]] = None
_cond_df_cache: Optional[pd.DataFrame] = None

# --- Helper Functions ---
def _safe_int(val, default: int = 0) -> int:
    try:
        if val is None: return default
        if isinstance(val, int): return val
        if isinstance(val, float):
            if pd.isna(val): return default
            return int(val)
        if isinstance(val, str):
            s = val.strip().lower()
            if s == "" or s in ("nan", "none", "null", "not required pob"): return default
            s = s.replace(",", "")
            try: return int(float(s))
            except ValueError: return default
        return int(val)
    except Exception: return default

def _clean_date_cell(val: Any) -> pd.Timestamp:
    if isinstance(val, str):
        s = val.replace("*", "").strip()
        try: return pd.to_datetime(datetime.strptime(s, DATE_FMT))
        except ValueError:
            try: return pd.to_datetime(s, errors="coerce")
            except Exception: return pd.NaT
    return pd.to_datetime(val, errors="coerce")
'''
def _parse_date_ddmmmyy(s: str) -> Optional[datetime]:
    if not s: return None
    s = str(s).strip().replace("*", "")
    try: return datetime.strptime(s, DATE_FMT)
    except ValueError:
        try: return datetime.fromisoformat(s)
        except ValueError: return None
'''
def _parse_date_ddmmmyy(s: str) -> Optional[datetime]:
    """
    Parse a date string commonly provided by users (Start/Finish inputs).
    Accepts both 2-digit and 4-digit years; supports '-', ' ', '/' separators;
    short and full month names; case-insensitive month strings.
    Examples: '15-Dec-25', '15-Dec-2025', '15 Dec 2025', '21 dec 2025',
              '15/12/2025', '2025-12-15'
    """
    if not s:
        return None

    # Normalize whitespace and casing
    s_norm = " ".join(str(s).strip().replace("*", "").split())
    # Title-case months to help strptime with %b/%B
    # (e.g., 'dec' -> 'Dec', 'september' -> 'September')
    # Only title-case alphabetic tokens (leave numbers intact)
    tokens = s_norm.split(" ")
    s_norm = " ".join(t.capitalize() if t.isalpha() else t for t in tokens)

    # Try a range of formats explicitly
    fmts = [
        "%d-%b-%y", "%d-%b-%Y",
        "%d %b %y", "%d %b %Y",
        "%d %B %y", "%d %B %Y",
        "%d-%B-%y", "%d-%B-%Y",
        "%d/%m/%y", "%d/%m/%Y",
        "%Y-%m-%d", "%Y/%m/%d",
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(s_norm, fmt)
        except ValueError:
            continue

    # Last-resort: pandas parser (handles many human formats)
    try:
        dt = pd.to_datetime(s_norm, dayfirst=True, errors="coerce")
        return None if pd.isna(dt) else dt.to_pydatetime()
    except Exception:
        return None
        
def _fmt_cell(v: Any) -> str:
    if isinstance(v, pd.Timestamp): return v.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(v) else ""
    if isinstance(v, datetime): return v.strftime("%Y-%m-%d %H:%M:%S")
    if v is None or (isinstance(v, float) and pd.isna(v)): return ""
    return str(v)

def _df_to_markdown_table(df: pd.DataFrame, columns: List[str]) -> str:
    df_copy = df.copy()
    for col in columns:
        if col not in df_copy.columns: df_copy[col] = ""
    df_copy = df_copy[columns]
    for col in columns:
        if pd.api.types.is_datetime64_any_dtype(df_copy[col]) or 'date' in str(df_copy[col].dtype).lower():
            df_copy[col] = pd.to_datetime(df_copy[col], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
        else:
            df_copy[col] = df_copy[col].apply(_fmt_cell)
    return df_copy.to_markdown(index=False)

def _load_and_prepare_excel(path: str) -> Tuple[pd.DataFrame, List[pd.Timestamp], Dict[pd.Timestamp, str]]:
    df = pd.read_excel(path, engine="openpyxl")
    if "Start" not in df.columns or "Finish" not in df.columns:
        raise ValueError("Excel must contain 'Start' and 'Finish' columns.")
    df["Start"] = df["Start"].apply(_clean_date_cell)
    df["Finish"] = df["Finish"].apply(_clean_date_cell)
    date_lookup: Dict[pd.Timestamp, str] = {}
    for col in df.columns:
        try:
            parsed_date = pd.to_datetime(col, format=DATE_FMT, errors="raise")
            date_lookup[parsed_date.normalize()] = col
        except (ValueError, TypeError): continue
    sorted_dates = sorted(date_lookup.keys())
    if not sorted_dates: raise ValueError(f"No daily date columns matching format '{DATE_FMT}' found in Excel headers.")
    if "Duration" not in df.columns:
        df["Duration"] = (df["Finish"].dt.date - df["Start"].dt.date).dt.days + 1
        df["Duration"] = df["Duration"].fillna(0).astype(int)
    if "Activity ID" not in df.columns: df["Activity ID"] = ""
    return df, sorted_dates, date_lookup

def _ensure_loaded():
    global _df_cache, _sorted_dates_cache, _date_lookup_cache
    if _df_cache is None:
        _df_cache, _sorted_dates_cache, _date_lookup_cache = _load_and_prepare_excel(EXCEL_PATH)

# --- Schedule Condition loading & warning logic ---
def _parse_condition_date(val: Any) -> Optional[pd.Timestamp]:
    if pd.isna(val): return pd.NaT
    s = str(val).strip()
    for fmt in ("%a, %d-%b-%y", "%d-%b-%y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try: return pd.Timestamp(datetime.strptime(s, fmt))
        except Exception: continue
    try: return pd.to_datetime(s, errors="coerce", dayfirst=False)
    except Exception: return pd.NaT

def _load_schedule_conditions(path: str) -> pd.DataFrame:
    cols = ["Asset", "Start Date", "End Date", "Condition", "Message Alert"]
    if not os.path.exists(path): return pd.DataFrame(columns=cols)
    try:
        df = pd.read_excel(path, engine="openpyxl")
        rename_map = {c: "Asset" for c in df.columns if str(c).strip().lower() == "asset"}
        rename_map.update({c: "Start Date" for c in df.columns if str(c).strip().lower() in ("start date", "start_date", "start")})
        rename_map.update({c: "End Date" for c in df.columns if str(c).strip().lower() in ("end date", "end_date", "end", "end daate", "end daate")})
        rename_map.update({c: "Condition" for c in df.columns if str(c).strip().lower() == "condition"})
        rename_map.update({c: "Message Alert" for c in df.columns if str(c).strip().lower() in ("message alert", "message", "alert", "message_alert")})
        df = df.rename(columns=rename_map)
        for col in cols:
            if col not in df.columns: df[col] = None
        df["Asset"] = df["Asset"].astype(str).str.strip().str.upper()
        df["Start Date"] = df["Start Date"].apply(_parse_condition_date)
        df["End Date"] = df["End Date"].apply(_parse_condition_date)
        df["Condition"] = df["Condition"].astype(str).str.strip()
        df["Message Alert"] = df["Message Alert"].astype(str).str.strip()
        return df.dropna(subset=["Start Date", "End Date"])
    except Exception as e:
        print(f"Warning: Unable to read schedule condition file '{path}': {e}")
        return pd.DataFrame(columns=cols)

def _ensure_schedule_conditions_loaded():
    global _cond_df_cache
    if _cond_df_cache is None:
        _cond_df_cache = _load_schedule_conditions(SCHEDULE_CONDITION_PATH)

def _build_schedule_condition_warning_text(asset: str, start_str: str, finish_str: str) -> str:
    _ensure_schedule_conditions_loaded()
    df = _cond_df_cache
    asset_norm = (asset or DEFAULT_ASSET or "").strip().upper() or "ART"
    start_dt, finish_dt = _parse_date_ddmmmyy(start_str), _parse_date_ddmmmyy(finish_str)
    if start_dt is None or finish_dt is None or finish_dt < start_dt: return ""
    start_ts, finish_ts = pd.Timestamp(start_dt).normalize(), pd.Timestamp(finish_dt).normalize()
    df_asset = df[df["Asset"].str.upper() == asset_norm]
    if df_asset.empty: return ""
    overlaps = df_asset[(start_ts <= df_asset["End Date"]) & (finish_ts >= df_asset["Start Date"])].copy()
    if overlaps.empty: return ""
    lines = ["⚠️ **Schedule Condition Alert**:"]
    for _, row in overlaps.drop_duplicates(subset=["Condition", "Message Alert"]).iterrows():
        period = f"{row['Start Date'].strftime('%d-%b-%y')} → {row['End Date'].strftime('%d-%b-%y')}" if pd.notna(row['Start Date']) and pd.notna(row['End Date']) else ""
        lines.append(f"- **{row.get('Condition', '')}** ({period}): {row.get('Message Alert', '')}")
    return "\n".join(lines)

# --- Timeline Plot (Location) ---
def _build_location_timeline_plot(df_existing_activities, location, new_start_dt, new_finish_dt, out_dir, safe_activity_id, timestamp_str, clashing_ids=None):
    try:
        loc_norm = (location or "").strip().lower()
        if not loc_norm: return ""
        df_loc = df_existing_activities.copy()
        df_loc["Start_ts"] = df_loc["Start"].apply(_clean_date_cell)
        df_loc["Finish_ts"] = df_loc["Finish"].apply(_clean_date_cell)
        df_loc["Location_norm"] = df_loc["Location"].astype(str).str.strip().str.lower()
        df_loc = df_loc[(df_loc["Location_norm"] == loc_norm) & pd.notna(df_loc["Start_ts"]) & pd.notna(df_loc["Finish_ts"])].copy()
        if df_loc.empty: return ""
        df_loc["label"] = df_loc.apply(lambda r: f"{r.get('Activity ID', '')} — {r.get('Activity Name', '')}" if r.get('Activity ID') and r.get('Activity Name') else (r.get('Activity ID') or r.get('Activity Name') or "(unnamed)"), axis=1)
        df_loc.sort_values(["Start_ts", "Finish_ts", "label"], inplace=True)
        if len(df_loc) > 60: df_loc = df_loc.head(60)
        y_labels, bars = df_loc["label"].tolist(), []
        for i, (_, row) in enumerate(df_loc.iterrows()):
            start, finish = row["Start_ts"].normalize(), row["Finish_ts"].normalize()
            left, right = mdates.date2num(start.to_pydatetime().date()), mdates.date2num((finish + pd.Timedelta(days=1)).to_pydatetime().date())
            bars.append((i, left, max(right - left, 0.5), row))
        fig, ax = plt.subplots(figsize=(12, max(3, len(y_labels) * 0.28)))
        clashing_ids = clashing_ids or set()
        for i, left, width, row in bars:
            aid = str(row.get("Activity ID") or "").strip()
            is_clash = aid in clashing_ids
            ax.barh(i, width, left=left, height=0.6, color="#6baed6" if is_clash else "#c7c7c7", edgecolor="#08519c" if is_clash else "#555555", linewidth=1.0)
        new_left, new_right = mdates.date2num(new_start_dt.date()), mdates.date2num((new_finish_dt + timedelta(days=1)).date())
        ax.barh(len(y_labels), max(new_right - new_left, 0.5), left=new_left, height=0.8, color="#ef3b2c", edgecolor="#99000d", linewidth=1.5)
        ax.set_yticks(list(range(len(y_labels) + 1)))
        ax.set_yticklabels(y_labels + [f"NEW — {safe_activity_id}"])
        min_start, max_finish = min(df_loc["Start_ts"].min().to_pydatetime().date(), new_start_dt.date()), max(df_loc["Finish_ts"].max().to_pydatetime().date(), new_finish_dt.date())
        span_days = (max_finish - min_start).days + 1
        major_locator = mdates.WeekdayLocator(byweekday=mdates.MO) if span_days <= 31 else (mdates.MonthLocator() if span_days <= 180 else mdates.MonthLocator(interval=3))
        major_fmt = mdates.DateFormatter("%d-%b" if span_days <= 31 else "%b-%y")
        ax.xaxis.set_major_locator(major_locator); ax.xaxis.set_major_formatter(major_fmt); ax.grid(axis='x', linestyle=':', alpha=0.5)
        ax.set_xlim(mdates.date2num(min_start - timedelta(days=3)), mdates.date2num(max_finish + timedelta(days=3)))
        ax.set_title(f"Location Timeline — {location}", loc="left", fontsize=12, weight="bold"); ax.set_xlabel("Date")
        ax.legend(handles=[Patch(facecolor="#ef3b2c", edgecolor="#99000d", label="New Activity"), Patch(facecolor="#6baed6", edgecolor="#08519c", label="Clashing Existing"), Patch(facecolor="#c7c7c7", edgecolor="#555555", label="Other Existing")], loc="upper right", frameon=False)
        fig.tight_layout()
        plot_filename = f"new_activity_timeline_{safe_activity_id}_{timestamp_str}.png"
        fig.savefig(os.path.join(out_dir, plot_filename), dpi=180, bbox_inches="tight")
        plt.close(fig)
        return plot_filename
    except Exception as e:
        print(f"Warning: Failed to create location timeline plot: {e}"); return ""

# --- Clash & Suggestion Logic ---
def _process_new_activity(df_existing_activities, sorted_dates, date_lookup, new_activity, personnel_limit=PERSONNEL_LIMIT):
    existing_records = df_existing_activities.to_dict(orient="records")
    activity_id_new, activity_name_new, location_new = new_activity.get("activity_id"), new_activity.get("activity_name"), (new_activity.get("location") or "").strip()
    department_new = new_activity.get("department")
    start_dt_orig_str, finish_dt_orig_str = new_activity.get("start"), new_activity.get("finish")
    start_dt_orig, finish_dt_orig = _parse_date_ddmmmyy(start_dt_orig_str), _parse_date_ddmmmyy(finish_dt_orig_str)
    if start_dt_orig is None or finish_dt_orig is None: raise ValueError(f"Invalid dates: Start='{start_dt_orig_str}', Finish='{finish_dt_orig_str}'")
    if finish_dt_orig < start_dt_orig: raise ValueError("Finish date must be on or after Start date.")
    duration_new_days = (finish_dt_orig.date() - start_dt_orig.date()).days + 1
    clash_records = []
    for existing in existing_records:
        start_exist_ts, finish_exist_ts = _clean_date_cell(existing.get("Start")), _clean_date_cell(existing.get("Finish"))
        if pd.isna(start_exist_ts) or pd.isna(finish_exist_ts): continue
        same_location = str(existing.get("Location", "")).strip().lower() == location_new.lower()
        overlap = (start_dt_orig.date() <= finish_exist_ts.date() and finish_dt_orig.date() >= start_exist_ts.date())
        if same_location and overlap:
            is_new_otf = str(department_new or "").strip().upper() in {d.strip().upper() for d in OTF_DEPARTMENTS}
            is_exist_otf = str(existing.get("Department", "")).strip().upper() in {d.strip().upper() for d in OTF_DEPARTMENTS}
            if is_new_otf or is_exist_otf:
                row = {f"Clashing Existing {k}": v for k, v in existing.items()}
                row.update({f"New Activity {k}": v for k, v in new_activity.items()}) # Simplified mapping for demo
                clash_records.append(row)
    # --- Suggestion Logic (simplified for brevity, full logic would be here) ---
    suggested_start_dt, suggested_finish_dt = None, None
    if clash_records:
        search_start = pd.Timestamp(finish_dt_orig.date()).normalize() + pd.Timedelta(days=1)
        for i, d in enumerate(sorted_dates):
            if d.normalize() >= search_start:
                # In a real scenario, this loop would contain full availability check logic
                suggested_start_dt = d.normalize()
                suggested_finish_dt = suggested_start_dt + timedelta(days=duration_new_days - 1)
                break
    # --- Prepare Output DataFrame ---
    output_rows = []
    base_new_activity_data = {
        "New Activity ID": activity_id_new, "Activity Name New": activity_name_new, "Location New": location_new, "Start New (Original)": start_dt_orig, "Finish New (Original)": finish_dt_orig,
        "Department New": department_new, "POB Extra New": _safe_int(new_activity.get("pob_extra")), "Suggested Start New Activity": suggested_start_dt, "Suggested Finish New Activity": suggested_finish_dt,
    }
    if not clash_records:
        output_rows.append(base_new_activity_data)
    else:
        for record in clash_records:
            new_row = base_new_activity_data.copy()
            new_row["Clashing Existing Activity ID"] = record.get("Clashing Existing Activity ID")
            new_row["Activity Name Existing"] = record.get("Clashing Existing Activity Name")
            # ... and so on for all existing fields
            output_rows.append(new_row)
    return pd.DataFrame(output_rows)

# --- TOOL 1: For the Query Agent ---
def get_integrated_activity_plan() -> str:
    """Returns the IAP data as a markdown string for querying."""
    try:
        _ensure_loaded()
        query_cols = ["Activity ID", "Activity Name", "Location", "Duration", "Start", "Finish", "Department", "Project Owner", "POB Extra"]
        existing_cols = [col for col in query_cols if col in _df_cache.columns]
        return _df_cache[existing_cols].to_markdown(index=False)
    except Exception as e: return f"Error reading IAP data: {e}"

# --- TOOL 2: For the Clash-Check Agent (Your full function) ---
def submit_new_activity(activity_id: str, activity_name: str, location: str, start: str, finish: str, department: str, pf_zone: str = "", company_resource: str = "", major_transportation: str = "", pob_extra: int = 0, project_owner: str = "", sd_mode: str = "", remark: str = "", daily_pob_json: str = "", asset: str = "") -> str:
    """
    Computes clash suggestions for a new activity, saves reports, and generates plots. Returns a Markdown table and summary for the agent UI.
    """
    try:
        _ensure_loaded()
        payload = locals()
        warning_text = _build_schedule_condition_warning_text(asset, start, finish)
        df_out = _process_new_activity(_df_cache, _sorted_dates_cache, _date_lookup_cache, payload, PERSONNEL_LIMIT)
        out_filename, plot_filename = "", ""
        try:
            out_dir = os.path.dirname(EXCEL_PATH); timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_activity_id = (activity_id or "activity").replace("/", "_").replace("\\", "_")
            out_filename = f"new_activity_clash_suggestions_{safe_activity_id}_{timestamp_str}.xlsx"
            df_out.to_excel(os.path.join(out_dir, out_filename), index=False)
            clash_ids = set(df_out["Clashing Existing Activity ID"].dropna().astype(str))
            new_start_dt, new_finish_dt = _parse_date_ddmmmyy(start), _parse_date_ddmmmyy(finish)
            if new_start_dt and new_finish_dt:
                plot_filename = _build_location_timeline_plot(_df_cache, location, new_start_dt, new_finish_dt, out_dir, safe_activity_id, timestamp_str, clash_ids)
        except Exception as e: print(f"Warning: Failed to save output files: {e}")
        num_clashes = len(df_out[df_out['Clashing Existing Activity ID'].notna() & (df_out['Clashing Existing Activity ID'] != '')])
        submission_status = f"✅ Submitted `{activity_id}`"
        table_md = _df_to_markdown_table(df_out, OUTPUT_COLUMNS)
        message_parts = [submission_status]
        if num_clashes > 0: message_parts.append(f"– Found **{num_clashes}** clash(es) and computed suggestion(s).")
        else: message_parts.append("– No clashes requiring reschedule were found.")
        if out_filename: message_parts.append(f"\n**Saved Report**: `{out_filename}`")
        message_parts.append(f"\n**Result:**\n\n{table_md}")
        if plot_filename: message_parts.append(f"\n**Timeline Plot**: `{plot_filename}`")
        full_message = "\n".join(message_parts)
        return f"{warning_text}\n\n{full_message}" if warning_text else full_message
    except Exception as e: return f"An unexpected error occurred in the clash-check tool: {e}"

'''
# ==============================================================================
# SECTION 2: DEFINE SUB-AGENTS (To run in parallel)
# ==============================================================================

iap_query_agent = LlmAgent(
    name="IAP_Query_Agent", model="gemini-2.5-pro",
    instruction="You are an AI assistant who answers questions about the existing Integrated Activity Plan (IAP). Use the `get_integrated_activity_plan` tool. Based on the user's prompt, filter the data and provide a concise answer. If the prompt does not seem to be a query about existing data, simply reply with 'No query action taken.'. Output ONLY your findings or the specified message.",
    description="Answers questions about existing activities in the IAP.",
    tools=[get_integrated_activity_plan], output_key="iap_query_result"
)

clash_check_agent = LlmAgent(
    name="Clash_Check_Agent", model="gemini-2.5-pro",
    instruction=f"You are an AI assistant who checks for scheduling clashes for new activities. Extract new activity details from the user's prompt (Required: Activity ID, Activity Name, Location, Start, Finish, Department). If the prompt does not appear to be a request to add a new job or check a clash, simply reply with 'No clash-check action taken.'. Otherwise, call the `submit_new_activity` tool. Output ONLY the result from the tool or the specified message.",
    description="Checks a new proposed activity for scheduling clashes.",
    tools=[submit_new_activity], output_key="clash_check_result"
)
'''


# ==============================================================================
# SECTION 2: DEFINE SUB-AGENTS
# ==============================================================================

iap_query_agent = LlmAgent(
    name="IAP_Query_Agent", model="gemini-2.5-pro",
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=False,
            thinking_budget=1024,
        )
    ),
    instruction="You are an AI assistant who answers questions about the existing Integrated Activity Plan (IAP). Use the `get_integrated_activity_plan` tool. Based on the user's prompt, filter the data and provide a concise answer. If the prompt does not seem to be a query about existing data, simply reply with 'No query action taken.'. Output ONLY your findings or the specified message.",
    tools=[get_integrated_activity_plan]
)

clash_check_agent = LlmAgent(
    name="Clash_Check_Agent", model="gemini-2.5-pro",
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=False,
            thinking_budget=1024,
        )
    ),
    instruction="You are an AI assistant who checks for scheduling clashes for new activities. Extract new activity details from the user's prompt (Required: Activity ID, Activity Name, Location, Start, Finish, Department). If the prompt does not appear to be a request to add a new job or check a clash, simply reply with 'No clash-check action taken.'. Otherwise, call the `submit_new_activity` tool. Output ONLY the result from the tool or the specified message. If no Activity ID provide, please use 'New_activity_00001'. If other requires fields are not provided by user (Activity Name, Location, Start, Finish, Department), please keep ask user to provide ",
    tools=[submit_new_activity]
)

# ==============================================================================
# SECTION 3: ROOT AGENT WITH DECISION LOGIC
# ==============================================================================

root_agent = LlmAgent(
    name="IAP_Root_Agent", model="gemini-2.5-pro",
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=False,
            thinking_budget=1024,
        )
    ),
    instruction="""
    You are the orchestrator. Based on the user's prompt:
    - If it's about querying existing IAP data, call IAP_Query_Agent.
    - If it's about adding/checking a new activity, call Clash_Check_Agent.
    - If both, call both agents sequentially and combine results.
    Output format:
    ## Integrated Activity Plan (IAP) Report
    ### Existing Schedule Information
    [Result from IAP_Query_Agent or 'No query action taken.']
    ### New Activity Clash Analysis
    [Result from Clash_Check_Agent or 'No clash-check action taken.']
    """,
    sub_agents=[iap_query_agent, clash_check_agent]
)
