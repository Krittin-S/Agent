import os
import json
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timedelta
import pandas as pd
from google.adk.agents import LlmAgent
from google.adk.planners import BuiltInPlanner
from google.genai.types import ThinkingConfig  # GenerateContentConfig not needed

# === New imports for plotting ===
import matplotlib
matplotlib.use("Agg")  # headless-safe for servers/agents
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

# =========================
# Configuration (Dynamic Paths)
# =========================
# Handle both script and interactive environments (e.g., Jupyter)
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()  # Fallback for notebooks or interactive sessions

# Default working folder is the script (or CWD) folder
DEFAULT_FOLDER = BASE_DIR

# Conventional 'data' subfolder next to the script
DATA_FOLDER = os.path.join(BASE_DIR, "data")

DATE_FMT = "%d-%b-%y"  # e.g., "01-Aug-25"
PERSONNEL_LIMIT = int(os.getenv("PERSONNEL_LIMIT", "200"))
OTF_DEPARTMENTS = set(os.getenv("OTF_DEPARTMENTS", "OTF-D,OTF-R,OTF-W").split(","))

# Schedule Condition configuration (defaults to ./data/Schedule Condition.xlsx)
SCHEDULE_CONDITION_PATH = os.getenv(
    "SCHEDULE_CONDITION_PATH",
    os.path.join(DATA_FOLDER, "Schedule Condition.xlsx")
)
DEFAULT_ASSET = os.getenv("DEFAULT_ASSET", "ART").strip().upper()

# The exact output schema you requested
OUTPUT_COLUMNS = [
    "New Activity ID",
    "Activity Name New", "Location New", "PF Zone New", "Duration New",
    "Start New (Original)", "Finish New (Original)",
    "Company/Resource New", "Department New", "Major Transportation New",
    "POB Extra New", "Project Owner New", "SD Mode New", "Remark New",
    "Suggested Start New Activity", "Suggested Finish New Activity",
    "Clashing Existing Activity ID",
    "Activity Name Existing", "Location Existing", "PF Zone Existing",
    "Duration Existing", "Start Existing", "Finish Existing",
    "Company/Resource Existing", "Department Existing",
    "Major Transportation Existing", "POB Extra Existing",
    "Project Owner Existing", "SD Mode Existing"
]

def _find_excel_file() -> str:
    """
    Find the main ART IAP Excel file path:
      1) If ART_IAP_EXCEL_PATH env var is set and exists, use it.
      2) Else, recursively scan DEFAULT_FOLDER and DATA_FOLDER for an .xlsx
         whose filename contains 'ART IAP' (case-insensitive).
    """
    env_path = os.getenv("ART_IAP_EXCEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path

    # Helper: recursive search
    def _search(root: str) -> Optional[str]:
        if not root or not os.path.isdir(root):
            return None
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if fname.lower().endswith(".xlsx") and "art iap" in fname.lower():
                    return os.path.join(dirpath, fname)
        return None

    # Try script/CWD folder
    found = _search(DEFAULT_FOLDER)
    if found:
        return found

    # Try ./data folder
    found = _search(DATA_FOLDER)
    if found:
        return found

    raise FileNotFoundError(
        "Could not locate the ART IAP Excel file.\n"
        "- Set environment variable ART_IAP_EXCEL_PATH to the full file path, OR\n"
        f"- Place an .xlsx file containing 'ART IAP' in '{DEFAULT_FOLDER}' or '{DATA_FOLDER}'."
    )

EXCEL_PATH = _find_excel_file()

# =========================
# Helpers
# =========================
def _safe_int(val, default: int = 0) -> int:
    """Safely convert a value to int; treats None/NaN/''/'nan'/'null' as default."""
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
            if s == "" or s.lower() in ("nan", "none", "null", "not required pob"):
                return default
            s = s.replace(",", "")
            try:
                return int(float(s))
            except ValueError:
                return default
        return int(val)
    except Exception:
        return default

def _clean_date_cell(val: Any) -> pd.Timestamp:
    """Clean and coerce date-like cells to pandas Timestamp (or NaT)."""
    if isinstance(val, str):
        s = val.replace("*", "").strip()
        try:
            # Try parsing with the specific format first
            return pd.to_datetime(datetime.strptime(s, DATE_FMT))
        except ValueError:
            # If it fails, try more general parsing
            try:
                return pd.to_datetime(s, errors="coerce")
            except Exception:
                return pd.NaT
    return pd.to_datetime(val, errors="coerce")

def _parse_date_ddmmmyy(s: str) -> Optional[datetime]:
    """Parse dd-MMM-yy or ISO input into a Python datetime. Returns None if parsing fails."""
    if not s:
        return None
    s = str(s).strip().replace("*", "")
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        try:
            return datetime.fromisoformat(s)
        except ValueError:
            return None

def _fmt_cell(v: Any) -> str:
    """Format cells for markdown table (timestamps -> 'YYYY-MM-DD HH:MM:SS')."""
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(v) else ""
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if v is None:
        return ""
    if isinstance(v, float) and pd.isna(v):
        return ""
    return str(v)

def _df_to_markdown_table(df: pd.DataFrame, columns: List[str]) -> str:
    """Render a simple Markdown table for the agent UI."""
    for col in columns:
        if col not in df.columns:
            df[col] = ""
    df = df[columns].copy()

    for col in columns:
        if df[col].dtype == "object" or pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].apply(_fmt_cell)
        else:
            df[col] = df[col].astype(str)

    header = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = [row[c] for c in columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)

# =========================
# Excel loading & caching
# =========================
_df_cache: Optional[pd.DataFrame] = None
_sorted_dates_cache: Optional[List[pd.Timestamp]] = None
_date_lookup_cache: Optional[Dict[pd.Timestamp, str]] = None

# Schedule condition cache
_cond_df_cache: Optional[pd.DataFrame] = None

def _load_and_prepare_excel(path: str) -> Tuple[pd.DataFrame, List[pd.Timestamp], Dict[pd.Timestamp, str]]:
    """Load Excel, coerce Start/Finish, detect date columns."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Excel file not found: {path}")

    try:
        df = pd.read_excel(path, engine="openpyxl")
    except FileNotFoundError:
        raise FileNotFoundError(f"Could not read Excel file: {path}. Please ensure it exists and is not open by another process.")
    except Exception as e:
        raise RuntimeError(f"Error reading Excel file {path}: {e}")

    if "Start" not in df.columns or "Finish" not in df.columns:
        raise ValueError("Excel must contain 'Start' and 'Finish' columns.")

    df["Start"] = df["Start"].apply(_clean_date_cell)
    df["Finish"] = df["Finish"].apply(_clean_date_cell)

    date_lookup: Dict[pd.Timestamp, str] = {}
    for col in df.columns:
        try:
            parsed_date = pd.to_datetime(col, format=DATE_FMT, errors="raise")
            normalized_date = parsed_date.normalize()
            date_lookup[normalized_date] = col
        except (ValueError, TypeError):
            continue

    sorted_dates = sorted(date_lookup.keys())

    if not sorted_dates:
        raise ValueError(f"No daily date columns (matching format '{DATE_FMT}') found in Excel headers.")

    if "Duration" not in df.columns:
        df["Duration"] = (df["Finish"].dt.date - df["Start"].dt.date).dt.days + 1
        df["Duration"] = df["Duration"].fillna(0).astype(int)

    if "Activity ID" not in df.columns:
        df["Activity ID"] = ""

    return df, sorted_dates, date_lookup

def _ensure_loaded():
    """Load Excel and caches once."""
    global _df_cache, _sorted_dates_cache, _date_lookup_cache
    if _df_cache is None:
        df, sorted_dates, date_lookup = _load_and_prepare_excel(EXCEL_PATH)
        _df_cache, _sorted_dates_cache, _date_lookup_cache = df, sorted_dates, date_lookup

# =========================
# Schedule Condition loading & warning logic
# =========================
def _parse_condition_date(val: Any) -> Optional[pd.Timestamp]:
    """
    Parse condition dates that may look like 'Wed, 01-Oct-25' or '01-Oct-25'.
    Returns pd.Timestamp or NaT.
    """
    if pd.isna(val):
        return pd.NaT
    s = str(val).strip()
    # Try common formats
    for fmt in ("%a, %d-%b-%y", "%d-%b-%y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return pd.Timestamp(datetime.strptime(s, fmt))
        except Exception:
            continue
    # Fallback to pandas' parser
    try:
        return pd.to_datetime(s, errors="coerce", dayfirst=False)
    except Exception:
        return pd.NaT

def _load_schedule_conditions(path: str) -> pd.DataFrame:
    """
    Load and normalize the Schedule Condition file.
    Expected columns (case-insensitive): Asset, Start Date, End Date (or 'End Daate'), Condition, Message Alert.
    """
    if not os.path.exists(path):
        # If not present, return empty DataFrame with expected columns
        cols = ["Asset", "Start Date", "End Date", "Condition", "Message Alert"]
        return pd.DataFrame(columns=cols)

    try:
        df = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        # On any read error, return empty
        print(f"Warning: Unable to read schedule condition file '{path}': {e}")
        cols = ["Asset", "Start Date", "End Date", "Condition", "Message Alert"]
        return pd.DataFrame(columns=cols)

    # Standardize columns (strip, casefold) and handle 'End Daate' typo
    rename_map = {}
    for c in df.columns:
        key = str(c).strip().lower()
        if key == "asset":
            rename_map[c] = "Asset"
        elif key in ("start date", "start_date", "start"):
            rename_map[c] = "Start Date"
        elif key in ("end date", "end_date", "end", "end daate", "end  daate"):
            rename_map[c] = "End Date"
        elif key in ("condition",):
            rename_map[c] = "Condition"
        elif key in ("message alert", "message", "alert", "message_alert"):
            rename_map[c] = "Message Alert"

    df = df.rename(columns=rename_map)

    # Ensure required columns exist
    for col in ["Asset", "Start Date", "End Date", "Condition", "Message Alert"]:
        if col not in df.columns:
            df[col] = None

    # Normalize types
    df["Asset"] = df["Asset"].astype(str).str.strip().str.upper()
    df["Start Date"] = df["Start Date"].apply(_parse_condition_date)
    df["End Date"] = df["End Date"].apply(_parse_condition_date)
    df["Condition"] = df["Condition"].astype(str).str.strip()
    df["Message Alert"] = df["Message Alert"].astype(str).str.strip()

    # Drop rows with invalid date range
    df = df[(pd.notna(df["Start Date"])) & (pd.notna(df["End Date"]))]

    return df

def _ensure_schedule_conditions_loaded():
    """Load schedule conditions into cache once."""
    global _cond_df_cache
    if _cond_df_cache is None:
        _cond_df_cache = _load_schedule_conditions(SCHEDULE_CONDITION_PATH)

def _build_schedule_condition_warning_text(asset: str, start_str: str, finish_str: str) -> str:
    """
    Build a warning string if the new activity overlaps with any schedule condition for the given asset.
    """
    _ensure_schedule_conditions_loaded()
    df = _cond_df_cache

    asset_norm = (asset or DEFAULT_ASSET or "").strip().upper() or "ART"

    # Parse new activity dates
    start_dt = _parse_date_ddmmmyy(start_str)
    finish_dt = _parse_date_ddmmmyy(finish_str)
    if start_dt is None or finish_dt is None:
        return ""  # Can't evaluate warnings without valid dates
    start_ts = pd.Timestamp(start_dt).normalize()
    finish_ts = pd.Timestamp(finish_dt).normalize()

    if finish_ts < start_ts:
        # Invalid range; let the main validator raise; no warning text here
        return ""

    # Filter by asset
    df_asset = df[df["Asset"].str.upper() == asset_norm]
    if df_asset.empty:
        return ""  # No conditions for this asset

    # Overlap rule: new_start <= cond_end AND new_finish >= cond_start
    overlaps = df_asset[
        (start_ts <= df_asset["End Date"]) & (finish_ts >= df_asset["Start Date"])
    ].copy()

    if overlaps.empty:
        return ""

    # Compose warning lines
    lines = ["⚠️ **Schedule Condition Alert**:"]
    # Deduplicate identical (Condition, Message Alert) combos
    seen = set()
    for _, row in overlaps.iterrows():
        cond = str(row.get("Condition", "")).strip()
        msg = str(row.get("Message Alert", "")).strip()
        cond_key = (cond, msg)
        if cond_key in seen:
            continue
        seen.add(cond_key)

        # Include condition period for context
        cond_start = row["Start Date"]
        cond_end = row["End Date"]
        period = f"{cond_start.strftime('%d-%b-%y')} → {cond_end.strftime('%d-%b-%y')}" if pd.notna(cond_start) and pd.notna(cond_end) else ""
        if period:
            lines.append(f"- **{cond}** ({period}): {msg}")
        else:
            lines.append(f"- **{cond}**: {msg}")

    return "\n".join(lines)

# =========================
# Timeline Plot (Location) — NEW
# =========================
def _build_location_timeline_plot(
    df_existing_activities: pd.DataFrame,
    location: str,
    new_start_dt: datetime,
    new_finish_dt: datetime,
    out_dir: str,
    safe_activity_id: str,
    timestamp_str: str,
    clashing_ids: Optional[set] = None
) -> str:
    """
    Create a horizontal timeline (Gantt-like) chart of all activities at `location`.
    - Existing activities at the location are shown in gray.
    - Clashing existing activities (if any) are highlighted in blue.
    - The NEW activity is highlighted in red, added as an extra row at the end.

    Returns the PNG filename (not full path) if saved successfully; otherwise "".
    """
    try:
        loc_norm = (location or "").strip().lower()
        if not loc_norm:
            return ""

        # Normalize/clean dates on a copy
        df_loc = df_existing_activities.copy()
        df_loc["Start_ts"] = df_loc["Start"].apply(_clean_date_cell)
        df_loc["Finish_ts"] = df_loc["Finish"].apply(_clean_date_cell)
        df_loc["Location_norm"] = df_loc["Location"].astype(str).str.strip().str.lower()

        # Keep only valid rows at the same location
        df_loc = df_loc[
            (df_loc["Location_norm"] == loc_norm) &
            (pd.notna(df_loc["Start_ts"])) &
            (pd.notna(df_loc["Finish_ts"]))
        ].copy()

        if df_loc.empty:
            return ""

        # Labels: "Activity ID — Activity Name"
        def _row_label(row):
            aid = str(row.get("Activity ID") or "").strip()
            aname = str(row.get("Activity Name") or "").strip()
            if aid and aname:
                return f"{aid} — {aname}"
            return aid or aname or "(unnamed)"

        df_loc["label"] = df_loc.apply(_row_label, axis=1)

        # Sort and limit to avoid overly tall plots
        df_loc.sort_values(["Start_ts", "Finish_ts", "label"], inplace=True)
        if len(df_loc) > 60:
            df_loc = df_loc.head(60)

        y_labels = df_loc["label"].tolist()
        y_pos = list(range(len(y_labels)))

        # Prepare bar specs for existing activities
        bars = []
        for i, (_, row) in enumerate(df_loc.iterrows()):
            start = row["Start_ts"].normalize()
            finish = row["Finish_ts"].normalize()
            left = mdates.date2num(start.to_pydatetime().date())
            right = mdates.date2num((finish + pd.Timedelta(days=1)).to_pydatetime().date())  # inclusive
            width = max(right - left, 0.5)
            bars.append((i, left, width, row))

        # Build figure
        fig, ax = plt.subplots(figsize=(12, max(3, len(y_labels) * 0.28)))

        # Existing bars (gray by default, blue if clashing)
        clashing_ids = clashing_ids or set()
        for i, left, width, row in bars:
            aid = str(row.get("Activity ID") or "").strip()
            is_clash = aid in clashing_ids
            face = "#6baed6" if is_clash else "#c7c7c7"   # blue vs gray
            edge = "#08519c" if is_clash else "#555555"
            ax.barh(i, width, left=left, height=0.6, color=face, edgecolor=edge, linewidth=1.0)

        # NEW activity row appended at end
        y_new = len(y_labels)
        new_label = f"NEW — {safe_activity_id}"
        new_left = mdates.date2num(new_start_dt.date())
        new_right = mdates.date2num((new_finish_dt + timedelta(days=1)).date())
        new_width = max(new_right - new_left, 0.5)
        ax.barh(y_new, new_width, left=new_left, height=0.8, color="#ef3b2c", edgecolor="#99000d", linewidth=1.5)

        # Y labels including new row
        ax.set_yticks(list(range(len(y_labels) + 1)))
        ax.set_yticklabels(y_labels + [new_label])

        # Span & tick formatting
        min_start = min(df_loc["Start_ts"].min().to_pydatetime().date(), new_start_dt.date())
        max_finish = max(df_loc["Finish_ts"].max().to_pydatetime().date(), new_finish_dt.date())
        span_days = (max_finish - min_start).days + 1

        if span_days <= 31:
            major_locator = mdates.WeekdayLocator(byweekday=mdates.MO)
            major_fmt = mdates.DateFormatter("%d-%b")
        elif span_days <= 180:
            major_locator = mdates.MonthLocator()
            major_fmt = mdates.DateFormatter("%b-%y")
        else:
            major_locator = mdates.MonthLocator(interval=3)
            major_fmt = mdates.DateFormatter("%b-%y")

        ax.xaxis.set_major_locator(major_locator)
        ax.xaxis.set_major_formatter(major_fmt)
        ax.grid(axis='x', linestyle=':', alpha=0.5)

        # Nice margins
        xmin = mdates.date2num(min_start - timedelta(days=3))
        xmax = mdates.date2num(max_finish + timedelta(days=3))
        ax.set_xlim(xmin, xmax)

        ax.set_title(f"Location Timeline — {location}", loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("Date")

        # Legend
        handles = [
            Patch(facecolor="#ef3b2c", edgecolor="#99000d", label="New Activity"),
            Patch(facecolor="#6baed6", edgecolor="#08519c", label="Clashing Existing"),
            Patch(facecolor="#c7c7c7", edgecolor="#555555", label="Other Existing"),
        ]
        ax.legend(handles=handles, loc="upper right", frameon=False)

        fig.tight_layout()
        plot_filename = f"new_activity_timeline_{safe_activity_id}_{timestamp_str}.png"
        plot_path = os.path.join(out_dir, plot_filename)
        fig.savefig(plot_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        return plot_filename
    except Exception as e:
        print(f"Warning: Failed to create location timeline plot: {e}")
        return ""

# =========================
# Clash & Suggestion Logic
# =========================
def _process_new_activity(
    df_existing_activities: pd.DataFrame,
    sorted_dates: List[pd.Timestamp],
    date_lookup: Dict[pd.Timestamp, str],
    new_activity: Dict[str, Any],
    personnel_limit: int = PERSONNEL_LIMIT
) -> pd.DataFrame:
    """
    Check for clashes (same location + date overlap) where either side is OTF,
    and propose the next available slot strictly after the original finish date
    that satisfies personnel limit and has no location overlap.
    Returns a DataFrame with OUTPUT_COLUMNS schema.
    """
    existing_records = df_existing_activities.to_dict(orient="records")

    # New activity fields
    activity_id_new = new_activity.get("Activity ID")
    activity_name_new = new_activity.get("Activity Name")
    location_new = (new_activity.get("Location") or "").strip()
    pf_zone_new = new_activity.get("PF Zone")
    company_resource_new = new_activity.get("Company/Resource")
    department_new = new_activity.get("Department")
    major_transportation_new = new_activity.get("Major Transportation")
    pob_extra_new = _safe_int(new_activity.get("POB Extra"), 0)
    project_owner_new = new_activity.get("Project Owner")
    sd_mode_new = new_activity.get("SD Mode")
    remark_new = new_activity.get("Remark")

    start_dt_orig_str = new_activity.get("Start")
    finish_dt_orig_str = new_activity.get("Finish")

    # Parse original start and finish dates
    start_dt_orig = _parse_date_ddmmmyy(start_dt_orig_str)
    finish_dt_orig = _parse_date_ddmmmyy(finish_dt_orig_str)

    if start_dt_orig is None or finish_dt_orig is None:
        raise ValueError(f"Invalid start or finish date provided for new activity: Start='{start_dt_orig_str}', Finish='{finish_dt_orig_str}'")

    if finish_dt_orig < start_dt_orig:
        raise ValueError("Finish date must be on or after Start date for the new activity.")

    # Duration
    duration_new_days = (finish_dt_orig.date() - start_dt_orig.date()).days + 1
    duration_new_label = f"{duration_new_days}d"

    # Daily POB (optional)
    daily_pob_map_new: Dict[pd.Timestamp, int] = {}
    if new_activity.get("Daily POB"):
        for date_str, pob_val in (new_activity["Daily POB"] or {}).items():
            try:
                dt_obj = _parse_date_ddmmmyy(date_str)
                if dt_obj:
                    daily_pob_map_new[pd.Timestamp(dt_obj).normalize()] = _safe_int(pob_val, 0)
            except Exception:
                continue
    # Collect clashes
    clash_records: List[Dict[str, Any]] = []

    for existing in existing_records:
        start_exist_ts = _clean_date_cell(existing.get("Start"))
        finish_exist_ts = _clean_date_cell(existing.get("Finish"))

        if pd.isna(start_exist_ts) or pd.isna(finish_exist_ts):
            continue
        same_location = (str(existing.get("Location", "")).strip().lower() == location_new.lower())

        # Overlap: start_new <= finish_exist AND finish_new >= start_exist
        overlap = (start_dt_orig.date() <= finish_exist_ts.date() and finish_dt_orig.date() >= start_exist_ts.date())

        if not (same_location and overlap):
            continue

        # Clash only if either side is OTF (case-insensitive)
        is_new_otf = str(department_new or "").strip().upper() in {d.strip().upper() for d in OTF_DEPARTMENTS}
        is_exist_otf = str(existing.get("Department", "")).strip().upper() in {d.strip().upper() for d in OTF_DEPARTMENTS}
        if is_new_otf or is_exist_otf:
            duration_exist_days = None
            if pd.notna(start_exist_ts) and pd.notna(finish_exist_ts):
                duration_exist_days = (finish_exist_ts.date() - start_exist_ts.date()).days + 1
            duration_exist_label = f"{duration_exist_days}d" if duration_exist_days is not None else ""

            row = {
                # New Activity Details
                "New Activity ID": activity_id_new,
                "Activity Name New": activity_name_new,
                "Location New": location_new,
                "PF Zone New": pf_zone_new,
                "Duration New": duration_new_label,
                "Start New (Original)": pd.Timestamp(start_dt_orig),
                "Finish New (Original)": pd.Timestamp(finish_dt_orig),
                "Company/Resource New": company_resource_new,
                "Department New": department_new,
                "Major Transportation New": major_transportation_new,
                "POB Extra New": pob_extra_new,
                "Project Owner New": project_owner_new,
                "SD Mode New": sd_mode_new,
                "Remark New": remark_new,

                # Existing Activity Details
                "Clashing Existing Activity ID": existing.get("Activity ID", ""),
                "Activity Name Existing": existing.get("Activity Name", ""),
                "Location Existing": existing.get("Location", ""),
                "PF Zone Existing": existing.get("PF Zone", ""),
                "Duration Existing": duration_exist_label,
                "Start Existing": start_exist_ts,
                "Finish Existing": finish_exist_ts,
                "Company/Resource Existing": existing.get("Company/Resource", ""),
                "Department Existing": existing.get("Department", ""),
                "Major Transportation Existing": existing.get("Major Transportation", ""),
                "POB Extra Existing": _safe_int(existing.get("POB Extra"), 0),
                "Project Owner Existing": existing.get("Project Owner", ""),
                "SD Mode Existing": existing.get("SD Mode", ""),
            }
            clash_records.append(row)

    # --- Suggestion Logic ---
    suggested_start_dt = None
    suggested_finish_dt = None

    # Start searching strictly AFTER the original finish date
    search_start_date_limit = pd.Timestamp(finish_dt_orig.date()).normalize() + pd.Timedelta(days=1)

    potential_start_indices = [i for i, d in enumerate(sorted_dates) if d.normalize() >= search_start_date_limit]

    if potential_start_indices:
        for start_idx in potential_start_indices:
            candidate_start_ts = sorted_dates[start_idx].normalize()
            candidate_end_ts = candidate_start_ts + timedelta(days=duration_new_days - 1)

            if candidate_end_ts.normalize() > sorted_dates[-1].normalize():
                break  # Out of calendar horizon

            # Check location overlap
            slot_has_location_overlap = False
            for existing_activity in existing_records:
                existing_start = _clean_date_cell(existing_activity.get("Start"))
                existing_finish = _clean_date_cell(existing_activity.get("Finish"))
                existing_location = str(existing_activity.get("Location", "")).strip().lower()

                if pd.isna(existing_start) or pd.isna(existing_finish):
                    continue

                if existing_location == location_new.lower():
                    if max(candidate_start_ts.date(), existing_start.date()) <= min(candidate_end_ts.date(), existing_finish.date()):
                        slot_has_location_overlap = True
                        break

            if slot_has_location_overlap:
                continue

            # Check personnel capacity across the slot
            personnel_capacity_ok = True
            for day_offset in range(duration_new_days):
                current_day_ts = (candidate_start_ts + timedelta(days=day_offset)).normalize()

                if current_day_ts not in date_lookup:
                    personnel_capacity_ok = False
                    break

                header_col_for_day = date_lookup[current_day_ts]

                pob_on_this_day = 0
                for existing_activity in existing_records:
                    existing_start = _clean_date_cell(existing_activity.get("Start"))
                    existing_finish = _clean_date_cell(existing_activity.get("Finish"))

                    if pd.notna(existing_start) and pd.notna(existing_finish) and existing_start.date() <= current_day_ts.date() <= existing_finish.date():
                        cell_value = existing_activity.get(header_col_for_day)
                        pob_on_this_day += _safe_int(cell_value, 0)

                pob_new_activity_on_day = daily_pob_map_new.get(current_day_ts, pob_extra_new)

                if (pob_on_this_day + _safe_int(pob_new_activity_on_day, 0)) > personnel_limit:
                    personnel_capacity_ok = False
                    break

            if personnel_capacity_ok:
                suggested_start_dt = candidate_start_ts
                suggested_finish_dt = candidate_end_ts
                break

    # Prepare the output DataFrame
    output_rows = []

    if clash_records:
        for record in clash_records:
            record["Suggested Start New Activity"] = pd.Timestamp(suggested_start_dt) if suggested_start_dt else ""
            record["Suggested Finish New Activity"] = pd.Timestamp(suggested_finish_dt) if suggested_finish_dt else ""
            output_rows.append(record)
    else:
        row_no_clash = {col: "" for col in OUTPUT_COLUMNS}
        row_no_clash.update({
            "New Activity ID": activity_id_new,
            "Activity Name New": activity_name_new,
            "Location New": location_new,
            "PF Zone New": pf_zone_new,
            "Duration New": duration_new_label,
            "Start New (Original)": pd.Timestamp(start_dt_orig),
            "Finish New (Original)": pd.Timestamp(finish_dt_orig),
            "Company/Resource New": company_resource_new,
            "Department New": department_new,
            "Major Transportation New": major_transportation_new,
            "POB Extra New": pob_extra_new,
            "Project Owner New": project_owner_new,
            "SD Mode New": sd_mode_new,
            "Remark New": remark_new,
            "Suggested Start New Activity": "",
            "Suggested Finish New Activity": "",
        })
        output_rows.append(row_no_clash)

    df_out = pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)

    if suggested_start_dt:
        df_out["Suggested Start New Activity"] = pd.Timestamp(suggested_start_dt).strftime("%Y-%m-%d %H:%M:%S")
    else:
        df_out["Suggested Start New Activity"] = ""

    if suggested_finish_dt:
        df_out["Suggested Finish New Activity"] = pd.Timestamp(suggested_finish_dt).strftime("%Y-%m-%d %H:%M:%S")
    else:
        df_out["Suggested Finish New Activity"] = ""

    return df_out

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
    daily_pob_json: str = "",
    asset: str = ""  # optional asset to evaluate schedule conditions (defaults to DEFAULT_ASSET)
) -> str:
    """
    Tool callable by the ADK agent. It computes clash suggestions and saves an Excel output.
    Returns a Markdown table so the result shows clearly in the agent web/chat UI.

    Also prepends a warning section if (asset, start..finish) overlaps schedule conditions from SCHEDULE_CONDITION_PATH.
    """
    _ensure_loaded()

    # Parse daily POB JSON (optional)
    daily_map = None
    if daily_pob_json:
        try:
            parsed = json.loads(daily_pob_json)
            if isinstance(parsed, dict):
                daily_map = {str(k): _safe_int(v, 0) for k, v in parsed.items()}
            else:
                daily_map = {}
        except json.JSONDecodeError:
            daily_map = {}
        except Exception as e:
            print(f"Error processing daily_pob_json: {e}")
            daily_map = {}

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

    # === Build warning text BEFORE computing and showing results ===
    # Use provided asset or fallback to DEFAULT_ASSET
    chosen_asset = (asset or DEFAULT_ASSET or "ART").strip().upper()
    warning_text = _build_schedule_condition_warning_text(chosen_asset, start, finish)

    # Compute suggestions
    try:
        df_out = _process_new_activity(
            _df_cache, _sorted_dates_cache, _date_lookup_cache, payload, PERSONNEL_LIMIT
        )
    except ValueError as ve:
        if warning_text:
            return f"{warning_text}\n\nError processing activity: {ve}"
        return f"Error processing activity: {ve}"
    except Exception as e:
        if warning_text:
            return f"{warning_text}\n\nAn unexpected error occurred: {e}"
        return f"An unexpected error occurred: {e}"

    # Save output Excel next to the main ART IAP Excel (portable)
    out_filename = ""
    plot_filename = ""  # NEW
    try:
        out_dir = os.path.dirname(EXCEL_PATH)
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_activity_id = (activity_id or "activity").replace("/", "_").replace("\\", "_")
        out_filename = f"new_activity_clash_suggestions_{safe_activity_id}_{timestamp_str}.xlsx"
        out_file = os.path.join(out_dir, out_filename)
        df_out.to_excel(out_file, index=False)

        # NEW: Build and save timeline plot for the location, highlighting the new activity
        try:
            # Determine clashing IDs from result (if any)
            try:
                clash_ids = set(
                    str(x).strip()
                    for x in df_out["Clashing Existing Activity ID"].dropna().tolist()
                    if str(x).strip()
                )
            except Exception:
                clash_ids = set()

            # Parse new activity dates
            new_start_dt = _parse_date_ddmmmyy(start)
            new_finish_dt = _parse_date_ddmmmyy(finish)
            if new_start_dt and new_finish_dt:
                plot_filename = _build_location_timeline_plot(
                    _df_cache,
                    location=location,
                    new_start_dt=new_start_dt,
                    new_finish_dt=new_finish_dt,
                    out_dir=out_dir,
                    safe_activity_id=safe_activity_id,
                    timestamp_str=timestamp_str,
                    clashing_ids=clash_ids
                )
        except Exception as pe:
            print(f"Warning: Plot generation failed: {pe}")

    except Exception as e:
        print(f"Warning: Failed to save output Excel file: {e}")
        # Continue execution to return the markdown table

    # Build markdown table for the agent UI
    table_md = _df_to_markdown_table(df_out, OUTPUT_COLUMNS)

    # Prepare user-facing message
    num_clashes = len(df_out[df_out['Clashing Existing Activity ID'] != ''])
    submission_status = f"✅ Submitted `{activity_id}`"

    # NEW: Optional timeline section if plot exists
    timeline_section = ""
    if plot_filename:
        # Embed as Markdown image so agent UIs that support local file rendering will display it
        timeline_section = (
            f"\n\n**Timeline (Location: {location})**\n\n"
            f"{plot_filename}"
        )

    if num_clashes > 0:
        message = (
            f"{submission_status} – Found **{num_clashes}** clash(es) and computed suggestion(s).\n\n"
            f"**Saved**: `{out_filename}`\n\n"
            f"**Result:**\n\n{table_md}"
            f"{timeline_section}"
        )
    else:
        message = (
            f"{submission_status} – No clashes requiring reschedule were found, or no valid suggestion within the calendar horizon.\n\n"
            f"**Saved**: `{out_filename}`\n\n"
            f"**Result (no clashes found):**\n\n{table_md}"
            f"{timeline_section}"
        )

    # Prepend warnings (if any)
    if warning_text:
        return f"{warning_text}\n\n{message}"
    return message

# =========================
# ADK: Planner & Agent wiring
# =========================
planner = BuiltInPlanner(
    thinking_config=ThinkingConfig(include_thoughts=False)
)

root_agent = LlmAgent(
    model="gemini-2.5-pro",
    name="iap_new_activity_agent",
    description="Collects new activity details and checks for clashes, providing rescheduling suggestions.",
    planner=planner,
    instruction=f"""
You help users create a new ART IAP activity and call `submit_new_activity`.

**Required fields**: Activity ID, Activity Name, Location, Start, Finish, Department.
- Dates must use the format 'DD-Mon-YY' (e.g., '01-Aug-25'). If the user provides dates in another format, normalize them to 'DD-Mon-YY' before calling the tool.
- If the user doesn't provide per-day POB information, use the 'POB Extra' value for all days.
- If per-day POB is provided, it must be in a JSON map format: '{{"DD-Mon-YY": POB_Value, ...}}'. Example: '{{"01-Aug-25": 100, "02-Aug-25": 100}}'.

The tool automatically prepends **Schedule Condition** warnings based on:
- Asset (defaults to '{DEFAULT_ASSET}')
- Overlap between the activity's Start/Finish dates and rows in `Schedule Condition.xlsx`.

**CRITICAL: After calling the tool, reply to the user with exactly the tool's returned text.**
The tool already returns the final Markdown table and a summary; do not add any extra commentary or interpretation.
""",
    tools=[submit_new_activity],
)
