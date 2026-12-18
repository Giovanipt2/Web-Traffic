"""Archive inspection and audit helpers (Step 1, questions 1-3).

These functions describe the raw CDSL archive: which files exist, how backup-folder
dates relate to the event timestamps written inside the files, what the supplied
preparation script retained or skipped, and where the hourly coverage has gaps.
The supplied ``cdsl_demo/prepare_data.py`` is reused (imported), never modified.
"""

from __future__ import annotations

import importlib.util
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import pandas as pd

from .config import DATA_DIR, MONITOR_AGENTS, OUTPUT_DIR, PREPARE_SCRIPT, SERVICE, TZ

BACKUP_RE = re.compile(r"^log-(?P<kind>error-)?backup-(?P<stamp>\d{14})$")
STREAM_RE = re.compile(r"-stream$")
MONTH_RE = re.compile(r"^\d{6}$")


# --------------------------------------------------------------------------- #
# Supplied preparation script
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_prepare_module(script: Path = PREPARE_SCRIPT) -> ModuleType:
    """Import the supplied ``prepare_data.py`` as a module without modifying it.

    Args:
        script: Path to the preparation script.

    Returns:
        The imported module, exposing ``prepare`` and its parsing regexes.
    """
    spec = importlib.util.spec_from_file_location("cdsl_prepare_data", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import the preparation script: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_preparation(force: bool = False, data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR) -> bool:
    """Run the supplied preparation on the full archive if its outputs are missing.

    The script is called with this notebook's paths and with ``start_date = end_date = None``
    (full archive), keeping its default services (wp and doktor).

    Args:
        force: Re-run even when all outputs already exist.
        data_dir: Parent ``data/`` folder (input path).
        output_dir: Folder where the CSV outputs are written.

    Returns:
        True if the preparation was executed, False if existing outputs were kept.
    """
    expected = ("months.csv", "audit.csv", "hourly.csv", "daily.csv")
    if not force and all((output_dir / name).exists() for name in expected):
        return False
    load_prepare_module().prepare(data_dir=data_dir, output_dir=output_dir, start_date=None, end_date=None)
    return True


def load_months(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Load the folder inventory ``months.csv`` (one row per expected source folder)."""
    return pd.read_csv(output_dir / "months.csv", dtype={"month": str})


def load_audit(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Load the per-file audit ``audit.csv`` with parsed timestamps.

    Returns:
        Audit table with ``first_event``/``last_event`` as JST timestamps,
        ``backup_time`` parsed from the backup-folder label and a boolean
        ``is_copy`` marking files skipped as identical copies.
    """
    audit = pd.read_csv(output_dir / "audit.csv", dtype={"folder_month": str}, keep_default_na=False)
    for column in ("first_event", "last_event"):
        audit[column] = pd.to_datetime(audit[f"{column}_utc"].replace("", pd.NA), utc=True).dt.tz_convert(TZ)
    audit["backup_time"] = pd.to_datetime(audit["backup_label"].str[-14:], format="%Y%m%d%H%M%S")
    audit["is_copy"] = audit["duplicate_of"].ne("")
    return audit


def load_parse_errors(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """Load ``parse_errors.csv``; return an empty table when no record was rejected."""
    path = output_dir / "parse_errors.csv"
    if not path.exists():
        return pd.DataFrame(columns=["file", "line_number", "reason", "raw_line"])
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Question 1: file inventory and folder dates vs event dates
# --------------------------------------------------------------------------- #
def classify_log_file(name: str) -> tuple[str, str]:
    """Classify a log file name into a log type and a service.

    Args:
        name: File name, e.g. ``access.wp.log.1`` or ``error.lily.log.1``.

    Returns:
        ``(log_type, service)`` where ``log_type`` is ``http_access``,
        ``tcp_stream``, ``tcp_stream_error``, ``server_error`` or ``other``.
    """
    match = re.fullmatch(r"(access|error)\.(.+)\.log(?:\.\d+)?", name)
    if match is None:
        return "other", ""
    kind, service = match.groups()
    stream = bool(STREAM_RE.search(service))
    if kind == "access":
        return ("tcp_stream" if stream else "http_access"), service
    return ("tcp_stream_error" if stream else "server_error"), service


def inventory_files(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """List every log file under the monthly folders with its folder metadata.

    Hidden folders (e.g. ``.git``) and files outside a monthly folder are ignored.

    Args:
        data_dir: Parent ``data/`` folder.

    Returns:
        One row per file: month folder, backup folder, backup kind and label time,
        file name, log type, service and size in bytes.
    """
    rows = []
    for month_dir in sorted(p for p in data_dir.iterdir() if p.is_dir() and MONTH_RE.fullmatch(p.name)):
        for path in sorted(month_dir.rglob("*")):
            if not path.is_file() or any(part.startswith(".") for part in path.parts):
                continue
            backup = path.parent.name
            match = BACKUP_RE.fullmatch(backup)
            log_type, service = classify_log_file(path.name)
            rows.append({
                "month_folder": month_dir.name,
                "backup_folder": backup,
                "backup_kind": ("error" if match["kind"] else "access") if match else "unknown",
                "backup_time": pd.to_datetime(match["stamp"], format="%Y%m%d%H%M%S") if match else pd.NaT,
                "file_name": path.name,
                "log_type": log_type,
                "service": service,
                "size_bytes": path.stat().st_size,
                "path": path.relative_to(data_dir).as_posix(),
            })
    return pd.DataFrame(rows)


def inventory_summary(inventory: pd.DataFrame) -> pd.DataFrame:
    """Count files per service and log type (rows: services, columns: log types)."""
    table = pd.crosstab(inventory["service"], inventory["log_type"], margins=True, margins_name="total")
    return table.sort_values("total", ascending=False)


def sample_lines(path: Path, n: int = 2, from_end: bool = False) -> list[str]:
    """Return the first (or last) ``n`` non-empty lines of a text file.

    Args:
        path: File to read.
        n: Number of lines.
        from_end: Read the last lines instead of the first ones.
    """
    with Path(path).open("r", encoding="utf-8", errors="replace") as source:
        lines = [line.rstrip("\n") for line in source if line.strip()]
    return lines[-n:] if from_end else lines[:n]


def backup_vs_events(audit: pd.DataFrame, service: str = SERVICE) -> pd.DataFrame:
    """Compare each backup-folder date with the event timestamps inside its file.

    Args:
        audit: Output of :func:`load_audit`.
        service: Service to inspect.

    Returns:
        One row per non-copied file with the backup label time, first/last event (JST),
        the event day covered, the day offset between backup and events, and flags for
        month-boundary files (events in another month than the folder) and stale files.
    """
    frame = audit.loc[(audit["service"] == service) & ~audit["is_copy"]].copy()
    frame["event_day"] = frame["first_event"].dt.tz_localize(None).dt.normalize()
    frame["backup_day"] = frame["backup_time"].dt.normalize()
    frame["days_backup_after_events"] = (frame["backup_day"] - frame["event_day"]).dt.days
    frame["span_hours"] = (frame["last_event"] - frame["first_event"]).dt.total_seconds() / 3600
    frame["last_event_on_backup_day"] = frame["last_event"].dt.tz_localize(None).dt.normalize() == frame["backup_day"]
    frame["event_month"] = frame["event_day"].dt.strftime("%Y%m")
    frame["month_boundary"] = frame["event_month"] != frame["folder_month"]
    frame["stale"] = frame["days_backup_after_events"] > 1
    columns = ["file", "folder_month", "backup_time", "first_event", "last_event", "event_day",
               "days_backup_after_events", "span_hours", "last_event_on_backup_day",
               "month_boundary", "stale", "records_used"]
    return frame[columns].sort_values("first_event").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Question 2: audit tables and gaps
# --------------------------------------------------------------------------- #
def audit_overview(audit: pd.DataFrame, hourly_by_service: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarise the whole-archive audit per service.

    Args:
        audit: Output of :func:`load_audit`.
        hourly_by_service: Hourly frames (see ``series.load_hourly``), keyed by service,
            used to count the hours without records inside each service's event range.

    Returns:
        One row per service: files read, copies skipped, unique files, records retained,
        parsing failures, first/last event (JST) and hours without records.
    """
    rows = []
    for service, group in audit.groupby("service"):
        unique = group.loc[~group["is_copy"]]
        hourly = hourly_by_service.get(service)
        rows.append({
            "service": service,
            "files_read": len(group),
            "copied_files_skipped": int(group["is_copy"].sum()),
            "unique_files_parsed": len(unique),
            "raw_lines": int(unique["raw_lines"].sum()),
            "blank_lines": int(unique["blank_lines"].sum()),
            "records_retained": int(group["records_used"].sum()),
            "parse_failures": int(unique["parse_errors"].sum()),
            "first_event_jst": unique["first_event"].min(),
            "last_event_jst": unique["last_event"].max(),
            "hours_in_event_range": len(hourly) if hourly is not None else pd.NA,
            "hours_without_records": int((~hourly["has_events"]).sum()) if hourly is not None else pd.NA,
        })
    return pd.DataFrame(rows).set_index("service")


def audit_by_folder_month(audit: pd.DataFrame, service: str = SERVICE) -> pd.DataFrame:
    """Per source folder: files, copies, records, failures and actual event bounds.

    Args:
        audit: Output of :func:`load_audit`.
        service: Service to summarise.
    """
    frame = audit.loc[audit["service"] == service]
    return frame.groupby("folder_month").agg(
        files_read=("file", "size"),
        copies_skipped=("is_copy", "sum"),
        records_retained=("records_used", "sum"),
        parse_failures=("parse_errors", "sum"),
        first_event_jst=("first_event", "min"),
        last_event_jst=("last_event", "max"),
    )


def coverage_by_event_month(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly and daily coverage per calendar month of the event dates (JST).

    Args:
        hourly: Hourly frame of one service (see ``series.load_hourly``).

    Returns:
        Per event month: calendar days, expected hours, hours with/without records,
        fully covered days and recorded requests.
    """
    frame = hourly.assign(month=hourly.index.strftime("%Y-%m"), day=hourly.index.normalize())
    full_days = frame.groupby(["month", "day"])["has_events"].all().groupby("month").sum()
    table = frame.groupby("month").agg(
        calendar_days=("day", "nunique"),
        expected_hours=("has_events", "size"),
        hours_with_records=("has_events", "sum"),
        requests_recorded=("requests", "sum"),
    )
    table["hours_without_records"] = table["expected_hours"] - table["hours_with_records"]
    table["full_days"] = full_days
    return table


def missing_runs(hourly: pd.DataFrame) -> pd.DataFrame:
    """Find contiguous runs of hours without records.

    Args:
        hourly: Hourly frame of one service with a boolean ``has_events`` column.

    Returns:
        One row per run: first and last missing hour (JST), length in hours and days.
    """
    missing = ~hourly["has_events"]
    run_id = (missing != missing.shift()).cumsum()[missing]
    hours = hourly.index[missing.to_numpy()].to_series()
    runs = hours.groupby(run_id.to_numpy()).agg(["first", "last", "size"])
    runs.columns = ["first_missing_hour", "last_missing_hour", "hours"]
    runs["days"] = runs["hours"] / 24
    return runs.reset_index(drop=True)


def gap_backup_coverage(runs: pd.DataFrame, inventory: pd.DataFrame, service: str = SERVICE,
                        min_hours: int = 24) -> pd.DataFrame:
    """Check whether the backup folders expected for each gap exist in the archive.

    Events of day ``d`` are stored in the access backup labelled ``d + 1``.
    For each gap of at least ``min_hours``, count the expected access backups that
    exist, those that contain a file of ``service``, and the error backups present.

    Args:
        runs: Output of :func:`missing_runs`.
        inventory: Output of :func:`inventory_files`.
        service: Service whose access logs are expected.
        min_hours: Minimum gap length to report.
    """
    days = inventory.assign(day=inventory["backup_time"].dt.normalize())
    access_days = set(days.loc[days["backup_kind"] == "access", "day"])
    service_days = set(days.loc[(days["log_type"] == "http_access") & (days["service"] == service), "day"])
    error_days = set(days.loc[days["backup_kind"] == "error", "day"])
    rows = []
    for run in runs.loc[runs["hours"] >= min_hours].itertuples():
        start = run.first_missing_hour.tz_localize(None).normalize()
        end = run.last_missing_hour.tz_localize(None).normalize()
        expected = pd.date_range(start + pd.Timedelta(days=1), end + pd.Timedelta(days=1), freq="D")
        rows.append({
            "first_missing_hour": run.first_missing_hour, "last_missing_hour": run.last_missing_hour,
            "hours": run.hours, "expected_access_backups": len(expected),
            "access_backups_present": sum(day in access_days for day in expected),
            f"{service}_files_present": sum(day in service_days for day in expected),
            "error_backups_present": sum(day in error_days for day in expected),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Question 3: duplicates, rejected records and unusual requests
# --------------------------------------------------------------------------- #
def scan_request_details(audit: pd.DataFrame, service: str = SERVICE, data_dir: Path = DATA_DIR,
                         top: int = 10, max_files: int | None = None) -> dict[str, object]:
    """Re-read the retained files and describe repeated lines and unusual requests.

    The parsing regexes of the supplied script are reused so that the statistics refer
    to exactly the records it retains. Copied files are skipped, as in the script.

    Args:
        audit: Output of :func:`load_audit`.
        service: Service to scan.
        data_dir: Parent ``data/`` folder.
        top: Number of examples kept in each ranking.
        max_files: Optional limit on the number of files (for quick checks).

    Returns:
        Dictionary with record totals, identical-line statistics, a summary table of
        unusual request categories and ``Counter`` rankings with examples.
    """
    prep = load_prepare_module()
    files = audit.loc[(audit["service"] == service) & ~audit["is_copy"], "file"].tolist()[:max_files]
    records = repeated_lines = files_with_repeats = 0
    methods, nonstandard, client_errors, server_errors, repeated = Counter(), Counter(), Counter(), Counter(), Counter()
    categories = Counter()
    for relative in files:
        counts = Counter()
        with (data_dir / relative).open("rb") as source:
            for raw in source:
                if not raw.strip():
                    continue
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                match = prep.HTTP_RE.fullmatch(line)
                if match is None:
                    continue
                records += 1
                counts[line] += 1
                request, status, agent = match["request"], int(match["status"]), match["ua"].casefold()
                standard = prep.REQUEST_RE.fullmatch(request) is not None
                methods[request.split(" ", 1)[0] if standard else "<non-standard>"] += 1
                if not standard:
                    nonstandard[request[:80] or "<empty>"] += 1
                path = request.split(" ")[1].split("?")[0] if standard else request[:60]
                if 400 <= status < 500:
                    client_errors[path] += 1
                elif status >= 500:
                    server_errors[path] += 1
                categories["non_standard_request_line"] += not standard
                categories["client_error_4xx"] += 400 <= status < 500
                categories["server_error_5xx"] += status >= 500
                categories["declared_monitoring"] += any(name in agent for name in MONITOR_AGENTS)
                categories["declared_bot_crawler_spider"] += bool(prep.BOT_RE.search(agent))
                categories["missing_byte_count"] += match["size"] == "-"
                categories["empty_user_agent"] += agent in ("", "-")
        extra = {line: count - 1 for line, count in counts.items() if count > 1}
        repeated_lines += sum(extra.values())
        files_with_repeats += bool(extra)
        repeated.update(extra)
    categories["identical_line_repeats"] = repeated_lines
    summary = pd.DataFrame({"records": pd.Series(categories, dtype="int64")})
    summary["share_pct"] = 100 * summary["records"] / records if records else float("nan")
    return {
        "files_scanned": len(files),
        "records": records,
        "identical_line_repeats": repeated_lines,
        "files_with_identical_lines": files_with_repeats,
        "unusual_summary": summary.sort_values("records", ascending=False),
        "methods": methods.most_common(top),
        "non_standard_examples": nonstandard.most_common(top),
        "top_4xx_paths": client_errors.most_common(top),
        "top_5xx_paths": server_errors.most_common(top),
        "top_repeated_lines": repeated.most_common(top),
    }


# --------------------------------------------------------------------------- #
# Step 2, question 8: request details of an hourly episode
# --------------------------------------------------------------------------- #
def episode_details(audit: pd.DataFrame, start: str, end: str, service: str = SERVICE,
                    data_dir: Path = DATA_DIR, top: int = 8) -> dict[str, pd.DataFrame]:
    """Describe who sent the requests of an episode and what they asked for.

    Only the files whose events fall in the episode are re-read (copies skipped), and
    records are selected by their own timestamp, in JST.

    Args:
        audit: Output of :func:`load_audit`.
        start: First day of the episode (``YYYY-MM-DD``, JST, inclusive).
        end: Last day of the episode (``YYYY-MM-DD``, JST, inclusive).
        service: Service to read.
        data_dir: Parent ``data/`` folder.
        top: Number of rows kept in each ranking.

    Returns:
        Dictionary of tables: ``status`` (counts and shares per response class),
        ``clients`` (top clients with their main user agent), ``user_agents`` and ``paths``
        (top values with counts and shares) and ``totals`` (records, clients, monitoring
        and declared-bot shares).
    """
    prep = load_prepare_module()
    first = pd.Timestamp(start, tz=TZ)
    last = pd.Timestamp(end, tz=TZ) + pd.Timedelta(days=1)
    files = audit.loc[(audit["service"] == service) & ~audit["is_copy"]
                      & (audit["last_event"] >= first) & (audit["first_event"] < last), "file"]
    first_dt, last_dt = first.to_pydatetime(), last.to_pydatetime()
    status, clients, agents, paths = Counter(), Counter(), Counter(), Counter()
    client_agents: dict[str, Counter] = {}
    records = monitor = bots = 0
    for relative in files:
        with (data_dir / relative).open("rb") as source:
            for raw in source:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                match = prep.HTTP_RE.fullmatch(line)
                if match is None:
                    continue
                stamp = prep.parse_time(match["time"])  # timezone-aware datetime (UTC)
                if not first_dt <= stamp < last_dt:
                    continue
                records += 1
                client, agent, request = line.split(None, 1)[0], match["ua"], match["request"]
                status[f"{int(match['status']) // 100}xx"] += 1
                clients[client] += 1
                client_agents.setdefault(client, Counter())[agent[:70]] += 1
                agents[agent[:90]] += 1
                parts = request.split(" ")
                paths[parts[1].split("?")[0] if len(parts) == 3 else request[:60]] += 1
                folded = agent.casefold()
                monitor += any(name in folded for name in MONITOR_AGENTS)
                bots += bool(prep.BOT_RE.search(folded))

    def ranking(counter: Counter, label: str) -> pd.DataFrame:
        table = pd.DataFrame(counter.most_common(top), columns=[label, "records"])
        table["share_pct"] = 100 * table["records"] / max(records, 1)
        return table

    client_table = ranking(clients, "client")
    client_table["main_user_agent"] = [client_agents[c].most_common(1)[0][0] for c in client_table["client"]]
    status_table = pd.DataFrame(sorted(status.items()), columns=["class", "records"]).set_index("class")
    status_table["share_pct"] = 100 * status_table["records"] / max(records, 1)
    totals = pd.Series({"records": records, "distinct_clients": len(clients),
                        "monitoring_share_pct": 100 * monitor / max(records, 1),
                        "declared_bot_share_pct": 100 * bots / max(records, 1)})
    return {"totals": totals.to_frame("value"), "status": status_table, "clients": client_table,
            "user_agents": ranking(agents, "user_agent"), "paths": ranking(paths, "path")}


def daily_agent_counts(audit: pd.DataFrame, patterns: dict[str, str], service: str = SERVICE,
                       data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Count, per JST event day, the records whose user agent contains given substrings.

    Used to follow specific clients over the whole archive (e.g. undeclared monitoring
    tools or large crawlers) that the hourly CSV does not separate.

    Args:
        audit: Output of :func:`load_audit`.
        patterns: ``{column name: case-insensitive user-agent substring}``.
        service: Service to read (copies skipped).
        data_dir: Parent ``data/`` folder.

    Returns:
        Daily counts (index: JST date, one column per pattern, zero when absent).
    """
    prep = load_prepare_module()
    needles = {name: text.casefold() for name, text in patterns.items()}
    counts: dict[str, Counter] = {name: Counter() for name in needles}
    files = audit.loc[(audit["service"] == service) & ~audit["is_copy"], "file"]
    jst_offset = pd.Timedelta(hours=9).to_pytimedelta()
    for relative in files:
        with (data_dir / relative).open("rb") as source:
            for raw in source:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                match = prep.HTTP_RE.fullmatch(line)
                if match is None:
                    continue
                agent = match["ua"].casefold()
                hits = [name for name, needle in needles.items() if needle in agent]
                if hits:
                    day = (prep.parse_time(match["time"]) + jst_offset).date()
                    for name in hits:
                        counts[name][day] += 1
    frame = pd.DataFrame({name: pd.Series(counter, dtype="int64") for name, counter in counts.items()})
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="date_jst")
    return frame.sort_index().fillna(0).astype(int)
