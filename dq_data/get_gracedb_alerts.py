"""Save GraceDB's public alerts (sent, not retracted) in dq_data/gracedb_alerts.csv, once.

    python get_gracedb_alerts.py

The DQ jobs cut a window around each alert from the clean segments; they read this file instead of asking GraceDB
each time, so every run uses the same, fixed list. Rerun it (and commit the file) only to update the list.
"""
import argparse

from dq_utils import GRACEDB_ALERTS_FILE, fetch_gracedb_alerts

# from O3a's start to O4c's end (get_segment in clean_data_utils.py)
DEFAULT_START = 1238166018
DEFAULT_END = 1447516818


def main() -> None:
    """Fetch the alerts between --start and --end and save them."""
    parser = argparse.ArgumentParser(description="Save GraceDB's public alerts")
    parser.add_argument('--start', type=float, default=DEFAULT_START, help='GPS start (default: O3a start)')
    parser.add_argument('--end', type=float, default=DEFAULT_END, help='GPS end (default: O4c end)')
    args = parser.parse_args()
    alerts = fetch_gracedb_alerts(args.start, args.end)
    alerts.to_csv(GRACEDB_ALERTS_FILE, index=False)
    print(f'{GRACEDB_ALERTS_FILE}: {len(alerts)} alerts')


if __name__ == '__main__':
    main()
