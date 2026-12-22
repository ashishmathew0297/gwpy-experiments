"""Save GWOSC's event list (every catalogue, IAS-O3a and O4's included) in dq_data/gwosc_events.csv, once.

    python get_gwosc_events.py

The DQ jobs cut a window around each event from the clean segments; they read this file instead of asking GWOSC each
time, so every run uses the same, fixed list. Rerun it (and commit the file) only to update the list, e.g. when GWOSC
publishes a new catalogue.
"""
from dq_utils import GWOSC_EVENTS_FILE, fetch_gwosc_events


def main() -> None:
    """Fetch every GWOSC event version and save it."""
    events = fetch_gwosc_events()
    events.to_csv(GWOSC_EVENTS_FILE, index=False)
    print(f'{GWOSC_EVENTS_FILE}: {len(events)} event versions')


if __name__ == '__main__':
    main()
