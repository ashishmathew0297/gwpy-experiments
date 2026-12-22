import os

import numpy as np
import pandas as pd
import requests
from gwpy.table import (Table, EventTable)
from gwpy.segments import DataQualityFlag

def getEventList(file, start, end, margin=300):
    """
        Get event list between interval.
    Input
    -----
    file: list containing all events
    https://www.gw-openscience.org/eventapi/html/allevents/
    
    start: (float) start time of interval
    end: (float) end time of interval
    margin:  (int, optional) Margin around confirmed event. 
        The default is 300.
        
    Output
    ------
    events: all events in interval
    
    """
    df = pd.read_csv(file) # O1, O2, O3, O4
    df = df[(df['gps'] > start) & (df['gps'] < end)]
    eventlist = df['gps']
    events =list()
    for event in eventlist:
        if (event > start + margin) and event < end - margin:
            events.append(event)
    return events

GRACEDB_SUPEREVENTS = 'https://gracedb.ligo.org/api/superevents/'


GRACEDB_ALERTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gracedb_alerts.csv')


def fetch_gracedb_alerts(start: float, end: float) -> pd.DataFrame:
    """
    Return GraceDB's production superevents between start and end whose public alert was sent and not retracted
    (label GCN_PRELIM_SENT, not ADVNO), as columns superevent_id and t_0.

    GraceDB's public API needs no login; it returns at most `count` superevents per page, and the next page's URL.
    Called once, by get_gracedb_alerts.py, which saves the list: the jobs only read the file.
    """
    query = f'gpstime: {start} .. {end} Production'
    url = GRACEDB_SUPEREVENTS
    params = {'query': query, 'count': 1000}
    alerts = []
    while url:
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        page = response.json()
        for superevent in page['superevents']:
            labels = superevent['labels']
            if 'GCN_PRELIM_SENT' in labels and 'ADVNO' not in labels:
                alerts.append((superevent['superevent_id'], superevent['t_0']))
        url = page['links'].get('next')
        params = None  # the next page's URL carries the query
    return pd.DataFrame(alerts, columns=['superevent_id', 't_0']).sort_values('t_0')


def gracedb_alert_times(start: float, end: float) -> list:
    """
    Return the times (t_0) of the saved GraceDB alerts (gracedb_alerts.csv, next to this file) between start and end.
    """
    alerts = pd.read_csv(GRACEDB_ALERTS_FILE)
    inside = (alerts['t_0'] > start) & (alerts['t_0'] < end)
    return list(alerts['t_0'][inside])


def getSegments(all_dqf, events):
    """
        Generate numpy array from DQ flags
    Input
    -----
    all_dqf: (gwpy DataQuality) All DQ flags to transform
    
    Output
    ------
    segments: (numpy) array of start times and end times
    """
    starts, ends = list(), list()
    for e in range(len(all_dqf.active)):
        start = all_dqf.active[e][0]
        end = all_dqf.active[e][1]
        if events:
            starts.append(all_dqf.active[e][0])
            ends.append(all_dqf.active[e][1])
        else:
            if (end - start > 300):
                starts.append(all_dqf.active[e][0])
                ends.append(all_dqf.active[e][1])

    segments = np.vstack([np.asarray(starts), np.asarray(ends)])
    segments = np.transpose(segments)
    return segments

# Flags CBC-CAT1 and BURST-CAT1 of O3a are the same
def get_DQ_segments(ifo, start, end, run):
    flags = [f'{ifo}_DATA', f'{ifo}_CBC_CAT1', f'{ifo}_CBC_CAT2']

    eventlist = getEventList('/home/melissa.lopez/gwpy-experiments/dq_data/event-versions.csv', start, end) # O1, O2, O3, O4
    # the catalogues (event-versions.csv) do not list O4b's candidates yet: add GraceDB's public alerts, every run
    eventlist = eventlist + gracedb_alert_times(start, end)
    print(f'{len(eventlist)} events (catalogues and GraceDB alerts) cut, {start}-{end}')
    # create a DQF for all confident events and a 4 minute region around them
    # coalesce before ~: event-versions.csv lists events unsorted and some twice, so their windows overlap, and gwpy 4
    # complements an uncoalesced list wrongly (O4a: 718 days of "no event" in a 246-day run)
    event_dqf = ~DataQualityFlag(name='GW Events',
                             known=[(start, end)],
                             active=[(event-152, event+152) for event in eventlist]).coalesce()
    # Triple-coincidence + GW events from GWOSC
    all_dqf = event_dqf
    for flag in flags:
        dqf_open = DataQualityFlag.fetch_open_data(flag, start, end)
        all_dqf = all_dqf & dqf_open

    segments = getSegments(all_dqf, False)
    df_seg = pd.DataFrame(segments, columns=['start_time', 'end_time'])
    return df_seg
