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

GWOSC_EVENT_VERSIONS = 'https://gwosc.org/api/v2/event-versions'
# GWOSC's event list (every catalogue, IAS-O3a included), saved once by get_gwosc_events.py; it travels with the jobs
GWOSC_EVENTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gwosc_events.csv')


def fetch_gwosc_events() -> pd.DataFrame:
    """
    Return every event version GWOSC lists (all catalogues), as columns name, gps and catalog.

    GWOSC's API returns 20 versions per page and the next page's URL. Called once, by get_gwosc_events.py, which saves
    the list: the jobs only read the file.
    """
    url = GWOSC_EVENT_VERSIONS
    events = []
    while url:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        page = response.json()
        for version in page['results']:
            events.append((version['name'], version['gps'], version['catalog']))
        url = page['next']
    return pd.DataFrame(events, columns=['name', 'gps', 'catalog']).sort_values('gps')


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

    # every catalogue GWOSC lists, O4 included (event-versions.csv, saved earlier, stops before O4b's catalogue)
    eventlist = getEventList(GWOSC_EVENTS_FILE, start, end)
    print(f'{len(eventlist)} GWOSC event versions cut, {start}-{end}')
    # create a DQF for all confident events and a 4 minute region around them
    # coalesce before ~: GWOSC lists events unsorted and some several times, so their windows overlap, and gwpy 4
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
