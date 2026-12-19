import pandas as pd
import numpy as np
import csv
import glob
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import sys
import argparse


def epoch_to_time(epoch, epochs_per_day=2880, seconds=False):
    hour = 24 * epoch // epochs_per_day
    minute = (1440 * epoch // epochs_per_day) % 60
    second = (1440 * 60 * epoch // epochs_per_day) % 60
    return '%02i:%02i:%02i' % (hour, minute, second) if seconds else '%02i:%02i' % (hour, minute)


def corr(a, b, method='spearman'):
    return pd.DataFrame({'a': a, 'b': b}).corr(method=method).loc['a', 'b']


def sri(arr, epochs_per_day=2880):
    return 200 * np.nanmean(arr[:-epochs_per_day] == arr[epochs_per_day:]) - 100


def sri_corr(arr, epochs_per_day=2880, method='spearman'):
    return 100 * corr(arr[:-epochs_per_day], arr[epochs_per_day:], method=method)


def midpoint(arr, epochs_per_day=2880, start_epoch=0):
    '''Circular mean:
    Note that sleep==1 -> sleep, sleep==0 -> wake'''

    sleep_mat = np.reshape(arr, (epochs_per_day,-1), order='F')

    cosines = np.expand_dims(np.cos(np.arange(epochs_per_day) * 2 * np.pi / epochs_per_day), axis=1)
    sines = np.expand_dims(np.sin(np.arange(epochs_per_day) * 2 * np.pi / epochs_per_day), axis=1)

    tm = epochs_per_day * np.arctan2(np.nansum(sines * sleep_mat), np.nansum(cosines * sleep_mat)) // (2 * np.pi)

    return (tm + start_epoch) % epochs_per_day


def plot_sleep(arr, epochs_per_day=2880, start_epoch=0, cmap='YlGnBu'):

    plt.matshow(
        arr.reshape((-1, epochs_per_day)),
        cmap=cmap,
        aspect=200
    )

    ticks = np.arange(13) * (epochs_per_day // 12)

    plt.xticks(ticks=ticks, labels=[epoch_to_time(
        (tick + start_epoch) % epochs_per_day,
        epochs_per_day=epochs_per_day
        ) for tick in ticks])
    plt.xlabel('Time')
    plt.ylabel('Day')

    plt.show()


def main():

    args = parse_args()

    #print(args)

    df = pd.read_csv(args.everyepoch_csv, header=2, parse_dates={'Datetime': ['Date', 'Time']})
    
    #print(df)

    bdf = pd.read_csv(args.summary_csv, header=4, parse_dates={
        'In Bed Datetime': ['In Bed Date', 'In Bed Time'],
        'Out Bed Datetime': ['Out Bed Date', 'Out Bed Time']
        })

    #print(bdf)

    print()
    print('Found %i epochs (%.2f days) of data' % (len(df), len(df) / args.epochs_per_day))
    print()

    sf = get_sleeparr(df, bdf)
    sf['Epochs Since Midnight'] = (
        (sf['Datetime'] - sf['Datetime'].dt.normalize()) / (pd.Timedelta('1 day') / args.epochs_per_day)
    ).astype(int)

    # if args.max_days > 0:
    #     sf = sf[:(args.max_days * args.epochs_per_day)]

    cols_to_print = [
        'Datetime',
        'Epochs Since Midnight',
        args.sleepcol,
        'cleaned_sleep_status'
    ]

    print(sf[cols_to_print])
    print()

    start_time = sf['Datetime'].dt.time.values[0]
    start_epoch = sf['Epochs Since Midnight'].values[0]

    print('The file starts at', start_time, 'which is %i epochs after midnight' % start_epoch)
    print()

    sleeparr = ((sf['cleaned_sleep_status'] == 'sleep') & (sf[args.sleepcol] == 'S')).astype(int).values
    sleeparr_detailed = (2 * (sf['cleaned_sleep_status'] == 'sleep') + (sf[args.sleepcol] == 'S')).values

    if args.max_days > 0:
        sleeparr = sleeparr[:(args.max_days * args.epochs_per_day)]
        sleeparr_detailed = sleeparr_detailed[:(args.max_days * args.epochs_per_day)]
    else:
        sleeparr = remove_trailing_epochs(sleeparr, args.epochs_per_day)
        sleeparr_detailed = remove_trailing_epochs(sleeparr_detailed, args.epochs_per_day)

    if args.days_to_skip is not None:
        sleeparr = remove_days(sleeparr, args.days_to_skip, args.epochs_per_day)
        sleeparr_detailed = remove_days(sleeparr_detailed, args.days_to_skip, args.epochs_per_day)
    
    print('Summary of sleep prior to cleaning')
    print(sf[args.sleepcol].value_counts())
    print()

    print('Summary of sleep after cleaning')
    print(sf['cleaned_sleep_status'].value_counts())
    print()

    calculated_sri = sri(sleeparr, epochs_per_day=args.epochs_per_day)
    calculated_midpoint = epoch_to_time(
        midpoint(sleeparr, epochs_per_day=args.epochs_per_day, start_epoch=start_epoch),
        epochs_per_day=args.epochs_per_day
    )

    print('The SRI is %.2f' % calculated_sri)
    print('The Midpoint is %s' % calculated_midpoint)
    print()

    plot_sleep(sleeparr_detailed, epochs_per_day=args.epochs_per_day, start_epoch=start_epoch)


def remove_days(arr, days, epochs_per_day):

    arr = arr.reshape(-1, epochs_per_day)
    valid = np.array([True] * len(arr))

    for day in days:
        valid[day] = False

    return arr[valid, :].flatten()


def remove_trailing_epochs(arr, epochs_per_day):

    extra_epochs = len(arr) % epochs_per_day

    if extra_epochs > 0:
        return arr[:-extra_epochs]
    else:
        return arr.copy()


def get_sleeparr(epochs_frame, in_bed_frame):

    bed_frame = pd.concat([
        in_bed_frame[['In Bed Datetime']].rename({'In Bed Datetime': 'Datetime'}, axis=1),
        in_bed_frame[['Out Bed Datetime']].rename({'Out Bed Datetime': 'Datetime'}, axis=1)
        ], keys=['sleep', 'wake']
    ).reset_index().rename({'level_0': 'cleaned_sleep_status'}, axis=1)[['Datetime', 'cleaned_sleep_status']]

    frame = epochs_frame.merge(bed_frame, how='outer')

    if frame['cleaned_sleep_status'].isna().values[0]:
        frame.loc[0, 'cleaned_sleep_status'] = 'wake'

    frame = frame.fillna(method='ffill')

    return frame


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        'everyepoch_csv', type=str,
        help='csv file containing every epoch')
    parser.add_argument(
        'summary_csv', type=str,
        help='csv file containing in bed and out of bed times')
    parser.add_argument(
        '-e', '--epochs_per_day', type=int, default=1440,
        help='number of epochs per day')
    parser.add_argument(
        '-p', '--epochs_to_skip', type=int, default=0,
        help='number of epochs to skip at the beginning of the file')
    parser.add_argument(
        '-d', '--max_days', type=int, default=-1,
        help='maximum number of days to use; -1 means no limit')
    parser.add_argument(
        '-s', '--days_to_skip', nargs='+', type=int, default=None,
        help='list of days to skip; note that days are 0 indexed')
    parser.add_argument(
        '-c', '--sleepcol', type=str, default='Sleep or Awake?',
        help='name of sleep indicator column in everyepoch_csv')
    args = parser.parse_args()

    return args


if __name__ == '__main__':
    main()
