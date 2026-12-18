# Data

Observations from the NOAA [Kuroshio Extension Observatory (KEO)](https://www.pmel.noaa.gov/ocs/KEO) mooring at 32.3 N, 144.6 E, downloaded from the [OCS data portal](https://www.pmel.noaa.gov/ocs/data/disdel/) on 29 November 2025.

| File | Contents |
|---|---|
| temp.cdf.zip | Temperature (T_20, deg C) and pressure (P_1, dbar) with quality and source flags |
| sst.cdf | Sea surface temperature (T_25, deg C) at 1 m, not used since it matches the 1 m level of T_20 |
| pos.cdf | Daily GPS position of the buoy, not used |

The temperature file is about 140 MB, so it is zipped to fit GitHub's 100 MB limit and extracted to data/temp.cdf on first use. Missing samples are stored as 1e35. The record runs from 2015-01-01 00:00 to 2020-05-19 03:00 in 10 minute steps (282,979 samples).

Missing temperature samples at each depth:

| Depth (m) | 1 | 5 | 10 | 15 | 20 | 25 | 35 | 40 | 50 | 75 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Missing (%) | 3 | 7 | 46 | 26 | 47 | 32 | 5 | 9 | 19 | 19 | 25 |

| Depth (m) | 125 | 150 | 175 | 225 | 275 | 325 | 375 | 425 | 475 | 525 |
|---|---|---|---|---|---|---|---|---|---|---|
| Missing (%) | 13 | 16 | 3 | 11 | 15 | 20 | 12 | 26 | 31 | 8 |

## Preprocessing

1. The 1 m sensor has no pressure record, so it is set to 1 dbar.
2. The 25 m and 150 m levels start with a gap and are dropped, leaving 19 levels.
3. Missing samples are filled with the last valid sample from the same sensor.
4. Pressure is converted to height with TEOS-10 (gsw), since the mooring line moves and the nominal depths are not accurate.
5. The grid is flattened into 5,376,601 points and normalised.

scripts/check_pde.py uses only the measured samples, without filling, and keeps all 21 levels.
