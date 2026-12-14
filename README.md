# MS274 Class Project

This project seeks to see how well the UCSC California Current and Access OM2 WOMBAT ocean models are at describing observed oceanographic conditions, including temperature, salinity, and spiciness, then seeks test where these models break down, by comparing potential error sources, such as primary production or wind-forcing, or submesoscaleeddies.

The kessouri et al 2021 ROMS model was dropped in favor of UCSC CCA and Access OM2 WOMBAT for greater temporal and spatial coverage of the CCA, plus these models assimilate real world data, and thus may be more likely to spawn eddies at the specific locations they may occur. The ROMS-ctd comparison code is designed to be adaptable, and can be used for future models if needed.

Start Jupyter in `notebooks/project/`. Data and result paths below are relative to that directory. Use differnt kernels for notebooks 02, and 04 because of package conflicts.

| Number | Notebook | Purpose |
| --- | --- | --- |
| 01 | [Download UCSC ROMS](notebooks/project/01_download_ucsc_roms.ipynb) | Physical-model archive |
| 02 | [Download ACCESS–OM2/WOMBAT](notebooks/project/02_download_access_wombat.ipynb) | Separate monthly physical and biogeochemical archive |
| 03 | [Download satellite data](notebooks/project/03_download_data.ipynb) | Wind and chlorophyll context |
| 04 | [WOD–ROMS comparison](notebooks/project/04_WOD_comparison.ipynb) | Match observations and export PCM inputs |
| 05 | [Profile classification](notebooks/project/05_roms_ctd_pcm.ipynb) | CTD-only PCM and model comparison |
| 06 | [Circulation maps](notebooks/project/06_roms_ctd_eddy_maps.ipynb) | Selected held-out CTD examples |
| 07 | [Bottom-layer movies](notebooks/project/07_roms_bottom_movies.ipynb) | Model-only maps and movies |
| Supplementary | [Paired profiles](notebooks/project/paired_profiles.ipynb) | Map the CTD and glider profiles paired with each model in notebook 04 |
| Supplementary | [Seafloor depth differences](notebooks/project/map_depth.ipynb) | Compare the local 1-arc-minute ETOPO 2022 grid with UCSC ROMS and ACCESS-OM2-01 bathymetry |

Notebook 04 reads the WOD CTD and glider files from `data/wod/ocldb1796337308.376819/extracted/` and the UCSC grid and monthly files from `data/ucsc_physical/`. The two example UCSC profiles are in `data/ucsc_physical/profiles/`.

Notebook 01 downloads the UCSC files. Notebook 02 prepares the ACCESS bottom fields under `data/access-om2-wombat/bottom_1980-01_2023-12/`. The monthly temperature and salinity files are in `physical_bottom_32_49_-127.5_-115/` and the oxygen series is in `analysis/bottom_oxygen.nc`. Notebook 03 supplies wind and chlorophyll under `data/wind/` and `data/chlorophyll_monthly/`. Map coastlines are in `data/cartopy/`.

With these inputs present, run 04, then 05 for profile classification and 06 for the circulation maps. Notebook 07 uses the UCSC archive from 01 and the monthly ACCESS bottom files from 02. Comparison outputs are saved under `results/ucsc/` and `results/access_om2_wombat/`.

Oceanographic observations (XBT, MBT, CTD and Gliders) are downloaded from the [NOAA World Ocean Database](https://www.ncei.noaa.gov/access/world-ocean-database-select/dbsearch.html) with bias correction applied for XBT and MBT casts, although XBT and MBT are not used at this time.
