# Match WOD casts to the UCSC daily snapshots and ACCESS monthly fields

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import xarray as xr
import gsw
from sklearn.neighbors import BallTree


def open_day(data_dir, date):
    # Read the midnight UCSC snapshot for the requested UTC date
    date = pd.Timestamp(date)
    if date.tzinfo is not None:
        date = date.tz_convert('UTC').tz_localize(None)
    if pd.isna(date) or date != date.normalize():
        raise ValueError('Use a date at 00:00 UTC; these files contain daily snapshots.')
    path = Path(data_dir) / f'ucsc_{date:%Y-%m}.nc'
    with xr.open_dataset(path) as month:
        return month.sel(time=date).load()


def match_casts_to_model(cast_table, model_directory, maximum_distance_km):
    # Group nearby casts by UTC date and read each midnight snapshot once.
    # Use the bottom cell and sea-surface height to find the depth sampled by the model.
    matched_casts = cast_table.loc[
        cast_table['distance_km'] <= maximum_distance_km
    ].reset_index(drop=True)
    matched_casts['target_depth'] = np.nan
    matched_casts['model_status'] = 'missing model day'
    matched_casts['model_product'] = ''
    matched_values = {
        name: np.full((len(matched_casts), 1), np.nan)
        for name in ['temperature', 'salinity', 'spiciness']
    }

    for date, day_casts in matched_casts.groupby('cast_date'):
        try:
            day = open_day(model_directory, date)
        except (FileNotFoundError, KeyError):
            continue
        with day:
            rows = xr.DataArray(day_casts['eta'].to_numpy(), dims='cast')
            columns = xr.DataArray(day_casts['xi'].to_numpy(), dims='cast')
            selected = day.isel(eta_rho=rows, xi_rho=columns)
            cast_indices = day_casts.index.to_numpy()
            # zeta = sea-surface height above the model datum, in metres
            # Positive zeta -> more water above the bottom cell center
            matched_casts.loc[cast_indices, 'target_depth'] = (
                selected.bottom_depth + selected.zeta
            ).values
            # ROMS values at that cell center
            matched_values['temperature'][cast_indices, 0] = selected.bottom_temperature.values
            matched_values['salinity'][cast_indices, 0] = selected.bottom_salinity.values
            matched_casts.loc[cast_indices, 'model_product'] = str(day.source_product.item())
            matched_casts.loc[cast_indices, 'model_status'] = 'available'
    return matched_casts, matched_values


def load_grid(data_dir, model_key):
    # Read the native grid and dates covered by the model files.
    # UCSC supplies a separate grid file. ACCESS stores its grid in each monthly file.
    data_dir = Path(data_dir)
    if model_key == 'ucsc':
        with xr.open_dataset(data_dir / 'grid.nc') as source:
            grid = source.load()
        dates = []
        for path in sorted(data_dir.glob('ucsc_????-??.nc')):
            with xr.open_dataset(path) as month:
                dates.extend(month.time.values)
        return grid, pd.DatetimeIndex(dates).normalize().unique().sort_values()

    files = sorted(data_dir.glob('????-??.nc'))
    files = [path for path in files if '1980-01' <= path.stem <= '2023-12']
    if not files:
        raise FileNotFoundError(f'No ACCESS monthly bottom files in {data_dir}')
    with xr.open_dataset(files[0]) as source:
        longitude, latitude = np.meshgrid(source.xt_ocean.values, source.yt_ocean.values)
        depth = source.bottom_depth.values
    grid = xr.Dataset({
        'lon_rho': (('eta_rho', 'xi_rho'), longitude),
        'lat_rho': (('eta_rho', 'xi_rho'), latitude),
        'mask_rho': (('eta_rho', 'xi_rho'), np.isfinite(depth)),
        'h': (('eta_rho', 'xi_rho'), depth),
    })
    dates = pd.date_range(files[0].stem, pd.Period(files[-1].stem).end_time.normalize())
    return grid, dates


def nearest_cells(casts, grid):
    # Match each cast to the nearest wet grid cell using great-circle distance
    casts = casts.copy()
    wet = grid.mask_rho.values == 1
    latitude, longitude = grid.lat_rho.values, grid.lon_rho.values
    rows, columns = np.where(wet)
    if casts.empty:
        for name in ['eta', 'xi', 'model_latitude', 'model_longitude', 'distance_km', 'model_depth']:
            casts[name] = pd.Series(dtype=int if name in ['eta', 'xi'] else float)
        return casts
    points = np.radians(np.column_stack([latitude[wet], longitude[wet]]))
    distances, indices = BallTree(points, metric='haversine').query(
        np.radians(casts[['latitude', 'longitude']].to_numpy()))
    casts['eta'], casts['xi'] = rows[indices[:, 0]], columns[indices[:, 0]]
    casts['model_latitude'] = latitude[casts.eta, casts.xi]
    casts['model_longitude'] = longitude[casts.eta, casts.xi]
    casts['distance_km'] = distances[:, 0] * 6371
    casts['model_depth'] = grid.h.values[casts.eta, casts.xi]
    return casts


def read_ucsc(data_dir, cast_catalog, maximum_distance_km=7):
    # Select the casts, find their nearest wet cells and read the daily model values
    grid, dates = load_grid(data_dir, 'ucsc')
    cast_catalog = select_casts(cast_catalog, grid, dates)
    casts = nearest_cells(cast_catalog, grid)
    casts, values = match_casts_to_model(casts, data_dir, maximum_distance_km)
    return grid, casts, values, dates


def read_access(data_dir, cast_catalog, maximum_distance_km=7):
    # Read the ACCESS bottom cell for each cast month.
    # Use pressure at that depth to calculate potential temperature referenced to 0 dbar.
    grid, dates = load_grid(data_dir, 'access')
    cast_catalog = select_casts(cast_catalog, grid, dates)
    casts = nearest_cells(cast_catalog, grid)
    casts = casts.loc[casts.distance_km <= maximum_distance_km].reset_index(drop=True)
    casts['target_depth'] = np.nan
    casts['model_status'] = 'missing model month'
    casts['model_product'] = ''
    casts['model_time'] = pd.NaT
    casts['model_interval_start'] = pd.NaT
    casts['model_interval_end'] = pd.NaT
    values = {name: np.full((len(casts), 1), np.nan)
              for name in ['temperature', 'salinity', 'spiciness', 'oxygen', 'in_situ_temperature']}
    # The prepared oxygen archive uses the same wet cells and bottom depths.
    oxygen_path = Path(data_dir).parent / 'analysis/bottom_oxygen.nc'
    oxygen = xr.load_dataarray(oxygen_path)
    cast_months = pd.to_datetime(casts['cast_date']).dt.to_period('M')
    for month, selected in casts.groupby(cast_months):
        path = Path(data_dir) / f'{month}.nc'
        if not path.exists():
            continue
        with xr.open_dataset(path) as source:
            if source.temperature.attrs.get('units') != 'degree_Celsius':
                raise ValueError(f'Expected prepared in-situ Celsius temperature: {path}')
            if 'in-situ' not in source.temperature.attrs.get('long_name', ''):
                raise ValueError(f'Unexpected temperature convention: {path}')
            if pd.Timestamp(source.time.item()).to_period('M') != month:
                raise ValueError(f'Incorrect monthly timestamp: {path}')
            if not (np.array_equal(source.xt_ocean.values, grid.lon_rho.values[0])
                    and np.array_equal(source.yt_ocean.values, grid.lat_rho.values[:, 0])):
                raise ValueError(f'Changed ACCESS grid: {path}')
            data = source.isel(time=0, yt_ocean=xr.DataArray(selected.eta.values, dims='cast'),
                               xt_ocean=xr.DataArray(selected.xi.values, dims='cast')).load()
            bottom_oxygen = oxygen.sel(time=str(month), yt_ocean=data.yt_ocean, xt_ocean=data.xt_ocean)
            values['oxygen'][selected.index, 0] = bottom_oxygen.isel(time=0).values
            depth, salinity = data.bottom_depth.values, data.salinity.values
            pressure = gsw.p_from_z(-depth, selected.model_latitude.values)
            absolute = gsw.SA_from_SP(salinity, pressure, selected.model_longitude.values,
                                    selected.model_latitude.values)
            values['in_situ_temperature'][selected.index, 0] = data.temperature.values
            values['temperature'][selected.index, 0] = gsw.pt0_from_t(absolute, data.temperature.values, pressure)
            values['salinity'][selected.index, 0] = salinity
            casts.loc[selected.index, 'target_depth'] = depth
            casts.loc[selected.index, 'model_status'] = 'available'
            casts.loc[selected.index, 'model_product'] = source.attrs.get('source_potential_temperature', str(path))
            casts.loc[selected.index, 'model_time'] = pd.Timestamp(source.time.values[0])
            casts.loc[selected.index, 'model_interval_start'] = month.start_time
            casts.loc[selected.index, 'model_interval_end'] = (month + 1).start_time
    return grid, casts, values, dates


def select_casts(catalog, grid, dates):
    # Limit the cast catalog to the dates and bounds of this model
    if len(dates) == 0:
        raise ValueError('Model archive contains no dated records.')
    south, north = np.floor(grid.lat_rho.min().item()), np.ceil(grid.lat_rho.max().item())
    west, east = np.floor(grid.lon_rho.min().item()), np.ceil(grid.lon_rho.max().item())
    in_region = catalog.latitude.between(south, north) & catalog.longitude.between(west, east)
    in_period = pd.to_datetime(catalog.cast_date).between(dates.min(), dates.max())
    return catalog.loc[in_region & in_period].copy()


def read_ucsc_profile(cast, model_directory):
    """Read a native UCSC temperature–salinity column at the matched cell and time."""
    model_directory = Path(model_directory)
    date = pd.Timestamp(cast.cast_date)
    profile_path = model_directory / 'profiles' / f'{date:%Y-%m-%d}_eta{cast.eta}_xi{cast.xi}.nc'
    if profile_path.is_file():
        with xr.open_dataset(profile_path) as saved:
            return pd.DataFrame({'depth': saved.depth.values, 'temperature': saved.temp.values,
                                 'salinity': saved.salt.values})

    cell = {'eta_rho': int(cast.eta), 'xi_rho': int(cast.xi)}
    with xr.open_dataset(model_directory / f'ucsc_{date:%Y-%m}.nc') as month:
        day = month.sel(time=date).isel(cell)
        url = day.source_url.item()
        index = int(day.source_index)
        run = pd.Timestamp(day.source_run.values)
        zeta = float(day.zeta)
        bottom_depth = float(day.bottom_depth) + zeta
        bottom_temperature = float(day.bottom_temperature)
        bottom_salinity = float(day.bottom_salinity)
        surface_temperature = float(day.surface_temperature)
        source_record = json.loads(month.attrs['source_metadata'])[url]
        geometry = xr.Dataset.from_dict(source_record['sigma_geometry'])

    # Apply notebook 01's ROMS transformation at every rho-cell center.
    # Model height is relative to mean sea level. CTD depth is below the sea surface.
    sigma, stretching = geometry.s_rho.values, geometry.Cs_r.values
    h, hc = cast.model_depth, float(geometry.hc)
    if int(geometry.Vtransform) == 1:
        resting_height = hc * sigma + (h - hc) * stretching
        height = resting_height + zeta * (1 + resting_height / h)
    elif int(geometry.Vtransform) == 2:
        fraction = (hc * sigma + h * stretching) / (hc + h)
        height = zeta + (zeta + h) * fraction
    else:
        raise ValueError(f'Unsupported ROMS Vtransform: {int(geometry.Vtransform)}')
    depth = zeta - height
    if not (np.all(np.diff(depth) < 0) and 0 < depth[-1] < depth[0] < h + zeta):
        raise ValueError(f'Invalid native depths for {cast.cast_id}')
    np.testing.assert_allclose(depth[0], bottom_depth)
    np.testing.assert_allclose(depth[0], cast.target_depth)

    with xr.open_dataset(
        url, engine='netcdf4', decode_times=False, decode_coords=False,
        create_default_indexes=False,
    ) as source:
        time_dim = source.temp.dims[0]
        fields = ['temp', 'salt']
        if 'time_run' in source:
            fields.append('time_run')
        column = source[fields].isel({time_dim: index, **cell}).load()
        profile = xr.decode_cf(column)

    if pd.Timestamp(profile[time_dim].values) != date:
        raise ValueError(f'The UCSC source timestamp changed for {date.date()}')
    if 'time_run' in profile and pd.Timestamp(profile.time_run.values) != run:
        raise ValueError(f'The UCSC source run changed for {date.date()}')

    temperature = profile.temp.values
    salinity = profile.salt.values
    np.testing.assert_allclose(profile.s_rho.values, sigma)
    np.testing.assert_allclose(temperature[[0, -1]], [bottom_temperature, surface_temperature])
    np.testing.assert_allclose(salinity[0], bottom_salinity)
    profile = profile.assign_coords(depth=('s_rho', depth, {'units': 'm', 'positive': 'down'}))
    profile.attrs = {'source_url': url, 'source_index': index}
    profile_path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=profile_path.parent) as folder:
        temporary = Path(folder) / profile_path.name
        profile.drop_encoding().to_netcdf(temporary)
        temporary.replace(profile_path)
    return pd.DataFrame({'depth': depth, 'temperature': temperature, 'salinity': salinity})
