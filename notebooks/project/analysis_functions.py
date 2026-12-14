# Read WOD casts, compare them with model fields and summarize conditions at each cast

from pathlib import Path
import sys

import cartopy.crs as ccrs
from cartopy.io import shapereader
import geopandas as gpd
import gsw
from IPython.display import display
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Geod, Transformer
from scipy.interpolate import griddata
from scipy.spatial import QhullError
import shapely
from shapely.geometry import box
import xarray as xr

from model_readers import read_ucsc_profile


DEPENDENCIES = Path(__file__).resolve().parent / '.dependencies'
sys.path.insert(0, str(DEPENDENCIES))
sys.dont_write_bytecode = True
from wodpy.wod import WodProfile #WOD's supplied python libraries


def number_or_missing(text):
    try:
        return float(text)
    except ValueError:
        return np.nan


class RawProfile(WodProfile):
    # Read nonnumeric WOD samples as missing and keep the original quality flags

    def _interpret_data(self, stream, fields, destination):
        for field in fields:
            if field[2] is float:
                field[2] = number_or_missing
            elif field[0] in ('Depth error code', 'Originator depth error flag',
                              'Value quality control flag', 'Value originator flag'):
                field[2] = str
        return super()._interpret_data(stream, fields, destination)


wod_variables = {1: 'temperature', 2: 'salinity', 3: 'oxygen'}


def read_measurements(cast):
    # Read the profile at its saved file position.
    # Keep measurements from variables with an accepted WOD profile flag.
    with Path(cast.source_path).open(encoding='ascii', newline='') as stream:
        stream.seek(int(cast.byte_offset))
        profile = RawProfile(stream)
    levels = profile.profile_data
    values = pd.DataFrame({'depth': [level.get('Depth') for level in levels]})
    for name in wod_variables.values():
        values[name] = np.nan
    for index, variable in enumerate(profile.primary_header['variables']):
        name = wod_variables.get(variable['Variable code'])
        if name is None or getattr(cast, f'{name}_profile_flag', None) != 0:
            continue
        measurements = []
        for level in levels:
            samples = level.get('variables', [])
            sample = samples[index] if index < len(samples) else {}
            value = sample.get('Value')
            if name == 'oxygen' and sample.get('Value quality control flag') != '0':
                value = None
            measurements.append(value)
        values[name] = measurements
    values['oxygen'] = values['oxygen'].where(values['oxygen'] >= 0)
    if cast.temperature_scale == 102:
        values['temperature'] = values['temperature'] / 1.00024  # IPTS-68 to ITS-90
    return values.astype(float)


labels = {
    'temperature': 'Potential temperature (°C)',
    'in_situ_temperature': 'In-situ temperature (°C)',
    'salinity': 'Practical Salinity (PSS-78)',
    'spiciness': 'Spiciness0 (kg m\u207b\u00b3)',
    'oxygen': 'Dissolved oxygen (mmol m\u207b\u00b3)',
}
source_names = {'CTD': 'WOD CTD', 'GLD': 'WOD glider'}
plot_groups = {'wod': ['CTD', 'GLD']}
plot_titles = {'wod': 'WOD CTDs and gliders'}
source_colors = {'CTD': '#0072B2', 'GLD': '#D55E00'}
plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'savefig.dpi': 300, 'ps.fonttype': 42,
})


def interpolate_profile(depth, values, target_depths, max_depth_gap=2):
    # Missing depth or value -> skip sample
    profile = pd.DataFrame({'depth': depth, 'value': values}).dropna()
    # Average repeated measurements at the same depth
    profile = profile.groupby('depth')['value'].mean()
    # At least two distinct depths per variable
    if len(profile) < 2:
        return np.full(len(target_depths), np.nan)

    measured_depths = profile.index.to_numpy()
    measured_values = profile.to_numpy()
    # Exact depth -> measured value
    # Between samples -> linear average weighted toward the closer sample
    # Outside measured depths -> NaN
    interpolated = np.interp(
        target_depths, measured_depths, measured_values, left=np.nan, right=np.nan
    )

    for depth_index, target_depth in enumerate(target_depths):
        shallower_depths = measured_depths[measured_depths <= target_depth]
        deeper_depths = measured_depths[measured_depths >= target_depth]
        if len(shallower_depths) == 0 or len(deeper_depths) == 0:
            continue  # Already missing from np.interp
        # Full gap between bracketing WOD samples, 2 m max in notebook 04
        depth_gap = deeper_depths.min() - shallower_depths.max()
        if depth_gap > max_depth_gap:
            interpolated[depth_index] = np.nan
    return interpolated


def load_wod_catalog(raw_wod_dir, first_date, last_date, west, east, south, north, output_dir):
    # Scan WOD headers for casts within the study dates and bounds.
    # Save each file position so the measurements can be read after matching.

    rows = []
    counts = []
    for path in sorted(raw_wod_dir.glob('ocldb*.*')):
        instrument = path.suffix[1:]
        if instrument.startswith('GLD'):
            instrument = 'GLD'
        if instrument not in ['CTD', 'GLD', 'XBT', 'MBT']:
            continue
        file_size = path.stat().st_size
        source_path = str(path)
        total = missing_time = 0
        with path.open(encoding='ascii', newline='') as stream:
            while stream.tell() < file_size:
                offset = stream.tell()
                profile = RawProfile(stream, load_profile_data=False)
                header = profile.primary_header
                total += 1
                hour = header.get('Time')
                if hour is None or not np.isfinite(hour) or not 0 <= hour <= 24:
                    missing_time += 1
                    continue
                try:
                    time = pd.Timestamp(year=header['Year'], month=header['Month'],
                                        day=header['Day']) + pd.Timedelta(hours=hour)
                except ValueError:
                    missing_time += 1
                    continue
                latitude, longitude = header['Latitude'], header['Longitude']
                if not first_date <= time.normalize() <= last_date:
                    continue
                if not (south <= latitude <= north and west <= longitude <= east):
                    continue
                flags = dict.fromkeys(wod_variables.values())
                scales = {'temperature': None, 'salinity': None}
                for variable in header['variables']:
                    name = wod_variables.get(variable['Variable code'])
                    if name is None:
                        continue
                    flags[name] = variable['Quality control flag for variable']
                    for metadata in variable['metadata']:
                        if metadata['Variable-specific code'] == 3:
                            scales[name] = metadata['Value']
                            break
                rows.append(dict(
                    cast_id=f"wod:{header['WOD unique cast number']}", source=instrument,
                    instrument_type=instrument, cast_time=time, cast_date=str(time.date()),
                    latitude=latitude, longitude=longitude, position_source='observed',
                    source_path=source_path, byte_offset=offset,
                    temperature_profile_flag=flags['temperature'],
                    salinity_profile_flag=flags['salinity'], oxygen_profile_flag=flags['oxygen'],
                    temperature_scale=scales['temperature'], salinity_scale=scales['salinity']))
        counts.append(dict(file=path.name, profiles=total, missing_time=missing_time))
        print(f'{path.name}: {total:,} profiles; {missing_time:,} missing times', flush=True)
    casts = pd.DataFrame(rows)
    if casts.empty:
        raise ValueError('No timed WOD profiles overlap the model period and region.')
    if not casts.cast_id.is_unique:
        raise ValueError('Repeated WOD cast IDs in the raw inputs.')
    raw_counts = pd.DataFrame(counts)
    raw_counts.to_csv(output_dir / 'raw_wod_inventory_counts.csv', index=False)
    display(casts.groupby('instrument_type').size().rename('profiles'))

    return casts


def compare_profiles(casts, model_values, output_dir, model_key, max_depth_gap=2, workers=4):
    # Compare observations at the matched model depth and save CTD buoyancy profiles.
    # CTDs and gliders use bracketed depths. XBTs and MBTs require an exact depth.
    comparison_depths = casts['target_depth'].to_numpy().reshape(-1, 1)
    model_latitudes = casts['model_latitude'].to_numpy().reshape(-1, 1)
    model_longitudes = casts['model_longitude'].to_numpy().reshape(-1, 1)
    model_pressure = gsw.p_from_z(-comparison_depths, model_latitudes)
    model_absolute_salinity = gsw.SA_from_SP(
        model_values['salinity'], model_pressure, model_longitudes, model_latitudes
    )
    model_conservative_temperature = gsw.CT_from_pt(model_absolute_salinity, model_values['temperature'])
    model_values['spiciness'] = gsw.spiciness0(model_absolute_salinity, model_conservative_temperature)
    # ACCESS supplies in-situ temperature. UCSC supplies potential temperature at 0 dbar.
    if 'in_situ_temperature' not in model_values:
        model_values['in_situ_temperature'] = gsw.t_from_CT(
            model_absolute_salinity, model_conservative_temperature, model_pressure
        )
    observed = {name: np.full((len(casts), 1), np.nan) for name in model_values}
    buoyancy_profiles = {}
    temperature_only_rows = []

    # Decode profiles in worker processes and consume them in the original cast order.
    measurements = Parallel(n_jobs=workers, prefer='processes', return_as='generator')(
        delayed(read_measurements)(cast) for _, cast in casts.iterrows()
    )
    for (cast_index, cast), values in zip(casts.iterrows(), measurements, strict=True):
        depth = values['depth'].to_numpy()
        measured_temperature = values['temperature'].to_numpy()
        # if cast.instrument_type in ['XBT', 'MBT']:
        #     # No interpolation or nearest-depth substitution for bathythermographs
        #     at_target = depth == cast.target_depth
        #     measured = values.loc[at_target, 'temperature'].mean()
        #     model_temperature = model_values['in_situ_temperature'][cast_index, 0]
        #     temperature_only_rows.append(dict(
        #         cast_id=cast.cast_id, instrument_type=cast.instrument_type,
        #         cast_date=cast.cast_date, latitude=cast.latitude, longitude=cast.longitude,
        #         target_depth=cast.target_depth, measured_temperature=measured,
        #         model_temperature=model_temperature,
        #         difference=model_temperature - measured,
        #         matched_depth=bool(at_target.any()),
        #     ))
        #     continue
        pressure = gsw.p_from_z(-depth, cast.latitude)
        salinity = values['salinity'].to_numpy()
        absolute_salinity = gsw.SA_from_SP(salinity, pressure, cast.longitude, cast.latitude)
        potential_temperature = gsw.pt0_from_t(absolute_salinity, measured_temperature, pressure)
        conservative_temperature = gsw.CT_from_pt(absolute_salinity, potential_temperature)
        quantities = {'temperature': potential_temperature, 'in_situ_temperature': measured_temperature,
                      'salinity': salinity,
                      'spiciness': gsw.spiciness0(absolute_salinity, conservative_temperature)}
        if 'oxygen' in model_values:
            # WOD reports µmol/kg. Use in-situ density to match WOMBAT in mmol/m3
            density = gsw.rho(absolute_salinity, conservative_temperature, pressure)
            quantities['oxygen'] = values['oxygen'].to_numpy() * density / 1000
        # Each WOD variable at the model cell-center depth
        for variable in model_values:
            observed[variable][cast_index] = interpolate_profile(depth, quantities[variable], [cast.target_depth], max_depth_gap)
        if cast.instrument_type == 'CTD':
            buoyancy = -9.81 * gsw.sigma0(absolute_salinity, conservative_temperature) / 1020
            profile = pd.Series(buoyancy, index=depth).dropna()
            profile = profile.loc[profile.index.notna() & (profile.index >= 0)]
            buoyancy_profiles[cast.cast_id] = profile.groupby(level=0).mean()

    temperature_only = pd.DataFrame(temperature_only_rows, columns=[
        'cast_id', 'instrument_type', 'cast_date', 'latitude', 'longitude', 'target_depth',
        'measured_temperature', 'model_temperature', 'difference', 'matched_depth'])
    temperature_only.to_csv(output_dir / 'temperature_only_comparison.csv', index=False)
    for instrument, pairs in temperature_only.groupby('instrument_type'):
        differences = pairs['difference'].dropna()
        rmse = np.sqrt(np.mean(differences ** 2)) if len(differences) else np.nan
        print(f'{instrument}: {len(differences)} in-situ temperature pairs; RMSE = {rmse} °C')

    # Save one coverage flag per cast, including missing dates and unbracketed depths
    for name in model_values:
        casts[f'{name}_observed_at_target'] = np.isfinite(observed[name][:, 0])
    casts.to_csv(output_dir / f'{model_key}_cast_matching.csv', index=False)

    coverage_columns = [f'{name}_observed_at_target' for name in model_values]
    coverage_summary = casts.groupby('source')[coverage_columns].sum()
    coverage_summary.insert(0, 'spatially_matched_casts', casts.groupby('source').size())
    coverage_summary = coverage_summary.reset_index()
    display(coverage_summary)
    coverage_summary.to_csv(output_dir / 'ctd_depth_coverage.csv', index=False)

    return observed, buoyancy_profiles, temperature_only


def save_ucsc_pcm_inputs(casts, observed, model_values, buoyancy_profiles, output_dir,
                         west, east, south, north, max_depth_gap, surface_limit):
    pcm_inputs = {
        'model_name': 'ucsc_physical',
        'casts': casts,
        'observed': observed,
        'model_values': model_values,
        'buoyancy_profiles': buoyancy_profiles,
        'max_depth_gap': max_depth_gap,
        'surface_limit': surface_limit,
        'study_bounds': (west, east, south, north),
    }
    pcm_input_path = output_dir / 'pcm_inputs.pkl'
    pd.to_pickle(pcm_inputs, pcm_input_path)
    print('Saved PCM inputs:', pcm_input_path)


def bottom_pairs(casts, observed, model_values, variable):
    # One row per cast, one shared target depth
    pairs = casts[['cast_id', 'source']].copy()
    pairs['observed'] = observed[variable][:, 0]
    pairs['modeled'] = model_values[variable][:, 0]
    # CTD and glider pairs with both values finite
    finite = np.isfinite(pairs['observed']) & np.isfinite(pairs['modeled'])
    pairs = pairs.loc[finite & pairs['source'].isin(source_names)].copy()
    # Model minus WOD, positive when the model value is higher
    pairs['error'] = pairs['modeled'] - pairs['observed']
    return pairs


def summarize_comparison(casts, observed, model_values, output_dir):
    result_columns = [
        'cast_id', 'source', 'cast_time', 'cast_date', 'latitude', 'longitude',
        'eta', 'xi', 'distance_km', 'target_depth', 'model_product',
    ]
    results = casts[result_columns].copy()
    # Satellite associations and the depth summary use the original hydrographic fields.
    comparison_variables = [name for name in model_values if name != 'in_situ_temperature']
    for variable in comparison_variables:
        differences = model_values[variable][:, 0] - observed[variable][:, 0]
        results[f'{variable}_difference'] = differences

    difference_columns = [f'{variable}_difference' for variable in comparison_variables]
    results = results.dropna(subset=difference_columns, how='all')
    display(results.groupby('source')[difference_columns].count())
    results.to_csv(output_dir / 'deepest_layer_differences.csv', index=False)

    rmse_rows = []
    for variable in model_values:
        pairs = bottom_pairs(casts, observed, model_values, variable)
        if variable == 'oxygen':
            pairs.to_csv(output_dir / 'bottom_oxygen_pairs.csv', index=False)
        groups = {'All': pairs}
        for source, name in source_names.items():
            groups[name] = pairs.loc[pairs['source'].eq(source)]

        for name, group in groups.items():
            rmse = np.sqrt((group['error'] ** 2).mean())
            r_squared = np.nan
            # Pearson correlation needs at least two distinct values on each axis.
            if len(group) >= 2 and group['observed'].nunique() > 1 and group['modeled'].nunique() > 1:
                r_squared = group['observed'].corr(group['modeled']) ** 2
            rmse_rows.append({
                'Source': name,
                'Variable': labels[variable],
                'RMSE': rmse,
                'Paired casts': len(group),
                'Pearson r\u00b2': r_squared,
            })
    rmse_summary = pd.DataFrame(rmse_rows)
    display(rmse_summary.round(3))
    rmse_summary.to_csv(output_dir / 'deepest_layer_rmse.csv', index=False)

    depth_summary = results.groupby('source')['target_depth'].agg(
        paired_casts='count', minimum_m='min', median_m='median', maximum_m='max',
    )
    display(depth_summary.round(1))
    depth_summary.to_csv(output_dir / 'paired_depth_summary.csv')

    return results, rmse_summary, depth_summary


def plot_comparison(casts, observed, model_values, results, figure_dir, west, east, south, north, model_label, rmse_summary):
    # Map the matched casts and compare each bottom variable with observations.
    map_crs = ccrs.PlateCarree()
    fig, ax = plt.subplots(
        figsize=(8, 6),
        subplot_kw={'projection': map_crs},
        layout='constrained',
    )
    ax.set_extent([west, east, south, north], crs=map_crs)
    ax.coastlines(resolution='10m', linewidth=0.7)

    for source, source_casts in results.groupby('source'):
        ax.scatter(
            source_casts['longitude'],
            source_casts['latitude'],
            s=15,
            alpha=0.15,
            linewidths=0,
            color=source_colors[source],
            label=f'{source_names[source]} ({len(source_casts):,} casts)',
            transform=map_crs,
        )

    grid = ax.gridlines(draw_labels=True, alpha=0.3)
    grid.top_labels = False
    grid.right_labels = False
    if not results.empty:
        ax.legend(loc='lower left')
    ax.set_title(f'CTDs and gliders paired with {model_label} at the deepest native layer')
    fig.savefig(figure_dir / 'accepted_casts.png', bbox_inches='tight')
    plt.show()

    for variable in ('in_situ_temperature', 'salinity', 'spiciness', 'oxygen'):
        if variable not in model_values:
            continue
        pairs = bottom_pairs(casts, observed, model_values, variable)
        fig, (density, scatter) = plt.subplots(1, 2, figsize=(10, 5), layout='constrained')
        density.axvline(0, color='0.4', linestyle=':', linewidth=1)
        if pairs.empty:
            for ax in (density, scatter):
                ax.text(0.5, 0.5, 'No paired casts', transform=ax.transAxes, ha='center')
        else:
            # Shared bins make the two instrument distributions comparable.
            bins = np.histogram_bin_edges(pairs['error'], bins=30)
            for source, group in pairs.groupby('source'):
                color = source_colors[source]
                density.hist(group['error'], bins=bins, density=True, histtype='step',
                             linewidth=1.8, color=color, label=source_names[source])
                scatter.scatter(group['observed'], group['modeled'], s=12, alpha=0.25,
                                linewidths=0, color=color, rasterized=True)
            density.legend(loc='upper right')
            values = pairs[['observed', 'modeled']].to_numpy()
            lower, upper = values.min(), values.max()
            # Leave a visible 1:1 reference even for a single pair of equal values.
            padding = 0.05 * (upper - lower if upper > lower else max(abs(lower), 1))
            limits = (lower - padding, upper + padding)
            scatter.plot(limits, limits, ':', color='0.4')
            scatter.set(xlim=limits, ylim=limits)

        quantity, units = labels[variable].removesuffix(')').rsplit(' (', 1)
        density.set(xlabel=f'Model − observed ({units})', ylabel='Probability density')
        scatter.set(xlabel=f'Observed ({units})', ylabel=f'Modeled ({units})', aspect='equal')
        scores = rmse_summary.loc[rmse_summary['Variable'].eq(labels[variable])]
        rmse_lines = []
        correlation_lines = []
        for _, row in scores.iterrows():
            rmse = f"{row['RMSE']:.3g}" if pd.notna(row['RMSE']) else 'N/A'
            r_squared = format(row['Pearson r\u00b2'], '.2f') if pd.notna(row['Pearson r\u00b2']) else 'N/A'
            rmse_lines.append(f"{row['Source']}: {rmse}")
            correlation_lines.append(f"{row['Source']}: {r_squared} (n={row['Paired casts']:,})")
        for ax, heading, lines in ((density, f'RMSE ({units})', rmse_lines),
                                   (scatter, 'Pearson r$^2$', correlation_lines)):
            ax.text(0.025, 0.975, heading + '\n' + '\n'.join(lines),
                    transform=ax.transAxes, va='top', fontsize=9, fontweight='bold',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        fig.suptitle(f'{model_label} · {quantity} at the deepest model level')
        fig.savefig(figure_dir / f'bottom_{variable}_skill.png', bbox_inches='tight')
        plt.show()


def plot_ucsc_profiles(casts, results, model_directory, figure_dir, model_label):
    """Plot one full native ROMS and WOD profile per instrument with a paired cast."""

    for instrument, paired in results.groupby('source', sort=False):
        cast_id = paired.iloc[0].cast_id
        cast = casts.loc[casts.cast_id.eq(cast_id)].iloc[0]
        model = read_ucsc_profile(cast, model_directory)
        obs = read_measurements(cast)
        obs = obs.loc[np.isfinite(obs.depth) & obs.depth.ge(0)].sort_values('depth')

        # WOD measures in-situ temperature. ROMS archives potential temperature.
        p = gsw.p_from_z(-model.depth, cast.model_latitude)
        sa = gsw.SA_from_SP(model.salinity, p, cast.model_longitude, cast.model_latitude)
        ct = gsw.CT_from_pt(sa, model.temperature)
        model['in_situ_temperature'] = gsw.t_from_CT(sa, ct, p)
        model['spiciness'] = gsw.spiciness0(sa, ct)
        p = gsw.p_from_z(-obs.depth, cast.latitude)
        sa = gsw.SA_from_SP(obs.salinity, p, cast.longitude, cast.latitude)
        obs['in_situ_temperature'] = obs.temperature
        obs['spiciness'] = gsw.spiciness0(sa, gsw.CT_from_t(sa, obs.temperature, p))

        variables = ['in_situ_temperature', 'salinity', 'spiciness']
        fig, axes = plt.subplots(1, len(variables), figsize=(12, 5),
                                 sharey=True, layout='constrained')
        for ax, name in zip(axes, variables):
            ax.plot(model[name], model.depth, '.-', color='0.25', label=model_label)
            ax.plot(obs[name], obs.depth, '-', linewidth=1.2, color=source_colors[instrument],
                    label=source_names[instrument])
            ax.set_xlabel(labels[name])
            ax.grid(alpha=0.25)
        measured_depths = obs.dropna(subset=variables, how='all').depth
        axes[0].set_ylim(max(model.depth.max(), measured_depths.max()), 0)
        axes[0].set_ylabel('Depth below sea surface (m)')
        axes[0].legend(fontsize=9)
        fig.suptitle(f'{model_label} · {cast_id} · {cast.cast_date} UTC')
        fig.savefig(Path(figure_dir) / f'profile_{instrument}.png', bbox_inches='tight')
        plt.show()


def environmental_analysis(results, latitude_grid, longitude_grid, wet_grid, wind_dir, chlorophyll_dir, output_dir, figure_dir, west, east, south, north, model_label):
    # Match wind and chlorophyll to the cells sampled by each cast.
    # Compare the environmental conditions with each available model error.
    if results.empty:
        raise ValueError('No CTDs bracket the deepest model depth. PCM can still use its saved inputs; satellite correlations have no paired observations.')
    conditions = results.set_index('cast_id')
    cast_times = conditions['cast_time']

    map_margin = box(west - 2, south - 2, east + 2, north + 2)
    coast_path = shapereader.natural_earth('10m', 'physical', 'coastline')
    coastlines = gpd.read_file(coast_path, bbox=map_margin.bounds)
    coastlines = coastlines.clip(map_margin)
    merged_coast = shapely.line_merge(coastlines.geometry.union_all())
    coast_lines = gpd.GeoSeries(shapely.get_parts(merged_coast), crs=coastlines.crs)

    land_path = shapereader.natural_earth('10m', 'physical', 'land')
    land_shapes = gpd.read_file(land_path, bbox=map_margin.bounds)
    land = land_shapes.clip(map_margin).geometry.union_all()

    # Use these map coordinates for wind and chlorophyll later too
    center_latitude = (south + north) / 2
    center_longitude = (west + east) / 2
    local_crs = f'+proj=aeqd +lat_0={center_latitude} +lon_0={center_longitude} +datum=WGS84 +units=m'
    to_local = Transformer.from_crs('EPSG:4326', local_crs, always_xy=True)
    to_geographic = Transformer.from_crs(local_crs, 'EPSG:4326', always_xy=True)
    geodesic = Geod(ellps='WGS84')

    coast_lines_m = coast_lines.to_crs(local_crs)
    mainland_index = coast_lines_m.length.idxmax()
    mainland = coast_lines.loc[mainland_index]
    mainland_m = coast_lines_m.loc[mainland_index]

    # wet study-area cells plus all retained cast matches
    study_grid = wet_grid & (latitude_grid >= south) & (latitude_grid <= north)
    study_grid &= (longitude_grid >= west) & (longitude_grid <= east)
    direction_cells = study_grid.copy()
    direction_cells[conditions['eta'], conditions['xi']] = True
    grid_rows, grid_columns = np.where(direction_cells)

    local_x, local_y = to_local.transform(
        longitude_grid[grid_rows, grid_columns], latitude_grid[grid_rows, grid_columns]
    )
    cell_points = shapely.points(local_x, local_y)
    distance_along_coast = shapely.line_locate_point(mainland_m, cell_points)

    # Estimate the local tangent using points one metre before and after the match
    before = shapely.line_interpolate_point(mainland_m, np.maximum(distance_along_coast - 1, 0))
    after = shapely.line_interpolate_point(mainland_m, np.minimum(distance_along_coast + 1, mainland_m.length))
    coast_angle = np.arctan2(shapely.get_x(after) - shapely.get_x(before),
                           shapely.get_y(after) - shapely.get_y(before))

    # Take a 1 m step along the tangent to get its bearing from true north
    coast_points = shapely.line_interpolate_point(mainland_m, distance_along_coast)
    coast_x, coast_y = shapely.get_x(coast_points), shapely.get_y(coast_points)
    coast_longitude, coast_latitude = to_geographic.transform(coast_x, coast_y)
    tangent_longitude, tangent_latitude = to_geographic.transform(
        coast_x + np.sin(coast_angle), coast_y + np.cos(coast_angle)
    )
    bearing, _, _ = geodesic.inv(
        coast_longitude, coast_latitude, tangent_longitude, tangent_latitude
    )

    # Flip anything more than 90 degrees away from southeast
    pointing_northwest = np.cos(np.deg2rad(bearing - 135)) < 0
    bearing = np.where(pointing_northwest, bearing + 180, bearing) % 360
    # unit vector: east = sin(bearing), north = cos(bearing)
    bearing_radians = np.deg2rad(bearing)
    east_part = np.sin(bearing_radians)
    north_part = np.cos(bearing_radians)

    coast_east_grid = np.full(latitude_grid.shape, np.nan)
    coast_north_grid = np.full(latitude_grid.shape, np.nan)
    coast_bearing_grid = np.full(latitude_grid.shape, np.nan)
    coast_east_grid[grid_rows, grid_columns] = east_part
    coast_north_grid[grid_rows, grid_columns] = north_part
    coast_bearing_grid[grid_rows, grid_columns] = bearing
    print(f'Coastal directions calculated for {len(grid_rows):,} wet model cells.')

    cast_grid_rows = conditions['eta'].to_numpy()
    cast_grid_columns = conditions['xi'].to_numpy()
    conditions['coast_east'] = coast_east_grid[cast_grid_rows, cast_grid_columns]
    conditions['coast_north'] = coast_north_grid[cast_grid_rows, cast_grid_columns]
    conditions['coast_bearing_degrees'] = coast_bearing_grid[cast_grid_rows, cast_grid_columns]

    # Thin the arrows out so the map is readable
    arrows = pd.DataFrame({
        'longitude': longitude_grid[grid_rows, grid_columns],
        'latitude': latitude_grid[grid_rows, grid_columns],
        'bearing': coast_bearing_grid[grid_rows, grid_columns],
    })
    tiles = np.floor(arrows[['longitude', 'latitude']] / 0.15)
    arrows = arrows.loc[~tiles.duplicated()]

    # Same 14 km length for every arrow, just for display
    arrow_lon = arrows['longitude'].to_numpy()
    arrow_lat = arrows['latitude'].to_numpy()
    arrow_lengths_m = np.full(len(arrows), 14000.0)
    end_lon, end_lat, _ = geodesic.fwd(
        arrow_lon, arrow_lat, arrows['bearing'].to_numpy(), arrow_lengths_m
    )
    arrow_east = end_lon - arrow_lon
    arrow_north = end_lat - arrow_lat

    data_crs = ccrs.PlateCarree()
    for group, sources in plot_groups.items():
        plot_data = conditions.loc[conditions['source'].isin(sources)]
        fig, ax = plt.subplots(figsize=(8, 6), layout='constrained', subplot_kw={'projection': data_crs})
        ax.set_extent([west, east, south, north], crs=data_crs)
        ax.add_geometries([land], data_crs, facecolor='0.93', edgecolor='0.65', linewidth=0.5)
        ax.add_geometries([mainland], data_crs, facecolor='none', edgecolor='0.15', linewidth=1.2)
        ax.scatter(plot_data['longitude'], plot_data['latitude'], s=4, color='0.4', alpha=0.12, linewidths=0, transform=data_crs)
        ax.quiver(arrow_lon, arrow_lat, arrow_east, arrow_north, transform=data_crs,
                  angles='xy', scale_units='xy', scale=1, width=0.003, color='#0072B2')
        grid = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.35)
        grid.top_labels = False
        grid.right_labels = False
        ax.set_title(f'{model_label}: positive alongshore direction')
        fig.savefig(figure_dir / f'coastline_{group}.png', bbox_inches='tight')
        plt.show()

    cell_latitudes = xr.DataArray(latitude_grid[grid_rows, grid_columns], dims='cell')
    cell_longitudes = xr.DataArray(longitude_grid[grid_rows, grid_columns] + 360, dims='cell')
    margin = 0.25 / 2  # Half a CCMP grid cell in degrees
    cast_months = pd.to_datetime(cast_times, utc=True).dt.tz_convert(None).dt.to_period('M')
    conditions['wind_monthly'] = np.nan
    example_month = None
    months_found = 0

    # Each CCMP file holds one calendar month of eastward and northward wind
    for month, month_casts in conditions.groupby(cast_months):
        path = wind_dir / f'CCMP_Wind_Analysis_{month:%Y%m}_monthly_mean_V03.1_L4.nc'
        if not path.is_file():
            continue
        with xr.open_dataset(path) as wind:
            times = pd.DatetimeIndex(wind.time.values)
            if len(times) != 1 or times[0].to_period('M') != month:
                raise ValueError(f'Expected one wind field for {month} in {path.name}')
            region = wind[['u', 'v']].isel(time=0).sel(
                latitude=slice(south - margin, north + margin),
                longitude=slice(west + 360 - margin, east + 360 + margin),
            )
            at_cells = region.interp(latitude=cell_latitudes, longitude=cell_longitudes)
            alongshore = (at_cells.u.values * coast_east_grid[grid_rows, grid_columns]
                         + at_cells.v.values * coast_north_grid[grid_rows, grid_columns])

        wind_grid = np.full(latitude_grid.shape, np.nan)
        wind_grid[grid_rows, grid_columns] = alongshore
        conditions.loc[month_casts.index, 'wind_monthly'] = wind_grid[
            month_casts['eta'].to_numpy(), month_casts['xi'].to_numpy()
        ]
        months_found += 1
        if example_month is None:
            example_month = month
            example_wind_grid = wind_grid

    # Coverage counts the single monthly field available at each cast cell
    conditions['wind_monthly_valid_records'] = np.isfinite(conditions['wind_monthly']).astype(int)
    conditions['wind_monthly_expected_records'] = 1
    conditions['wind_monthly_coverage_fraction'] = conditions['wind_monthly_valid_records'].astype(float)
    print(f'CCMP wind: {months_found} of {cast_months.nunique()} cast months available')

    if example_month is not None:
        # Centre the colours on zero to show both alongshore directions
        fig, ax = plt.subplots(
            figsize=(8, 6), layout='constrained', subplot_kw={'projection': data_crs},
        )
        ax.set_extent([west, east, south, north], crs=data_crs)
        wind_map = ax.pcolormesh(
            longitude_grid, latitude_grid, example_wind_grid,
            cmap='RdBu_r', vmin=-8, vmax=8,
            shading='auto', transform=data_crs, rasterized=True,
        )
        ax.add_geometries([land], data_crs, facecolor='0.93', edgecolor='0.65', linewidth=0.5)
        ax.add_geometries([mainland], data_crs, facecolor='none', edgecolor='0.15', linewidth=1)
        ax.quiver(
            arrow_lon, arrow_lat, arrow_east, arrow_north, transform=data_crs,
            angles='xy', scale_units='xy', scale=1, width=0.002, color='0.25',
        )
        fig.colorbar(wind_map, ax=ax, label='Alongshore wind (m s$^{-1}$; + along arrows)', extend='both')
        grid = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.35)
        grid.top_labels = False
        grid.right_labels = False
        ax.set_title(f'{model_label}: monthly mean alongshore wind, {example_month}')
        fig.savefig(figure_dir / f'alongshore_wind_{example_month:%Y%m}.png', bbox_inches='tight')
        plt.show()

    # Project the published OC-CCI monthly pixels and model cells into the same metre grid.
    chlorophyll_files = sorted(chlorophyll_dir.glob('occci_ccs_monthly_??????.nc'))
    if not chlorophyll_files:
        raise FileNotFoundError('Run 03_download_data.ipynb to download monthly OC-CCI chlorophyll.')
    with xr.open_dataset(chlorophyll_files[0]) as first_month:
        longitudes = first_month.lon.values
        latitudes = first_month.lat.values
    pixel_lon, pixel_lat = np.meshgrid(longitudes, latitudes)
    ocean = ~shapely.intersects_xy(land, pixel_lon, pixel_lat)
    ocean_x, ocean_y = to_local.transform(pixel_lon[ocean], pixel_lat[ocean])
    ocean_points = np.column_stack([ocean_x, ocean_y])

    conditions['chlorophyll_monthly'] = np.nan
    chlorophyll_months_found = 0
    for month, month_casts in conditions.groupby(cast_months):
        path = chlorophyll_dir / f'occci_ccs_monthly_{month:%Y%m}.nc'
        if not path.is_file():
            continue
        with xr.open_dataset(path) as source:
            times = pd.DatetimeIndex(source.time.values)
            if len(times) != 1 or times[0].to_period('M') != month:
                raise ValueError(f'Expected one chlorophyll field for {month} in {path.name}')
            if not np.array_equal(source.lon.values, longitudes) or not np.array_equal(source.lat.values, latitudes):
                raise ValueError(f'Chlorophyll grid changed in {path.name}')
            field = source.chlor_a.isel(time=0).transpose('lat', 'lon').values
        chlorophyll_months_found += 1

        # Restrict interpolation to valid ocean pixels. Missing values outside their convex hull stay missing.
        ocean_values = field[ocean]
        valid = np.isfinite(ocean_values)
        if np.count_nonzero(valid) < 3:
            continue
        rows = month_casts['eta'].to_numpy()
        columns = month_casts['xi'].to_numpy()
        cell_x, cell_y = to_local.transform(longitude_grid[rows, columns], latitude_grid[rows, columns])
        try:
            values = griddata(ocean_points[valid], ocean_values[valid], np.column_stack([cell_x, cell_y]),
                              method='linear', fill_value=np.nan)
        except QhullError:
            continue  # Collinear pixels cannot define a two-dimensional interpolation.
        conditions.loc[month_casts.index, 'chlorophyll_monthly'] = values

    conditions['chlorophyll_monthly_valid_records'] = np.isfinite(conditions['chlorophyll_monthly']).astype(int)
    conditions['chlorophyll_monthly_expected_records'] = 1
    conditions['chlorophyll_monthly_coverage_fraction'] = conditions['chlorophyll_monthly_valid_records'].astype(float)
    print(f'OC-CCI chlorophyll: {chlorophyll_months_found} of {cast_months.nunique()} cast months available')

    window_labels = {'wind_monthly': 'Cast month (CCMP)', 'chlorophyll_monthly': 'Cast month (OC-CCI)'}
    variables = [name for name in labels if f'{name}_difference' in results]

    def plot_correlations(plot_data, group, predictor, title, xlabel, color):
        # Use the same pairs for each scatterplot and its Pearson correlation.
        fig, axes = plt.subplots(len(variables), 1, figsize=(4, 3 * len(variables)),
                                 squeeze=False, layout='constrained')
        table_rows = []
        for row, variable in enumerate(variables):
            ax = axes[row, 0]
            difference_column = f'{variable}_difference'
            paired = plot_data[[predictor, difference_column]].dropna()
            correlation = np.nan
            if len(paired) >= 2 and paired[predictor].nunique() > 1 and paired[difference_column].nunique() > 1:
                correlation = paired[predictor].corr(paired[difference_column])
            table_rows.append(dict(variable=variable, window=predictor, pearson_r=correlation, n=len(paired)))

            ax.scatter(paired[predictor], paired[difference_column], s=11, color=color, alpha=0.12, linewidths=0)
            correlation_label = f'{correlation:.2f}' if np.isfinite(correlation) else 'unavailable'
            ax.text(0.97, 0.96, f'r = {correlation_label}\nn = {len(paired):,}',
                    transform=ax.transAxes, ha='right', va='top',
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.85})
            ax.axhline(0, color='0.4', linewidth=0.7, linestyle=':')
            ax.text(0.03, 0.96, f'({chr(97 + row)})', transform=ax.transAxes, va='top')
            ax.grid(alpha=0.2)
            ax.set_ylabel(f'Model − observed\n{labels[variable]}', fontsize=10)
        axes[0, 0].set_title(window_labels[predictor])
        axes[-1, 0].set_xlabel(xlabel)
        fig.suptitle(f'{model_label}: {title.lower()} and deepest-layer differences')
        fig.savefig(figure_dir / f'{title.lower()}_difference_{group}.png', bbox_inches='tight')
        plt.show()
        return pd.DataFrame(table_rows)

    for group, sources in plot_groups.items():
        plot_data = conditions.loc[conditions['source'].isin(sources)]
        wind_correlations = plot_correlations(
            plot_data, group, 'wind_monthly', 'Wind', 'Alongshore wind (m s$^{-1}$)', '#0072B2',
        )
        chlorophyll_correlations = plot_correlations(
            plot_data, group, 'chlorophyll_monthly', 'Chlorophyll', 'Chlorophyll-a (mg m$^{-3}$)', '#D55E00',
        )
        correlations = pd.concat([wind_correlations, chlorophyll_correlations], ignore_index=True)
        correlations.to_csv(output_dir / f'{group}_correlations.csv', index=False)
        print(plot_titles[group])
        display(correlations.round({'pearson_r': 3}))
    # save outputs for future analyses
    conditions.to_csv(output_dir / 'combined_cast_results.csv')

    return conditions
