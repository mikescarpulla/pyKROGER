"""Plots a data set in the format of loops.loop_extract (used by every KROGER
window, and usable from scripts).  MATLAB: core/KROGER_plot_extracted.m.

  no axis      the value as text
  one axis     a curve; one curve per item when extracted.separate_items
               (legend with the item names); a histogram (outline of the
               bars) when the data set has bin edges (bin_lower, bin_upper)
  two axes     a surface; one surface per item when separate
scales (dict or Struct): log_x, log_y, log_data (default all False except
log_data), reverse_x (x decreases to the right, e.g. temperature during
cooling).  On a log data scale a curve that is negative everywhere is drawn
as its magnitude, the negative points of other curves are left out, and the
legend says so; a log axis spanning less than a decade gets whole-decade
limits, and a linear axis of a constant curve a range of +-1 % around it.
"""

import re

import numpy as np


def _flag(scales, name, default):
    if scales is None:
        return default
    value = scales.get(name, default) if hasattr(scales, 'get') else getattr(scales, name, default)
    return bool(value)


def _axis_label(extracted, index):
    name = extracted.axis_names[index]
    units = extracted.axis_units[index]
    return f'{name} ({units})' if units else name


def _held_text(extracted):
    parts = []
    for name, value in zip(extracted.get('fixed_names', []), extracted.get('fixed_values', [])):
        parts.append(f'{name} = {value}' if isinstance(value, str) else f'{name} = {float(value):.4g}')
    return ', '.join(parts)


def _histogram_steps(lower_edges, upper_edges, values, use_log):
    lower_edges = np.ravel(lower_edges)
    upper_edges = np.ravel(upper_edges)
    values = np.ravel(values).astype(float)
    x_steps = np.empty(2 * values.size)
    y_steps = np.empty(2 * values.size)
    x_steps[0::2] = lower_edges
    x_steps[1::2] = upper_edges
    y_steps[0::2] = values
    y_steps[1::2] = values
    if use_log:
        y_steps[y_steps <= 0] = np.nan
    return x_steps, y_steps


def _readable_limits(axes, data, use_log):
    values = np.asarray(data, dtype=float)
    values = values[np.isfinite(values)]
    if use_log:
        values = values[values > 0]
    if values.size == 0:
        return
    low = values.min()
    high = values.max()
    if use_log and high / low < 10:
        lower = 10 ** np.floor(np.log10(low))
        upper = 10 ** np.ceil(np.log10(high))
        if upper <= lower:
            upper = 10 * lower
        axes.set_ylim(lower, upper)
    elif not use_log and high != 0 and (high - low) <= 1e-6 * max(abs(low), abs(high)):
        middle = (low + high) / 2
        axes.set_ylim(sorted([0.99 * middle, 1.01 * middle]))


def plot_extracted(figure, extracted, scales=None):
    """Draws the data set on the matplotlib figure (cleared first); returns the axes."""
    from matplotlib import colormaps
    log_x = _flag(scales, 'log_x', False)
    log_y = _flag(scales, 'log_y', False)
    log_data = _flag(scales, 'log_data', True)
    figure.clear()
    num_axes = len(extracted.axis_names)
    separate = bool(extracted.get('separate_items', False))
    item_labels = list(extracted['items']) if separate else [extracted.label]
    num_items = len(item_labels)
    legend_labels = list(item_labels)
    noted = False
    data_label = f'{extracted.label} ({extracted.units})'
    colors = colormaps['tab10'](np.arange(max(num_items, 1)) % 10)
    is_histogram = 'bin_lower' in extracted and num_axes == 1
    drawn = np.asarray(extracted.data, dtype=float)
    if num_axes == 0:
        axes = figure.add_subplot(111)
        values = '  '.join(f'{v:.6g}' for v in np.ravel(extracted.data))
        axes.text(0.5, 0.5, f'{extracted.label} = {values} {extracted.units}', ha='center', va='center', transform=axes.transAxes)
        axes.set_axis_off()
    elif is_histogram:
        axes = figure.add_subplot(111)
        data = np.reshape(extracted.data, (-1, num_items))
        for item in range(num_items):
            x_steps, y_steps = _histogram_steps(extracted.bin_lower, extracted.bin_upper, data[:, item], log_data)
            axes.plot(x_steps, y_steps, '-', linewidth=1.5, color=colors[item])
        axes.set_xlabel(_axis_label(extracted, 0))
        axes.set_ylabel(data_label)
        axes.set_xscale('log' if log_x else 'linear')
        axes.set_yscale('log' if log_data else 'linear')
        axes.grid(True)
    elif num_axes == 1:
        axes = figure.add_subplot(111)
        data = np.array(np.reshape(extracted.data, (-1, num_items)), dtype=float)
        if log_data:
            for item in range(num_items):
                values = data[:, item].copy()
                finite = values[np.isfinite(values)]
                if np.any(values < 0) and np.all(finite <= 0):
                    data[:, item] = -values
                    legend_labels[item] = item_labels[item] + ' (negative: magnitude shown)'
                    noted = True
                elif np.any(values <= 0):
                    data[values <= 0, item] = np.nan
                    if np.any(values < 0):
                        legend_labels[item] = item_labels[item] + ' (negative values not shown)'
                        noted = True
        drawn = data
        # an item named '<name> (equilibrium)' or '<name> (ambient equilibrium)'
        # is drawn dashed in the colour of <name>
        item_colors = []
        is_equilibrium = []
        color_index = 0
        for item in range(num_items):
            base = re.sub(r' \((ambient )?equilibrium\)$', '', item_labels[item])
            equilibrium = base != item_labels[item]
            partner = item_labels[:item].index(base) if base in item_labels[:item] else None
            is_equilibrium.append(equilibrium)
            if equilibrium and partner is not None:
                item_colors.append(item_colors[partner])
            else:
                item_colors.append(colors[color_index % len(colors)])
                color_index += 1
        x = np.ravel(extracted.axis_values[0])
        for item in range(num_items):
            if is_equilibrium[item]:
                axes.plot(x, data[:, item], '--', color=item_colors[item], linewidth=1.5, label=legend_labels[item])
            else:
                axes.plot(x, data[:, item], 'o-', color=item_colors[item], linewidth=1.5, markersize=3, label=legend_labels[item])
        axes.set_xlabel(_axis_label(extracted, 0))
        axes.set_ylabel(data_label)
        axes.set_xscale('log' if log_x else 'linear')
        axes.set_yscale('log' if log_data else 'linear')
        _readable_limits(axes, data, log_data)
        axes.grid(True)
    else:
        axes = figure.add_subplot(111, projection='3d')
        x_values = np.ravel(extracted.axis_values[0]).astype(float)
        y_values = np.ravel(extracted.axis_values[1]).astype(float)
        data = np.asarray(extracted.data, dtype=float).reshape(x_values.size, y_values.size, -1)
        # 3D axes have no log scale: log10 of the values, said in the labels
        x_label = _axis_label(extracted, 0)
        y_label = _axis_label(extracted, 1)
        z_label = data_label
        if log_x:
            x_values = np.log10(np.where(x_values > 0, x_values, np.nan))
            x_label = f'log10 {x_label}'
        if log_y:
            y_values = np.log10(np.where(y_values > 0, y_values, np.nan))
            y_label = f'log10 {y_label}'
        if log_data:
            with np.errstate(divide='ignore', invalid='ignore'):
                data = np.log10(np.where(data > 0, data, np.nan))
            z_label = f'log10 {z_label}'
        drawn = data
        x_grid, y_grid = np.meshgrid(x_values, y_values, indexing='ij')
        for item in range(num_items):
            if num_items == 1:
                surface = axes.plot_surface(x_grid, y_grid, data[:, :, item], cmap='viridis')
                figure.colorbar(surface, ax=axes, shrink=0.6)
            else:
                axes.plot_surface(x_grid, y_grid, data[:, :, item], color=colors[item], alpha=0.6, edgecolor=0.4 * colors[item])
        axes.set_xlabel(x_label)
        axes.set_ylabel(y_label)
        axes.set_zlabel(z_label)
        if log_data:
            # the surface holds log10 values; nothing to draw when none is finite
            drawn = np.where(np.isfinite(data), 1.0, np.nan)
    # on a log scale zero and negative values are not drawn: say so instead of empty axes
    if num_axes > 0 and log_data and not np.any(np.asarray(drawn)[np.isfinite(drawn)] > 0):
        axes.text(0.5, 0.5, 'All values are zero or negative: nothing to draw on a log scale (untick log).',
                  ha='center', va='center', transform=axes.transAxes)
    if _flag(scales, 'reverse_x', False) and num_axes > 0:
        axes.invert_xaxis()
    if num_axes == 1 and (num_items > 1 or noted or separate) and not is_histogram:
        axes.legend(loc='best', fontsize='small')
    held = _held_text(extracted)
    axes.set_title(extracted.label + (f'\n{held}' if held else ''), fontsize='medium')
    return axes
