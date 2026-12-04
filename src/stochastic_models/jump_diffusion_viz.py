"""Interactive plots for explaining jump-diffusion barrier monitoring."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import ipywidgets as widgets
from IPython.display import HTML, clear_output, display

from .jump_diffusion import mc_summary, simulate_merton


def make_monitoring_explorer(
    *,
    spot: float,
    strike: float,
    rate: float,
    diffusion_vol: float,
    maturity: float,
    jump_vol: float,
    seed: int,
    n_paths: int = 2_000,
    n_steps: int = 252,
    initial_jump_intensity: int = 5,
    initial_jump_mean: float = -0.10,
    initial_barrier_ratio: float = 1.30,
    initial_monitoring_intervals: int = 12,
    figure_path: str | Path | None = None,
) -> widgets.VBox:
    """Build a fast slider demo of jump paths and barrier monitoring.

    The controls update a small, clearly labeled Monte Carlo sample. The full
    accuracy experiments should use the larger path counts in the notebook.
    A time scrubber reveals one simulated sample path and its exact jump events.
    """
    # Give each monitoring frequency a familiar label and number of intervals.
    frequency_options = [
        ("Annual", 1),
        ("Quarterly", 4),
        ("Monthly", 12),
        ("Weekly", 52),
        ("Daily", 252),
    ]

    # Set up the four experiment controls with the ranges used in the notebook.
    jump_intensity_slider = widgets.IntSlider(
        value=initial_jump_intensity, min=0, max=15, step=1,
        description="Jumps / year", continuous_update=False,
        style={"description_width": "initial"},
    )
    jump_mean_slider = widgets.FloatSlider(
        value=initial_jump_mean, min=-0.20, max=0.20, step=0.05,
        description="Mean log jump", readout_format=".2f", continuous_update=False,
        style={"description_width": "initial"},
    )
    barrier_ratio_slider = widgets.FloatSlider(
        value=initial_barrier_ratio, min=1.0, max=4.0, step=0.05,
        description="Barrier H / S0", readout_format=".2f", continuous_update=False,
        style={"description_width": "initial"},
    )
    frequency_slider = widgets.SelectionSlider(
        options=frequency_options, value=initial_monitoring_intervals,
        description="Checks / year", continuous_update=False,
        style={"description_width": "initial"},
    )

    # Start with the whole path visible; moving the slider reveals it over time.
    time_slider = widgets.IntSlider(
        value=n_steps, min=0, max=n_steps, step=1,
        description="Reveal day", continuous_update=False,
        style={"description_width": "initial"},
        layout=widgets.Layout(width="95%"),
    )

    # Reuse simulated paths if only monitoring frequency or reveal time changes.
    cached_parameters = None
    cached_simulation = None
    output = widgets.Output(layout=widgets.Layout(width="100%"))
    figure_saved = False

    def redraw(_change=None):
        """Refresh the revealed path and price summary when a control moves."""
        nonlocal cached_parameters, cached_simulation, figure_saved

        # Read the current parameter selections from the sliders.
        jump_intensity = int(jump_intensity_slider.value)
        jump_mean = float(jump_mean_slider.value)
        barrier_ratio = float(barrier_ratio_slider.value)
        monitoring_intervals = int(frequency_slider.value)
        barrier = spot * barrier_ratio
        selected_time_step = int(time_slider.value)
        reveal_time = maturity * selected_time_step / n_steps
        parameter_key = (jump_intensity, jump_mean, barrier_ratio)

        # Rerun the small Monte Carlo sample only after a process/barrier change.
        if parameter_key != cached_parameters:
            rng = np.random.default_rng(seed)
            cached_simulation = simulate_merton(
                spot=spot,
                rate=rate,
                diffusion_vol=diffusion_vol,
                maturity=maturity,
                jump_intensity=jump_intensity,
                jump_mean=jump_mean,
                jump_vol=jump_vol,
                n_paths=n_paths,
                n_steps=n_steps,
                rng=rng,
                barrier=barrier,
                record_events=True,
            )
            cached_parameters = parameter_key

        # Unpack simulated log prices, bridge weights, jump counts, and event details.
        log_prices, survival_weights, jump_counts, event_records = cached_simulation
        prices = np.exp(log_prices)
        discount = math.exp(-rate * maturity)
        terminal_payoffs = discount * np.maximum(prices[:, -1] - strike, 0.0)

        # Continuous monitoring uses Brownian-bridge weights and immediate jump checks.
        continuous_estimate = mc_summary(terminal_payoffs * survival_weights)

        # Discrete monitoring checks only the selected schedule's observation dates.
        observation_indices = np.linspace(
            0, n_steps, monitoring_intervals + 1, dtype=int
        )
        discrete_survives = np.max(prices[:, observation_indices], axis=1) < barrier
        discrete_estimate = mc_summary(terminal_payoffs * discrete_survives)

        # Prefer a sample path where a jump crosses the barrier but discrete checks miss it.
        paths_crossing_by_jump = {
            event["path_index"]
            for event in event_records
            if event["pre_jump_price"] < barrier <= event["post_jump_price"]
        }
        missed_crossings = sorted(
            path_index for path_index in paths_crossing_by_jump
            if discrete_survives[path_index]
        )
        if missed_crossings:
            selected_path = missed_crossings[0]
            path_story = (
                "This path jumps above the barrier between checks. Continuous monitoring "
                "knocks it out; this discrete schedule survives."
            )
        elif paths_crossing_by_jump:
            selected_path = min(paths_crossing_by_jump)
            path_story = (
                "A jump crosses the barrier on this path. The selected discrete "
                "schedule also observes a knockout."
            )
        else:
            # Fall back to a path with at least one jump, or path zero if none occurred.
            paths_with_jumps = np.flatnonzero(jump_counts > 0)
            selected_path = int(paths_with_jumps[0]) if paths_with_jumps.size else 0
            path_story = (
                "No sampled jump crossed the barrier at these settings. "
                "The price comparison still uses the full illustrative sample."
            )

        # Sort the selected path's event records so they can be drawn in time order.
        path_events = sorted(
            (event for event in event_records if event["path_index"] == selected_path),
            key=lambda event: event["time"],
        )

        # Interleave regular grid endpoints with the exact pre/post values at each jump.
        # Two prices at the same time make an instantaneous jump visible as a vertical line.
        path_times = [0.0]
        path_values = [spot]
        event_cursor = 0
        for step in range(n_steps):
            interval_end = maturity * (step + 1) / n_steps
            while (
                event_cursor < len(path_events)
                and path_events[event_cursor]["time"] < interval_end
            ):
                event = path_events[event_cursor]
                path_times.extend([event["time"], event["time"]])
                path_values.extend([
                    event["pre_jump_price"],
                    event["post_jump_price"],
                ])
                event_cursor += 1
            path_times.append(interval_end)
            path_values.append(prices[selected_path, step + 1])

        # Reveal only points up to the selected daily time step.
        path_times = np.asarray(path_times)
        path_values = np.asarray(path_values)
        visible_points = path_times <= reveal_time + 1e-12
        visible_events = [event for event in path_events if event["time"] <= reveal_time]
        visible_observations = observation_indices[
            observation_indices <= selected_time_step
        ]

        # Redraw the path and summary inside the notebook widget output.
        with output:
            clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(9, 4.8))

            # Use a clear barrier line as the main visual reference.
            ax.axhline(
                barrier, color="#d1495b", lw=2.2, ls="--", label="Knock-out barrier"
            )

            # Draw the path only as far as the time scrubber currently reveals it.
            ax.plot(
                path_times[visible_points], path_values[visible_points],
                color="#245b78", lw=2.2, label="Simulated stock path", zorder=3,
            )

            # Mark scheduled observation prices in orange.
            ax.scatter(
                visible_observations * maturity / n_steps,
                prices[selected_path, visible_observations],
                s=42, color="#f2a541", edgecolor="white", linewidth=0.7,
                label="Discrete check", zorder=5,
            )

            # Mark each post-jump price; a red marker means the jump reached the barrier.
            if visible_events:
                jump_times = [event["time"] for event in visible_events]
                jump_prices = [event["post_jump_price"] for event in visible_events]
                jump_colors = [
                    "#d1495b" if event["post_jump_price"] >= barrier else "#6a994e"
                    for event in visible_events
                ]
                ax.scatter(
                    jump_times, jump_prices, marker="^", s=72, c=jump_colors,
                    edgecolor="white", linewidth=0.7, label="Jump event", zorder=6,
                )

            # Keep stable axes while cropping out empty space below the stock path.
            path_max = float(np.max(path_values)) if path_values.size else spot
            path_min = float(np.min(path_values)) if path_values.size else spot
            ax.set_xlim(0, maturity)
            axis_top = max(barrier * 1.15, path_max * 1.08)
            ax.set_ylim(max(0.0, min(spot, path_min) * 0.85), axis_top)

            # Show the scrubber's current point in time with a thin vertical guide.
            ax.axvline(reveal_time, color="#777777", lw=1.0, ls=":", label="Current time", zorder=1)

            # Add a short arrow to the first revealed jump that crosses the barrier.
            crossing_event = next(
                (event for event in visible_events
                 if event["pre_jump_price"] < barrier <= event["post_jump_price"]),
                None,
            )
            if crossing_event is not None:
                label_x = min(crossing_event["time"] + 0.06 * maturity, 0.78 * maturity)
                ax.annotate(
                    "jump crosses H",
                    xy=(crossing_event["time"], crossing_event["post_jump_price"]),
                    xytext=(label_x, min(crossing_event["post_jump_price"] * 1.08, axis_top * 0.94)),
                    arrowprops={"arrowstyle": "->", "color": "#d1495b", "lw": 1.3},
                    color="#a52f40",
                    fontsize=9,
                )
            ax.set(
                xlabel="Time (years)",
                ylabel="Stock price",
            )
            ax.set_title(
                f"One path, two monitoring rules | path {selected_path + 1:,} of {n_paths:,}",
                pad=12,
            )
            ax.grid(alpha=0.18)
            ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.97))

            # Save the baseline view once for use in the presentation slides.
            if figure_path and not figure_saved:
                fig.savefig(figure_path, dpi=180, bbox_inches="tight")
                figure_saved = True

            # Explain this path and show Monte Carlo price intervals for the full demo sample.
            continuous_path_weight = float(survival_weights[selected_path])
            discrete_path_alive = bool(discrete_survives[selected_path])
            summary_html = f"""
            <div style="font-family:sans-serif; line-height:1.5; margin:0.4em 0;">
              <strong>{path_story}</strong><br>
              <span>Displayed path: continuous survival weight = {continuous_path_weight:.3f};
              discrete status = {'survives' if discrete_path_alive else 'knocked out'}.</span><br>
              <span>Jump events are exact; blue segments connect daily and event points. The continuous estimate also includes Brownian-bridge crossings.</span><br>
              <span>Illustrative sample: N={n_paths:,} paths (not the full pricing run).</span><br>
              <span>Continuous price = ${continuous_estimate['price']:.2f}
              (95% CI ${continuous_estimate['ci_low']:.2f}–${continuous_estimate['ci_high']:.2f});
              {monitoring_intervals} checks/year = ${discrete_estimate['price']:.2f}
              (95% CI ${discrete_estimate['ci_low']:.2f}–${discrete_estimate['ci_high']:.2f}).</span>
            </div>
            """
            display(HTML(summary_html))
            display(fig)
            plt.close(fig)

    # Connect every control to the redraw function; cached data avoids resimulating for time/frequency.
    for control in (
        jump_intensity_slider,
        jump_mean_slider,
        barrier_ratio_slider,
        frequency_slider,
        time_slider,
    ):
        control.observe(redraw, names="value")

    # Place four parameter controls in two rows, followed by the time scrubber and graph.
    parameter_controls = widgets.GridBox(
        children=[
            jump_intensity_slider,
            jump_mean_slider,
            barrier_ratio_slider,
            frequency_slider,
        ],
        layout=widgets.Layout(
            grid_template_columns="repeat(2, minmax(280px, 1fr))",
            grid_gap="8px 18px",
            width="100%",
        ),
    )
    explorer = widgets.VBox(
        [parameter_controls, time_slider, output],
        layout=widgets.Layout(width="100%"),
    )

    # Render a useful baseline on Run All, then return the widget for user interaction.
    redraw()
    return explorer