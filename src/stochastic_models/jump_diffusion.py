"""Simulation and pricing helpers for the Merton jump-diffusion model.

The notebook imports these functions so the reusable model logic is kept out of
presentation cells and can also be shared with scripts or future notebooks.
"""

import math

import numpy as np


def simulate_merton(
    spot,
    rate,
    diffusion_vol,
    maturity,
    jump_intensity,
    jump_mean,
    jump_vol,
    n_paths,
    n_steps,
    rng,
    barrier=None,
    record_events=False,
):
    """Simulate Merton paths and optional continuous-barrier survival weights.

    The regular grid stores stock prices at observation dates. Within each grid
    interval, this function samples the Poisson jump count, jump times, and jump
    sizes explicitly. Brownian motion is simulated between those jump times.

    If ``barrier`` is provided, the returned survival weight integrates over
    unobserved diffusion crossings with a Brownian bridge. A jump that lands at
    or above the barrier immediately sets that path's weight to zero.

    Returns
    -------
    log_prices : ndarray, shape (n_paths, n_steps + 1)
        Simulated log stock prices at the regular grid dates.
    survival_weights : ndarray, shape (n_paths,)
        Conditional probability that each path stayed below the barrier.
        Contains ones when no barrier is provided.
    jump_counts : ndarray, shape (n_paths,)
        Number of Poisson jumps on each path over the whole maturity.
    jump_events : list of dict, optional
        Returned only when ``record_events=True``. Each record includes the path
        index, exact jump time, pre-jump price, post-jump price, and log jump size.
        This event log is useful for explaining and plotting individual jumps.
    """
    # Reject inputs that would make the stock process or time grid invalid.
    if spot <= 0 or maturity <= 0:
        raise ValueError("spot and maturity must be positive")
    if diffusion_vol < 0 or jump_intensity < 0 or jump_vol < 0:
        raise ValueError("volatilities and jump intensity must be nonnegative")
    if n_paths < 1 or n_steps < 1:
        raise ValueError("n_paths and n_steps must be positive integers")
    if barrier is not None and barrier <= 0:
        raise ValueError("barrier must be positive")

    # Convert jump parameters to the risk-neutral drift correction.
    # kappa is the expected proportional price change from one jump.
    dt = maturity / n_steps
    kappa = math.exp(jump_mean + 0.5 * jump_vol**2) - 1.0
    log_drift = rate - jump_intensity * kappa - 0.5 * diffusion_vol**2
    log_barrier = math.log(barrier) if barrier is not None else None

    # Allocate result arrays once; each row will hold one simulated path.
    log_prices = np.empty((n_paths, n_steps + 1), dtype=float)
    survival_weights = np.ones(n_paths, dtype=float)
    total_jump_counts = np.zeros(n_paths, dtype=np.int32)
    # Only collect individual event details when a visual or diagnostic requests them.
    jump_events = [] if record_events else None
    log_prices[:, 0] = math.log(spot)

    # Process paths in batches to limit the size of temporary random arrays.
    batch_size = 2_000
    for batch_start in range(0, n_paths, batch_size):
        batch_stop = min(batch_start + batch_size, n_paths)
        batch_size_now = batch_stop - batch_start

        # Start every path in this batch at the initial log stock price.
        current_log_price = np.full(batch_size_now, math.log(spot))
        batch_survival = np.ones(batch_size_now)
        batch_jump_counts = np.zeros(batch_size_now, dtype=np.int32)
        batch_log_prices = np.empty((batch_size_now, n_steps + 1))
        batch_log_prices[:, 0] = current_log_price

        # Advance the paths one regular observation interval at a time.
        for step in range(n_steps):
            # Independent Poisson counts determine how many jumps occur per path.
            jump_counts = rng.poisson(jump_intensity * dt, size=batch_size_now)
            batch_jump_counts += jump_counts
            largest_count = int(jump_counts.max(initial=0))

            # Draw sorted jump times and normal log-jump sizes when jumps occur.
            if largest_count > 0:
                jump_times = np.sort(rng.random((batch_size_now, largest_count)), axis=1)
                jump_sizes = jump_mean + jump_vol * rng.standard_normal(
                    (batch_size_now, largest_count)
                )
            else:
                jump_times = None
                jump_sizes = None

            # Track the most recent event time separately for each path.
            previous_event_time = np.zeros(batch_size_now)

            # Apply jumps in chronological order; paths with fewer jumps are skipped.
            for jump_number in range(largest_count):
                has_this_jump = jump_counts > jump_number
                if not np.any(has_this_jump):
                    continue

                # Simulate the diffusion segment from the previous event to this jump.
                next_event_time = jump_times[has_this_jump, jump_number]
                segment_duration = (
                    next_event_time - previous_event_time[has_this_jump]
                ) * dt
                log_before_segment = current_log_price[has_this_jump].copy()
                log_before_jump = (
                    log_before_segment
                    + log_drift * segment_duration
                    + diffusion_vol
                    * np.sqrt(segment_duration)
                    * rng.standard_normal(has_this_jump.sum())
                )

                # Brownian-bridge weighting accounts for barrier crossings hidden
                # between the two simulated diffusion endpoints.
                if barrier is not None:
                    both_endpoints_below = (
                        (log_before_segment < log_barrier)
                        & (log_before_jump < log_barrier)
                    )
                    bridge_survival = np.zeros(has_this_jump.sum())
                    if diffusion_vol > 0:
                        bridge_survival[both_endpoints_below] = 1.0 - np.exp(
                            -2.0
                            * (log_barrier - log_before_segment[both_endpoints_below])
                            * (log_barrier - log_before_jump[both_endpoints_below])
                            / (
                                diffusion_vol**2
                                * segment_duration[both_endpoints_below]
                            )
                        )
                    else:
                        # With no diffusion, a segment stays below if both ends do.
                        bridge_survival[both_endpoints_below] = 1.0
                    batch_survival[has_this_jump] *= bridge_survival

                # Apply the jump multiplicatively in price, additively in log price.
                jump_log_returns = jump_sizes[has_this_jump, jump_number]
                log_after_jump = log_before_jump + jump_log_returns

                # Save exact event details only for the interactive path illustration.
                if record_events:
                    global_path_indices = batch_start + np.flatnonzero(has_this_jump)
                    for path_index, event_fraction, pre_log, post_log, jump_log_return in zip(
                        global_path_indices,
                        next_event_time,
                        log_before_jump,
                        log_after_jump,
                        jump_log_returns,
                    ):
                        jump_events.append({
                            "path_index": int(path_index),
                            "time": float(step * dt + event_fraction * dt),
                            "pre_jump_price": float(math.exp(pre_log)),
                            "post_jump_price": float(math.exp(post_log)),
                            "jump_log_return": float(jump_log_return),
                        })

                # Continue the path from its post-jump log price.
                current_log_price[has_this_jump] = log_after_jump

                # Check the stock immediately after this jump for barrier knockout.
                if barrier is not None:
                    batch_survival[has_this_jump] *= (
                        current_log_price[has_this_jump] < log_barrier
                    )

                # Save the event time so the next diffusion segment starts correctly.
                previous_event_time[has_this_jump] = next_event_time

            # Simulate the final diffusion segment from the last jump to interval end.
            remaining_duration = (1.0 - previous_event_time) * dt
            log_at_segment_start = current_log_price.copy()
            current_log_price += (
                log_drift * remaining_duration
                + diffusion_vol
                * np.sqrt(remaining_duration)
                * rng.standard_normal(batch_size_now)
            )

            # Apply the same Brownian-bridge crossing correction to this last segment.
            if barrier is not None:
                both_endpoints_below = (
                    (log_at_segment_start < log_barrier)
                    & (current_log_price < log_barrier)
                )
                bridge_survival = np.zeros(batch_size_now)
                if diffusion_vol > 0:
                    bridge_survival[both_endpoints_below] = 1.0 - np.exp(
                        -2.0
                        * (log_barrier - log_at_segment_start[both_endpoints_below])
                        * (log_barrier - current_log_price[both_endpoints_below])
                        / (
                            diffusion_vol**2
                            * remaining_duration[both_endpoints_below]
                        )
                    )
                else:
                    bridge_survival[both_endpoints_below] = 1.0
                batch_survival *= bridge_survival

            # Store the endpoint for this regular observation interval.
            batch_log_prices[:, step + 1] = current_log_price

        # Copy this completed batch into the full simulation result arrays.
        log_prices[batch_start:batch_stop] = batch_log_prices
        survival_weights[batch_start:batch_stop] = batch_survival
        total_jump_counts[batch_start:batch_stop] = batch_jump_counts

    # Keep the established three-array return for every existing caller by default.
    if record_events:
        return log_prices, survival_weights, total_jump_counts, jump_events
    return log_prices, survival_weights, total_jump_counts


def mc_summary(discounted_values):
    """Return Monte Carlo mean, standard error, and normal 95% interval."""
    # Convert the supplied path contributions to a NumPy array for calculations.
    values = np.asarray(discounted_values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Provide at least two discounted path values")

    # The price is the sample mean; standard error measures its sampling noise.
    price = float(values.mean())
    standard_error = float(values.std(ddof=1) / math.sqrt(values.size))
    half_width = 1.96 * standard_error

    # Return named values so tables and plots can use them consistently.
    return {
        "price": price,
        "se": standard_error,
        "ci_low": price - half_width,
        "ci_high": price + half_width,
    }


def merton_call_series(
    spot,
    strike,
    rate,
    diffusion_vol,
    maturity,
    jump_intensity,
    jump_mean,
    jump_vol,
    terms=80,
):
    """Price a Merton-model European call by its Poisson-mixture series.

    Conditional on observing ``n`` jumps, the terminal log price is normal.
    The unconditional call value is the Poisson-weighted sum of those
    conditional lognormal call values.
    """
    # Compute the risk-neutral jump correction and expected count over maturity.
    kappa = math.exp(jump_mean + 0.5 * jump_vol**2) - 1.0
    mean_jump_count = jump_intensity * maturity

    # The probability of zero jumps is the first Poisson mixture weight.
    total_price = 0.0
    poisson_probability = math.exp(-mean_jump_count)

    # Add conditional option values for zero, one, two, ... jumps.
    for jump_count in range(terms):
        # Total conditional log-price variance combines diffusion and jump variance.
        total_variance = (
            diffusion_vol**2 * maturity + jump_count * jump_vol**2
        )
        conditional_log_mean = (
            math.log(spot)
            + (rate - jump_intensity * kappa - 0.5 * diffusion_vol**2) * maturity
            + jump_count * jump_mean
        )

        # If variance is zero, the conditional terminal stock price is deterministic.
        if total_variance == 0:
            conditional_call = (
                max(math.exp(conditional_log_mean) - strike, 0.0)
                * math.exp(-rate * maturity)
            )
        else:
            # Evaluate the discounted lognormal call using normal CDF values.
            total_volatility = math.sqrt(total_variance)
            d2 = (conditional_log_mean - math.log(strike)) / total_volatility
            d1 = d2 + total_volatility

            # math.erfc gives a stable standard normal cumulative distribution.
            normal_cdf = lambda value: 0.5 * math.erfc(-value / math.sqrt(2.0))
            conditional_call = math.exp(-rate * maturity) * (
                math.exp(conditional_log_mean + 0.5 * total_variance)
                * normal_cdf(d1)
                - strike * normal_cdf(d2)
            )

        # Weight this conditional value by the probability of this jump count.
        total_price += poisson_probability * conditional_call

        # Obtain the next Poisson probability recursively to avoid factorials.
        if mean_jump_count > 0:
            poisson_probability *= mean_jump_count / (jump_count + 1)
        else:
            poisson_probability = 0.0

    return total_price
