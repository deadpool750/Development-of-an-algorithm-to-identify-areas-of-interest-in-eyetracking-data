import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    TIME_BIN_MS,
)


def plot_trial(
    clean_df,
    fixations_df,
    samples_error_df,
    fixation_error_df,
    trial_index,
    output_dir
) -> None:

    trial_samples = clean_df[
        clean_df["TRIAL_INDEX"] == trial_index
    ].copy()

    trial_fixations = fixations_df[
        fixations_df["TRIAL_INDEX"] == trial_index
    ].copy()

    trial_samples_error = samples_error_df[
        samples_error_df["TRIAL_INDEX"] == trial_index
    ].copy()

    trial_fixation_error = fixation_error_df[
        fixation_error_df["TRIAL_INDEX"] == trial_index
    ].copy()

    if trial_samples.empty:
        print(f"No samples found for trial {trial_index}.")
        return

    trial_samples = (
        trial_samples
        .sort_values("TIMESTAMP")
        .reset_index(drop=True)
    )

    trial_samples["RELATIVE_TIME_MS"] = (
        trial_samples["TIMESTAMP"]
        - trial_samples["TIMESTAMP"].min()
    )

    trial_samples["TIME_BIN"] = (
        trial_samples["RELATIVE_TIME_MS"]
        // TIME_BIN_MS
    ) * TIME_BIN_MS

    time_bins = sorted(
        trial_samples["TIME_BIN"].unique()
    )

    first_bin = time_bins[0]

    first_frame_samples = trial_samples[
        trial_samples["TIME_BIN"] <= first_bin
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.70, 0.30],
        specs=[
            [
                {"type": "scatter"},
                {"type": "table"}
            ]
        ],
        subplot_titles=(
            f"Interactive gaze movement preview "
            f"for trial {trial_index}",
            "Fixation error statistics"
        )
    )

    # Full trial background
    fig.add_trace(
        go.Scatter(
            x=trial_samples["GAZE_X"],
            y=trial_samples["GAZE_Y"],
            mode="markers",
            name="All gaze samples",
            marker=dict(
                size=4,
                opacity=0.20
            ),
            visible=False,
            hovertemplate=(
                "Gaze sample<br>"
                "X: %{x:.2f}<br>"
                "Y: %{y:.2f}"
                "<extra></extra>"
            )
        ),
        row=1,
        col=1
    )

    # Animated gaze path
    fig.add_trace(
        go.Scatter(
            x=first_frame_samples["GAZE_X"],
            y=first_frame_samples["GAZE_Y"],
            mode="markers+lines",
            name="Gaze path over time",
            marker=dict(
                size=6,
                opacity=0.75
            ),
            line=dict(width=1),
            text=first_frame_samples["RELATIVE_TIME_MS"],
            hovertemplate=(
                "Current gaze path<br>"
                "X: %{x:.2f}<br>"
                "Y: %{y:.2f}<br>"
                "Time: %{text} ms"
                "<extra></extra>"
            )
        ),
        row=1,
        col=1
    )

    # Current gaze point
    fig.add_trace(
        go.Scatter(
            x=[first_frame_samples["GAZE_X"].iloc[-1]],
            y=[first_frame_samples["GAZE_Y"].iloc[-1]],
            mode="markers",
            name="Current gaze point",
            marker=dict(
                size=14,
                symbol="circle-open",
                line=dict(width=3)
            ),
            text=[
                first_frame_samples[
                    "RELATIVE_TIME_MS"
                ].iloc[-1]
            ],
            hovertemplate=(
                "Current gaze point<br>"
                "X: %{x:.2f}<br>"
                "Y: %{y:.2f}<br>"
                "Time: %{text} ms"
                "<extra></extra>"
            )
        ),
        row=1,
        col=1
    )

    # Detected fixations
    if not trial_fixations.empty:
        fig.add_trace(
            go.Scatter(
                x=trial_fixations["FIXATION_X"],
                y=trial_fixations["FIXATION_Y"],
                mode="markers",
                name="Detected fixations",
                marker=dict(
                    size=13,
                    symbol="x"
                ),
                text=trial_fixations["DURATION_MS"],
                hovertemplate=(
                    "Fixation<br>"
                    "X: %{x:.2f}<br>"
                    "Y: %{y:.2f}<br>"
                    "Duration: %{text} ms"
                    "<extra></extra>"
                )
            ),
            row=1,
            col=1
        )

    stats_rows = [
        ["Trial", f"{trial_index}"],
        ["", ""],

        ["Sample-level distance", ""],
        [
            "Count",
            f"{trial_samples_error['DISTANCE_TO_FIXATION_PX'].count():.0f}"
        ],
        [
            "Mean",
            f"{trial_samples_error['DISTANCE_TO_FIXATION_PX'].mean():.3f} px"
        ],
        [
            "Std",
            f"{trial_samples_error['DISTANCE_TO_FIXATION_PX'].std():.3f} px"
        ],
        [
            "Min",
            f"{trial_samples_error['DISTANCE_TO_FIXATION_PX'].min():.3f} px"
        ],
        [
            "25%",
            f"{trial_samples_error['DISTANCE_TO_FIXATION_PX'].quantile(0.25):.3f} px"
        ],
        [
            "50%",
            f"{trial_samples_error['DISTANCE_TO_FIXATION_PX'].quantile(0.50):.3f} px"
        ],
        [
            "75%",
            f"{trial_samples_error['DISTANCE_TO_FIXATION_PX'].quantile(0.75):.3f} px"
        ],
        [
            "Max",
            f"{trial_samples_error['DISTANCE_TO_FIXATION_PX'].max():.3f} px"
        ],

        ["", ""],

        ["Sample-level percentage error", ""],
        [
            "Mean",
            f"{trial_samples_error['PERCENTAGE_ERROR'].mean():.3f}%"
        ],
        [
            "Max",
            f"{trial_samples_error['PERCENTAGE_ERROR'].max():.3f}%"
        ],

        ["", ""],

        ["Fixation-level mean distance", ""],
        [
            "Count",
            f"{trial_fixation_error['MEAN_DISTANCE_PX'].count():.0f}"
        ],
        [
            "Mean",
            f"{trial_fixation_error['MEAN_DISTANCE_PX'].mean():.3f} px"
        ],
        [
            "Std",
            f"{trial_fixation_error['MEAN_DISTANCE_PX'].std():.3f} px"
        ],
        [
            "Min",
            f"{trial_fixation_error['MEAN_DISTANCE_PX'].min():.3f} px"
        ],
        [
            "25%",
            f"{trial_fixation_error['MEAN_DISTANCE_PX'].quantile(0.25):.3f} px"
        ],
        [
            "50%",
            f"{trial_fixation_error['MEAN_DISTANCE_PX'].quantile(0.50):.3f} px"
        ],
        [
            "75%",
            f"{trial_fixation_error['MEAN_DISTANCE_PX'].quantile(0.75):.3f} px"
        ],
        [
            "Max",
            f"{trial_fixation_error['MEAN_DISTANCE_PX'].max():.3f} px"
        ],

        ["", ""],

        ["Fixation-level percentage error", ""],
        [
            "Mean",
            f"{trial_fixation_error['MEAN_PERCENTAGE_ERROR'].mean():.3f}%"
        ],
        [
            "Max",
            f"{trial_fixation_error['MEAN_PERCENTAGE_ERROR'].max():.3f}%"
        ],
    ]

    fig.add_trace(
        go.Table(
            header=dict(
                values=["Metric", "Value"],
                align="left"
            ),
            cells=dict(
                values=[
                    [row[0] for row in stats_rows],
                    [row[1] for row in stats_rows]
                ],
                align="left",
                height=24
            )
        ),
        row=1,
        col=2
    )

    frames = []

    for time_bin in time_bins:

        frame_samples = trial_samples[
            trial_samples["TIME_BIN"] <= time_bin
        ]

        current_sample = frame_samples.iloc[-1]

        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=frame_samples["GAZE_X"],
                        y=frame_samples["GAZE_Y"],
                        mode="markers+lines",
                        marker=dict(
                            size=6,
                            opacity=0.75
                        ),
                        line=dict(width=1),
                        text=frame_samples["RELATIVE_TIME_MS"],
                        hovertemplate=(
                            "Current gaze path<br>"
                            "X: %{x:.2f}<br>"
                            "Y: %{y:.2f}<br>"
                            "Time: %{text} ms"
                            "<extra></extra>"
                        )
                    ),
                    go.Scatter(
                        x=[current_sample["GAZE_X"]],
                        y=[current_sample["GAZE_Y"]],
                        mode="markers",
                        marker=dict(
                            size=14,
                            symbol="circle-open",
                            line=dict(width=3)
                        ),
                        text=[
                            current_sample["RELATIVE_TIME_MS"]
                        ],
                        hovertemplate=(
                            "Current gaze point<br>"
                            "X: %{x:.2f}<br>"
                            "Y: %{y:.2f}<br>"
                            "Time: %{text} ms"
                            "<extra></extra>"
                        )
                    )
                ],
                traces=[1, 2],
                name=str(int(time_bin))
            )
        )

    fig.frames = frames

    slider_steps = []

    for time_bin in time_bins:

        slider_steps.append(
            dict(
                method="animate",
                label=f"{int(time_bin)} ms",
                args=[
                    [str(int(time_bin))],
                    dict(
                        mode="immediate",
                        frame=dict(
                            duration=0,
                            redraw=True
                        ),
                        transition=dict(duration=0)
                    )
                ]
            )
        )

    sliders = [
        dict(
            active=0,
            currentvalue=dict(
                prefix="Time: ",
                suffix=" ms",
                font=dict(size=14)
            ),
            pad=dict(t=60),
            steps=slider_steps
        )
    ]

    fig.update_layout(
        width=1600,
        height=850,
        template="plotly_white",
        hovermode="closest",
        dragmode="zoom",
        sliders=sliders,
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.03,
                y=1.12,
                showactive=False,
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(
                                    duration=60,
                                    redraw=True
                                ),
                                transition=dict(duration=0),
                                fromcurrent=True,
                                mode="immediate"
                            )
                        ]
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(
                                    duration=0,
                                    redraw=False
                                ),
                                mode="immediate"
                            )
                        ]
                    )
                ]
            ),
            dict(
                type="buttons",
                direction="left",
                x=0.18,
                y=1.12,
                showactive=True,
                buttons=[
                    dict(
                        label="Show full trial",
                        method="restyle",
                        args=[
                            {"visible": [True]},
                            [0]
                        ]
                    ),
                    dict(
                        label="Hide full trial",
                        method="restyle",
                        args=[
                            {"visible": [False]},
                            [0]
                        ]
                    )
                ]
            )
        ]
    )

    fig.update_xaxes(
        title_text="X coordinate [px]",
        range=[0, SCREEN_WIDTH],
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="Y coordinate [px]",
        range=[SCREEN_HEIGHT, 0],
        scaleanchor="x",
        scaleratio=1,
        row=1,
        col=1
    )

    output_path = (
        output_dir
        / f"trial_{trial_index}_animated_gaze_with_stats.html"
    )

    fig.write_html(output_path)

    print(
        f"Animated interactive plot with statistics "
        f"saved to: {output_path}"
    )