#!/usr/bin/env python3
#
# FFProbe Bitrate Graph
#
# SPDX-License-Identifier: BSD-2-Clause
#
# Copyright 2013-2026 Eric Work
# Copyright 2019-2021 Steve Schmidt
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#

__version__ = "1.2.0.1"

import argparse
import csv
import datetime
import math
import multiprocessing
import os
import platform
import shutil
import statistics
import subprocess
import sys
from collections import OrderedDict
from enum import Enum
from importlib import util
from typing import Callable, Union, IO, Iterable, Optional, Dict, Tuple, Generator
from typing import List  # noqa: F401
from frame import Frame


class Color(Enum):
    I = "red"  # noqa: E741
    P = "green"
    B = "blue"
    AUDIO = "C2"
    FRAME = "C0"


class ConsoleColors:
    WARNING = "\033[93m"  # yellow
    ERROR = "\033[91m"  # red
    END_COLOR = "\033[0m"  # restore default color


def exit_with_error(error_message: str) -> None:
    sys.exit(ConsoleColors.ERROR + "Error: " + error_message + ConsoleColors.END_COLOR)


def print_warning(warning_message: str) -> None:
    print(
        ConsoleColors.WARNING + "Warning: " + warning_message + ConsoleColors.END_COLOR
    )


def is_wsl() -> bool:
    platform_info = platform.uname()
    return (
        platform_info.system == "Linux" and "microsoft" in platform_info.release.lower()
    )


# prefer C-based ElementTree
try:
    import xml.etree.cElementTree as eTree
except ImportError:
    import xml.etree.ElementTree as eTree  # type: ignore

# check for matplot lib
try:
    import matplotlib  # type: ignore
    import matplotlib.pyplot as matplot  # type: ignore
except ImportError:
    # satisfy undefined variable warnings
    matplotlib = None
    matplot = None
    exit_with_error("Missing package 'python3-matplotlib'")


# bring your own ffprobe, if you want
ffprobe = os.environ.get("FFPROBE_PATH", "ffprobe")

# check for ffprobe in path
if not shutil.which(ffprobe):
    exit_with_error("Missing ffprobe from package 'ffmpeg'")


def parse_arguments() -> argparse.Namespace:
    """Parses all arguments and returns them as an object."""
    if sys.version_info >= (3, 6):
        supported_filetypes = (
            matplotlib.figure.Figure().canvas.get_supported_filetypes().keys()
        )
    else:
        fig = matplot.figure()
        supported_filetypes = fig.canvas.get_supported_filetypes().keys()
        matplot.close(fig)

    # get list of supported matplotlib formats
    format_list = list(supported_filetypes)

    format_list.append("xml_raw")
    format_list.append("csv_raw")

    # parse command line arguments
    parser = argparse.ArgumentParser(description="Graph bitrate for audio/video stream")
    parser.add_argument("input", help="input file/stream", metavar="INPUT")
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s {version}".format(version=__version__),
    )
    parser.add_argument(
        "-s",
        "--stream",
        help="Stream type (default: video)",
        choices=["audio", "video"],
        default="video",
    )
    parser.add_argument("-o", "--output", help="Output file")
    parser.add_argument(
        "-f", "--format", help="Output file format", choices=format_list
    )
    parser.add_argument("--no-progress", help="Hides progress", action="store_true")
    parser.add_argument(
        "--min",
        help="Set plot minimum (kbit/s). For the histogram, filters out "
        "seconds with a stream bitrate below this value.",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max",
        help="Set plot maximum (kbit/s). For the histogram, filters out "
        "seconds with a stream bitrate above this value.",
        type=int,
    )
    parser.add_argument(
        "--solid", help="Do not use transparency below the curve", action="store_true"
    )
    parser.add_argument(
        "-t",
        "--show-frame-types",
        help="Show bitrate of different frame types",
        action="store_true",
    )
    parser.add_argument(
        "-H",
        "--histogram",
        help="Plot a histogram of the stream bitrate instead of the "
        "bitrate over time. The x-axis shows the stream bitrate in kbit/s "
        "and the y-axis shows the percentage of seconds that fall into "
        "each histogram bucket.",
        action="store_true",
    )
    parser.add_argument(
        "--hist-width",
        help="Histogram bucket width in kbit/s. Two seconds are considered "
        "to be in the same histogram bucket if floor(stream bitrate / "
        "bucket) is equal for both. (default: 10)",
        type=float,
        default=10,
    )
    parser.add_argument(
        "-d",
        "--downscale",
        help="Enable downscaling of values, so that the visible "
        "level of detail in the graph is reduced and rendered faster. "
        "This is useful if the video is very long and an overview "
        "of the bitrate fluctuation is sufficient.",
        action="store_true",
    )
    parser.add_argument(
        "--max-display-values",
        help="If downscaling is enabled, set the maximum number of values "
        "shown on the x axis. Will downscale if video length is longer "
        "than the given value. Will not downscale if set to -1. "
        "Not compatible with option --show-frame-types (default: 700)",
        type=int,
        default=700,
    )
    arguments = parser.parse_args()

    # check if format given without output file
    if arguments.format and not arguments.output:
        exit_with_error("Output format requires output file")

    # check given y-axis limits
    if arguments.min and arguments.max and (arguments.min >= arguments.max):
        exit_with_error("Maximum should be greater than minimum")

    # check if downscale is missing when max-display-values is given
    if (
        arguments.max_display_values != parser.get_default("max_display_values")
        and not arguments.downscale
    ):
        print_warning("Using --max-display-values without --downscale has no effect")

    # check if downscale and show-frame-types are both given
    if arguments.downscale and arguments.show_frame_types:
        exit_with_error(
            "Options --downscale and --show-frame-types cannot "
            "both be given at the same time"
        )

    # check if histogram and show-frame-types are both given
    if arguments.histogram and arguments.show_frame_types:
        exit_with_error(
            "Options --histogram and --show-frame-types cannot "
            "both be given at the same time"
        )

    # check if histogram bucket width is valid
    if arguments.hist_width <= 0:
        exit_with_error("Histogram bucket width must be greater than 0")

    arguments_dict = vars(arguments)

    # set ffprobe stream specifier
    if arguments.stream == "audio":
        arguments_dict["stream_spec"] = "a"
    elif arguments.stream == "video":
        arguments_dict["stream_spec"] = "V"
    else:
        raise RuntimeError("Invalid stream type")

    return arguments


def open_ffprobe_get_format(file_path: str) -> subprocess.Popen:
    """
    Opens an ffprobe process that reads the format data
    for file_path and returns the process.
    """
    return subprocess.Popen(
        [
            ffprobe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "format",
            "-print_format",
            "xml",
            file_path,
        ],
        stdout=subprocess.PIPE,
    )


def open_ffprobe_get_frames(file_path: str, stream_selector: str) -> subprocess.Popen:
    """
    Opens an ffprobe process that reads all frame data for
    file_path and returns the process.
    """
    return subprocess.Popen(
        [
            ffprobe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-select_streams",
            stream_selector,
            "-threads",
            str(multiprocessing.cpu_count()),
            "-print_format",
            "xml",
            "-show_entries",
            "frame=pict_type,pkt_pts_time,best_effort_timestamp_time,pkt_size",
            file_path,
        ],
        stdout=subprocess.PIPE,
    )


def save_raw_xml(
    file_path: str, target_path: str, stream_selector: str, no_progress: bool
) -> None:
    """
    Reads all raw frame data from file_path
    and saves it to target_path.
    """
    if not no_progress:
        last_percent = 0.0
        with open_ffprobe_get_format(file_path) as proc_format:
            assert proc_format.stdout is not None
            duration = parse_media_duration(proc_format.stdout)

    with open(target_path, "wb") as f:
        # open and clear file
        f.seek(0)
        f.truncate()

        with subprocess.Popen(
            [
                ffprobe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-select_streams",
                stream_selector,
                "-threads",
                str(multiprocessing.cpu_count()),
                "-print_format",
                "xml",
                "-show_entries",
                "format:frame=pict_type,pkt_pts_time,"
                "best_effort_timestamp_time,pkt_size",
                file_path,
            ],
            stdout=subprocess.PIPE,
        ) as p:
            assert p.stdout is not None
            # start process and iterate over output lines
            for line in p.stdout:
                f.write(line)

                # for progress
                # look for lines starting with frame tag
                # try parsing the time from them and print percent
                if (
                    not no_progress
                    and duration > 0
                    and line.lstrip().startswith(b"<frame ")
                ):
                    # fix frame tags that include side_data child tags
                    if not line.rstrip().endswith(b"/>"):
                        line = line.replace(b">", b"/>")
                    try:
                        frame_time = try_get_frame_time_from_node(
                            eTree.fromstring(line)
                        )
                    except eTree.ParseError:
                        frame_time = None

                    if frame_time is not None:
                        percent = round((frame_time / duration) * 100.0, 1)
                    else:
                        percent = 0.0

                    if percent > last_percent:
                        print_progress(percent)
                        last_percent = percent

            if not no_progress:
                print(flush=True)


def save_raw_csv(raw_frames: Iterable[Frame], target_path: str) -> None:
    """Saves raw_frames as a csv file."""
    fields = Frame.get_fields()

    with open(target_path, "w", newline="") as file:
        wr = csv.writer(file, quoting=csv.QUOTE_NONE, lineterminator=os.linesep)
        wr.writerow(fields)
        for frame in raw_frames:
            wr.writerow(getattr(frame, field) for field in fields)


def media_duration(source: str) -> float:
    if source.endswith(".xml"):
        return parse_media_duration(source)

    with open_ffprobe_get_format(source) as process:
        assert process.stdout is not None
        return parse_media_duration(process.stdout)


def parse_media_duration(source: Union[str, IO]) -> float:
    """Parses the source and returns the extracted total duration."""
    format_data = eTree.parse(source)
    format_elem = format_data.find(".//format")
    duration_str = format_elem.get("duration") if format_elem is not None else None
    return float(duration_str) if duration_str is not None else 0


def try_get_frame_time_from_node(node: eTree.Element) -> Optional[float]:
    for attribute_name in ["best_effort_timestamp_time", "pkt_pts_time"]:
        value = node.get(attribute_name)
        if value is not None:
            try:
                return float(value)
            except ValueError:
                continue
    return None


def create_progress(duration: int) -> Callable[[Optional[Frame]], None]:
    # set to negative, so 0% gets reported
    last_percent = -1.0
    offset = None

    def report_progress(frame: Optional[Frame]) -> None:
        nonlocal last_percent
        nonlocal offset
        if frame:
            if offset is None:
                offset = frame.time
            percent = round(((frame.time - offset) / duration) * 100.0, 1)
            if percent > last_percent:
                print_progress(percent)
                last_percent = percent
        else:
            last_percent = 100.0
            print_progress(last_percent)
            print()

    return report_progress


def print_progress(percent: float) -> None:
    print("Progress: {:5.1f}%".format(percent), end="\r")


def frame_elements(source_iterable: Iterable) -> Iterable[eTree.Element]:
    for _, node in source_iterable:
        if node.tag == "frame":
            yield node


def read_frame_data_gen(
    source: str,
    stream_spec: str,
    frame_progress_func: Optional[Callable[[Optional[Frame]], None]],
) -> Generator[Frame, None, None]:
    source_iter = ""  # type: Union[str, IO]
    if source.endswith(".xml"):
        source_iter = source
    else:
        proc = open_ffprobe_get_frames(source, stream_spec)
        assert proc.stdout is not None
        source_iter = proc.stdout

    for f in read_frame_data_gen_internal(source_iter):
        if frame_progress_func:
            frame_progress_func(f)
        yield f

    if frame_progress_func:
        frame_progress_func(None)


def read_frame_data_gen_internal(
    source: Union[str, IO],
) -> Generator[Frame, None, None]:
    """
    Creates an iterator from source_iterable and yields Frame objects.
    """
    for node in frame_elements(eTree.iterparse(source)):
        # get data
        time = try_get_frame_time_from_node(node)
        size = node.get("pkt_size")
        pict_type = node.get("pict_type")
        # clear node to free parsed data
        node.clear()

        # construct and append frame
        yield Frame(
            time=time if time else 0,
            size=int(size) if size else 0,
            pict_type=pict_type if pict_type else "?",
        )


def frames_to_kbits(
    frames: Iterable[Frame], seconds_start: int, seconds_end: int, seconds_offset: int
) -> Generator[Tuple[int, int], None, None]:
    """
    Creates a generator yielding every second between seconds_start
    and seconds_end (including both) and its summed size in kbit.

    The frames iterable must be sorted by frame time.
    """
    frames_iter = iter(frames)
    last_frame_second = 0
    last_frame_size = 0

    # loop over every second
    for second in range(
        seconds_start + seconds_offset, seconds_end + seconds_offset + 1
    ):
        # restore size of a saved frame from last iteration
        # if it's for the current second
        if last_frame_second == second:
            size = last_frame_size
        else:
            size = 0

        # advance iterator only if the saved frame data
        # is not for a future second
        if last_frame_second <= second:
            # advances the iterator until it's at a frame
            # belonging to a future second
            for frame in frames_iter:
                frame_second = math.floor(frame.time)
                if frame_second < second:
                    continue
                if frame_second == second:
                    # frame is current second, so sum up
                    size += frame.size
                else:
                    # current frame is not in current second
                    # store its size and second and break iteration
                    last_frame_second = frame_second
                    last_frame_size = frame.size
                    break

        yield (second - seconds_offset), int(size * 8 / 1000)


def downscale_bitrate(
    bitrates: Dict[int, int], factor: int
) -> Generator[Tuple[int, int], None, None]:
    """
    Groups bitrates together and takes the highest bitrate as the value.

    Args:
        bitrates: dict containing seconds with bitrates
        factor: which seconds to keep (1 is every, 2 is every other and so on)

    Example:

        given the parameters:

        bitrates = {
            0: 3400,
            1: 5290
            2: 4999
            3: 7500
            4: 0
            5: 7800
            6: 3000
        }
        factor = 3

        this function will return an iterator giving:
        (0, 5290)
        (3, 7800)
        (6, 3000)
    """
    # iterate over all seconds to yield
    for second in range(min(bitrates.keys()), max(bitrates.keys()) + 1, factor):
        # iterate over all seconds in between
        # and find the highest bitrate
        max_b = max(bitrates.get(s, 0) for s in range(second, second + factor))
        yield second, max_b


def prepare_matplot(
    window_title: str,
    duration: int,
) -> None:
    """Prepares the chart and sets up a new figure"""

    matplot.figure(figsize=[10, 4])
    matplot.get_current_fig_manager().set_window_title(window_title)
    matplot.title("Stream Bitrate over Time")
    matplot.xlabel("Time")
    matplot.ylabel("Bitrate (kbit/s)")
    matplot.grid(True, axis="y")

    # set 10 x axes ticks
    matplot.xticks(range(0, duration + 1, max(duration // 10, 1)))

    # format axes values
    matplot.gcf().axes[0].xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(
            lambda x, loc: datetime.timedelta(seconds=int(x))
        )
    )
    matplot.gca().get_yaxis().set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, loc: "{:,}".format(int(x)))
    )


def prepare_matplot_histogram(window_title: str) -> None:
    """Prepares the histogram chart and sets up a new figure"""

    matplot.figure(figsize=[10, 4])
    matplot.get_current_fig_manager().set_window_title(window_title)
    matplot.title("Stream Bitrate Distribution")
    matplot.xlabel("Bitrate (kbit/s)")
    matplot.ylabel("Occurrence (%)")
    matplot.grid(True, axis="y")


def add_stacked_areas(
    frames: Iterable[Frame], duration: int
) -> Tuple[int, int, Dict[str, matplotlib.collections.PolyCollection]]:
    """Calculates the bitrate for each frame type
    and adds a stacking bar for each"""
    bars = {}
    sums_of_values = []  # type: List[int]
    frames_list = frames if isinstance(frames, list) else list(frames)

    # transport stream files may not start from time=0, so work out what the actual start time is
    # then work using that as an offset.
    offset = math.floor(frames_list[0].time) if len(frames_list) > 0 else 0

    # calculate bitrate for each frame type
    # and add a stacking bar for each
    for frame_type in ["I", "B", "P", "?"]:
        filtered_frames = [f for f in frames_list if f.pict_type == frame_type]
        if len(filtered_frames) == 0:
            continue

        bitrates = OrderedDict(frames_to_kbits(filtered_frames, 0, duration, offset))
        seconds = list(bitrates.keys())
        values = list(bitrates.values())

        if len(sums_of_values) == 0:
            values_min = [0]
            values_max = values
        else:
            values_min = sums_of_values
            values_max = [sum(pair) for pair in zip(sums_of_values, values)]
        sums_of_values = values_max
        color = (
            Color[frame_type].value if frame_type in dir(Color) else Color.FRAME.value
        )
        bars[frame_type] = matplot.fill_between(
            seconds, values_min, values_max, linewidth=0.5, color=color, zorder=2
        )

    return max(sums_of_values), int(statistics.mean(sums_of_values)), bars


def add_area(
    frames: Iterable[Frame],
    duration: int,
    downscale: bool,
    max_display_values: int,
    stream_type: str,
    solid: bool,
) -> Tuple[int, int]:
    frames_list = frames if isinstance(frames, list) else list(frames)

    # transport stream files may not start from time=0, so work out what the actual start time is
    # then work using that as an offset.
    offset = math.floor(frames_list[0].time) if len(frames_list) > 0 else 0

    bitrates = OrderedDict(frames_to_kbits(frames_list, 0, duration, offset))
    bitrate_max = max(bitrates.values())
    bitrate_mean = int(statistics.mean(bitrates.values()))

    if downscale and 0 < max_display_values < duration:
        factor = duration // max_display_values
        bitrates = OrderedDict(downscale_bitrate(bitrates, factor))

    seconds = list(bitrates.keys())
    values = list(bitrates.values())
    color = Color.AUDIO.value if stream_type == "audio" else Color.FRAME.value
    matplot.plot(
        seconds, values, linewidth=0.35, color=color, alpha=1.0 if solid else 0.8
    )
    matplot.fill_between(
        seconds,
        0,
        values,
        linewidth=0.5,
        color=color,
        zorder=2,
        alpha=1.0 if solid else 0.5,
    )
    return bitrate_max, bitrate_mean


def frames_to_hist_buckets(
    frames: Iterable[Frame],
    seconds_start: int,
    seconds_end: int,
    seconds_offset: int,
    hist_width: float,
    min_bitrate: int = 0,
    max_bitrate: Optional[int] = None,
) -> Generator[Tuple[float, float], None, None]:
    """
    Creates a generator yielding every histogram bucket and the
    percentage of seconds that fall into it.

    Frames within the same second are combined using frames_to_kbits. The
    bitrate of each second is assigned to the bucket with the index
    floor(bitrate_kbits / hist_width). Seconds without frames and seconds
    outside the min_bitrate to max_bitrate range are ignored.
    """
    counts = {}  # type: Dict[int, int]
    total = 0

    for _, kbits in frames_to_kbits(frames, seconds_start, seconds_end, seconds_offset):
        # ignore empty seconds
        if kbits == 0:
            continue
        # ignore seconds outside the given bitrate range
        if kbits < min_bitrate or (max_bitrate is not None and kbits > max_bitrate):
            continue
        index = math.floor(kbits / hist_width)
        counts[index] = counts.get(index, 0) + 1
        total += 1

    if total == 0:
        return

    for index in sorted(counts.keys()):
        yield (index * hist_width, (counts[index] / total) * 100.0)


def add_histogram(
    frames: Iterable[Frame],
    duration: int,
    hist_width: float,
    stream_type: str,
    solid: bool,
    min_bitrate: int = 0,
    max_bitrate: Optional[int] = None,
) -> None:
    """Adds a histogram of the stream bitrate to the chart"""
    frames_list = frames if isinstance(frames, list) else list(frames)

    # transport stream files may not start from time=0, so work out what the actual start time is
    # then work using that as an offset.
    offset = math.floor(frames_list[0].time) if len(frames_list) > 0 else 0

    buckets = list(
        frames_to_hist_buckets(
            frames_list, 0, duration, offset, hist_width, min_bitrate, max_bitrate
        )
    )
    # seconds without frames or outside the bitrate range are ignored,
    # so no buckets might be left
    if len(buckets) == 0:
        exit_with_error("No frame data found")

    kbit_starts = [bucket[0] for bucket in buckets]
    percentages = [bucket[1] for bucket in buckets]
    color = Color.AUDIO.value if stream_type == "audio" else Color.FRAME.value
    matplot.bar(
        kbit_starts,
        percentages,
        width=hist_width,
        align="edge",
        color=color,
        zorder=2,
        alpha=1.0 if solid else 0.8,
    )


def draw_horizontal_line_with_text(pos_y: int, pos_h_percent: float, text: str) -> None:
    # calculate line position (above line)
    text_x = matplot.xlim()[1] * pos_h_percent
    text_y = pos_y + ((matplot.ylim()[1] - matplot.ylim()[0]) * 0.015)

    # draw as think black line with text
    matplot.axhline(pos_y, linewidth=1.5, color="black")
    matplot.text(
        text_x,
        text_y,
        text,
        horizontalalignment="center",
        fontweight="bold",
        color="black",
    )


def main():
    args = parse_arguments()

    # check if an output is requested, otherwise try to initialize backend, and exit if it fails
    if not args.output:
        # init backend
        try:
            if is_wsl():
                backend = "TkAgg"
            else:
                # check for PyQt5 or PyQt6
                if util.find_spec("PyQt6") is None and util.find_spec("PyQt5") is None:
                    exit_with_error("Missing package 'PyQt5' or 'PyQt6'")
                backend = "QtAgg"
            matplotlib.use(backend)
        except ImportError as err:
            exit_with_error(err.msg)

    # if the output is raw xml, just call the function and exit
    if args.format == "xml_raw" or (
        args.output and args.output.endswith(".xml") and args.format is None
    ):
        save_raw_xml(args.input, args.output, args.stream_spec, args.no_progress)
        sys.exit(0)

    duration = math.floor(media_duration(args.input))
    if duration == 0:
        exit_with_error("Failed to determine stream duration")

    progress_func = create_progress(duration) if not args.no_progress else None
    frames = read_frame_data_gen(args.input, args.stream_spec, progress_func)

    # if the output is csv raw, write the file and we're done
    if args.format == "csv_raw" or (
        args.output and args.output.endswith(".csv") and args.format is None
    ):
        save_raw_csv(frames, args.output)
        sys.exit(0)

    if args.histogram:
        prepare_matplot_histogram(args.input)
        add_histogram(
            frames,
            duration,
            args.hist_width,
            args.stream,
            args.solid,
            args.min,
            args.max,
        )
    else:
        prepare_matplot(args.input, duration)

        legend = None
        if args.show_frame_types and args.stream == "video":
            peak, mean, legend = add_stacked_areas(frames, duration)
        else:
            peak, mean = add_area(
                frames,
                duration,
                args.downscale,
                args.max_display_values,
                args.stream,
                args.solid,
            )

        draw_horizontal_line_with_text(
            pos_y=peak, pos_h_percent=0.08, text="peak ({:,})".format(peak)
        )
        draw_horizontal_line_with_text(
            pos_y=mean, pos_h_percent=0.92, text="mean ({:,})".format(mean)
        )

        # set y-axis limits if requested
        matplot.ylim(ymin=args.min, ymax=args.max)

        if legend:
            matplot.legend(legend.values(), legend.keys(), loc="upper right")

    # render graph to file (if requested) or screen
    if args.output:
        matplot.savefig(args.output, format=args.format, dpi=300)
    else:
        matplot.tight_layout()
        matplot.show()


if __name__ == "__main__":
    main()
