# 🌸 ASCII Neon Player

<p align="center"><a href="README.md">Русский</a> · <strong>English</strong></p>

<p align="center">
  <b>Play video and live camera feeds as glowing ASCII art in your terminal.</b><br>
  24-bit color · half blocks · edge detection · real-time glow
</p>

<p align="center">
  <img src="preview.gif" alt="ASCII Neon Player rendering a video in a terminal" width="900">
</p>

## 🚀 Quick start

You'll need Python 3.10+ and a terminal with 24-bit color support. The built-in demo works without a video file or a camera.

```sh
git clone https://github.com/Kiraschima/ascii-player.git
cd ascii-player
python -m pip install -r requirements.txt
python ascii_player.py --demo
```

Press `b` to compare ASCII characters with half blocks, `g` to adjust the glow, and `q` to quit. Resize the terminal to change the resolution.

To keep dependencies in a virtual environment, run `python -m venv .venv` in the project directory before installing them. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash or Zsh. Use `python3` if that's how your system runs Python 3.

## 🎬 Examples

```sh
# Play a local file from the 30-second mark and stop at the end.
python ascii_player.py video.mp4 --start 30 --no-loop

# Give bright details a stronger glow.
python ascii_player.py video.mp4 --glow 2

# Fit two vertical pixels into each cell, up to 140 columns wide.
python ascii_player.py video.mp4 --mode blocks --width 140

# Use the default camera.
python ascii_player.py --camera

# Try the demo in monochrome.
python ascii_player.py --demo --no-color
```

Use a file path, `--camera`, or `--demo` as the only source for each run. Put quotes around paths that contain spaces.

## 🎮 Controls

| Key | Action |
| --- | --- |
| `q`, `Esc` | Quit |
| `Space` | Pause or resume |
| `←` / `→` | Seek 5 seconds, or step one frame when paused |
| `r` | Restart playback |
| `b` | Switch between ASCII and half blocks |
| `c` | Toggle color |
| `e` | Cycle edge strength from 0 to 2 |
| `t` | Cycle the background tint in ASCII mode |
| `g` | Cycle through off, soft glow and strong glow |
| `n` | Switch between neon and natural glow |
| `+` / `-` | Increase or decrease saturation |
| `[` / `]` | Slow down or speed up playback |

Seeking and restarting work with files and the demo. A live camera feed has no playback history. Half blocks need color, so turning it off switches the display to ASCII until you press `c` again.

## ⚙️ Command-line options

| Option | Effect |
| --- | --- |
| `--demo` | Play the built-in animation |
| `--camera` | Read frames from a camera |
| `--camera-index N` | Select a camera by index (default `0`) |
| `--mode ascii\|blocks` | Use characters (default) or half blocks |
| `--width N` | Limit the width in columns (`0` fits the terminal) |
| `--aspect N` | Adjust for the shape of the terminal cells (default `0.5`) |
| `--no-color` | Start in monochrome |
| `--glow N` | Try `0` for off, `1` for soft or `2` for strong glow |
| `--no-neon` | Preserve natural hues in glowing areas |
| `--edges N` | Set edge strength in ASCII mode (`0`, `1` or `2`) |
| `--saturation N` | Set saturation (`1.0` keeps the source saturation) |
| `--gamma N` | Adjust brightness (`0.8` brightens, `1.0` leaves it unchanged) |
| `--bg-tint N` | Tint the background in ASCII mode (`0` to `1`) |
| `--ramp STR` | Supply at least two characters ordered from dark to light |
| `--fps N` | Override the frame rate (`0` uses the source rate) |
| `--speed N` | Set the playback speed multiplier (default `1.0`) |
| `--start N` | Start at a position in seconds |
| `--no-loop` | Stop at the end of the video file |

## 🧠 How it works

The player scales each frame to the terminal grid. In ASCII mode, the brightness of each cell selects a character from a gradient, and the pixel supplies its color. Directional characters like `-`, `\`, `|` and `/` trace edges. The glow effect compares bright details with nearby pixels and smooths changes across frames to reduce flicker.

In half-block mode, the foreground of `▀` carries the top pixel's color and its background carries the bottom pixel's color. This doubles the vertical resolution at the same terminal size.

## 🪟 Windows tips

Try Windows Terminal with PowerShell 7. If an older console shows garbled characters, run `chcp 65001` before starting the player.

If the camera won't open, check camera access for desktop apps in Windows settings. If you have more than one camera, try a different index.

```sh
python ascii_player.py --camera --camera-index 1
```

## 📦 Project files

- [ascii_player.py](ascii_player.py) contains the video sources, renderer and terminal controls.
- [requirements.txt](requirements.txt) lists the dependencies, [NumPy](https://numpy.org/) and [OpenCV](https://opencv.org/).
- [preview.gif](preview.gif) shows the player in action.

## 💡 Ideas and contributions

Ideas include palette presets, GIF and still image support, and a WebAssembly version for the browser. Issues and pull requests are welcome.

## Credits and license

Inspired by a video from [@pythonascii](https://www.youtube.com/@pythonascii). ASCII Neon Player is available under the [MIT License](LICENSE).
