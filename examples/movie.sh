#!/bin/bash
set -e  # Exit immediately if any command fails

python3 gauss_movie.py

ffmpeg -framerate 10 -i 'plots/mep_path_%02d.png' -vf "palettegen" -y plots/palette.png
ffmpeg -framerate 10 -i 'plots/mep_path_%02d.png' -i plots/palette.png -lavfi "paletteuse" -y plots/output.gif

rm plots/*.png