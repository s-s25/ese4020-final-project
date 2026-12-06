# Project video

The MP4 includes the final audio mix, English captions and chapters. The SRT file contains the same captions. The text scripts are the recording drafts.

To rebuild the visuals on macOS, install Pillow, NumPy and imageio-ffmpeg and download the six original clips listed in [footage.json](footage.json) into the adjacent media directory, using the filenames in that file. From the project root, run:

```
python video/assemble.py /path/to/new-film.mp4
```

The renderer uses the checked-in analysis and scene timings, then copies the edited audio, captions and chapters from the published MP4.
