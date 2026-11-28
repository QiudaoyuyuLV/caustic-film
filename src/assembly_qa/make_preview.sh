#!/bin/bash
# ARI-11 preview: 720 assembled PNGs @24 fps + scratch audio (醉鹅 mixer from events_locked.csv) -> MP4
A=/workspace/films/ARI-11_free_2min/v5/assembly
ffmpeg -y -loglevel error -framerate 24 -i $A/frames/f%04d.png -i /workspace/films/ARI-11_free_2min/audio_zuie/CAUSTIC_score_v3_locked.wav \
  -map 0:v -map 1:a -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 320k -shortest -movflags +faststart $A/ARI11_CAUSTIC_preview_score_v3.mp4
ffmpeg -y -loglevel error -framerate 24 -i $A/frames/f%04d.png -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart $A/ARI11_CAUSTIC_picture_lock_silent.mp4
ffprobe -v error -count_frames -show_entries stream=codec_type,nb_read_frames,duration,width,height,r_frame_rate -of compact $A/ARI11_CAUSTIC_preview_score_v3.mp4
