#!/bin/bash
# Wheel test: full-right circle (Wheel 100) -> Enter -> full-left circle (Wheel 0) -> Enter = stop.
# Equal wheels = both circles the same size. The car DRIVES; free floor, NOT the track. Ctrl+C = stop.
cd "$(dirname "$0")/.." || exit 1   # the project folder
echo "Which test?"
echo "  1 = right + left, demos 5-9 map  (config/real_car_v3_lap.json)   [Enter]"
echo "  2 = right + left, demo 4 map     (config/real_car_slow.json)"
echo "  3 = LEFT SWEEP: left circles at 0x50 0x40 0x30 0x20 0x10 0x01 (does a lower byte tighten left?)"
echo "  4 = HARDWARE MAX: right 0xFF + left 0x00 (the most a byte can send, no config map)"
echo "  5 = RIGHT SWEEP: right circles 0xFF 0xE0 0xD0 0xC0 0xB0 0xA0 (which one = the left circle?)"
echo "  6 = BYTE 11 PROBE: car on a stand, steering full left, steps the unknown byte 11 (hidden trim?)"
read -r -p "> " CHOICE
case "$CHOICE" in
  2) .venv/bin/python car_calibration/wheel_lr_test.py --config config/real_car_slow.json ;;
  3) .venv/bin/python car_calibration/wheel_lr_test.py --sweep "0x50,0x40,0x30,0x20,0x10,0x01" ;;
  4) .venv/bin/python car_calibration/wheel_lr_test.py --right 0xFF --left 0x00 ;;
  5) .venv/bin/python car_calibration/wheel_lr_test.py --sweep "0xFF,0xE0,0xD0,0xC0,0xB0,0xA0" ;;
  6) .venv/bin/python car_calibration/wheel_lr_test.py --ch3 "0x40,0x00,0x80,0xC0,0xFF,0x80" ;;
  *) .venv/bin/python car_calibration/wheel_lr_test.py --config config/real_car_v3_lap.json ;;
esac
read -r -p "Enter = close "
